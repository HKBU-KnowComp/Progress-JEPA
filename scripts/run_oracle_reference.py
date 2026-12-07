#!/usr/bin/env python3
"""Frozen-checkpoint ranking against a simulator-derived discrete control oracle."""
import argparse
from collections import deque
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'experiments/camera_ready/stop_gradient'
HERE = None  # Explicit writable output directory supplied on the command line.
CHECKPOINT = None
sys.path.insert(0, str(SOURCE))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def protocol():
    return json.loads((HERE/'protocol.json').read_text())


def status(part, phase, **extra):
    write(HERE/f'{part}_status.json', {'phase':phase,'updated_unix':time.time(),
          'job_id':os.getenv('SLURM_JOB_ID'),'node':os.uname().nodename,**extra})
    print(part,phase,json.dumps(extra),flush=True)


def check_frozen():
    expected=json.loads((ROOT/'results/camera_ready/snapshot_hashes.json').read_text())
    for name,digest in expected.items():
        assert sha(ROOT/name)==digest, ('Changed scientific snapshot',name)


def environment():
    import torch
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv
    torch.set_num_threads(2)
    env=TwoRoomEnv()
    env.reset(seed=protocol()['sampling_seed'],options={'state':np.array([60,112],np.float32),
              'target_state':np.array([164,112],np.float32)})
    actual={'wall_axis':env.wall_axis,'wall_center':env.wall_pos,'wall_thickness':env.wall_thickness,
       'door_centers':env.door_positions.tolist(),'door_half_sizes':env.door_sizes.tolist(),
       'radius':float(env.variation_space['agent']['radius'].value.item()),
       'speed':float(env.variation_space['agent']['speed'].value.item()),'success_radius':16.0}
    assert actual==protocol()['geometry'], actual
    assert not env.render_target_flag and not bool(env.variation_space['rendering']['render_target'].value)
    return env


def make_graph(env, spacing):
    from scipy.sparse import csr_matrix
    p=protocol(); speed=p['geometry']['speed']
    axis=np.arange(p['grid_bounds'][0],p['grid_bounds'][1]+spacing/2,spacing)
    xx,yy=np.meshgrid(axis,axis,indexing='ij')
    door=(yy>=33.25)&(yy<=64.75)
    valid=~((xx>100)&(xx<124)&~door)
    index=np.full(xx.shape,-1,np.int32); index[valid]=np.arange(valid.sum())
    ij=np.argwhere(valid)
    points=np.stack([xx[valid],yy[valid]],axis=1).astype(np.float32)
    rows=[]; cols=[]
    radius=round(speed/spacing)
    for dx in range(-radius,radius+1):
        for dy in range(-radius,radius+1):
            if dx==dy==0: continue
            target=ij+np.array([dx,dy]); inside=((target>=0)&(target<len(axis))).all(1)
            src=np.flatnonzero(inside); target=target[inside]
            dst=index[target[:,0],target[:,1]]
            keep=dst>=0; src,dst=src[keep],dst[keep]
            a,b=points[src],points[dst]
            in_door=(b[:,1]>=33.25)&(b[:,1]<=64.75)
            blocked=(((a[:,0]<112)&(b[:,0]>100))|((a[:,0]>=112)&(b[:,0]<124)))&~in_door
            rows.append(src[~blocked]);cols.append(dst[~blocked])
    graph=csr_matrix((np.ones(sum(len(x) for x in rows),np.uint8),
                      (np.concatenate(rows),np.concatenate(cols))),shape=(len(points),len(points)))
    graph.sort_indices()
    return points,graph


def verify_edges(env, points, graph, all_edges, seed):
    import torch
    coo=graph.tocoo()
    indices=np.arange(graph.nnz) if all_edges else np.random.default_rng(seed).choice(graph.nnz,5000,replace=False)
    speed=protocol()['geometry']['speed']
    for offset,e in enumerate(indices):
        a,b=points[coo.row[e]],points[coo.col[e]]
        action=(b-a)/speed
        assert np.max(np.abs(action))<=1
        env.agent_position=torch.from_numpy(a.copy())
        env.step(action)
        assert np.allclose(env.agent_position.numpy(),b,atol=1e-6,rtol=0), (a,b,env.agent_position)
        if offset and offset%50000==0: print('validated edges',offset,flush=True)
    return len(indices)


def bfs(reverse, starts):
    distance=np.full(reverse.shape[0],-1,np.int16)
    distance[starts]=0; queue=deque(int(x) for x in starts)
    while queue:
        u=queue.popleft()
        for v in reverse.indices[reverse.indptr[u]:reverse.indptr[u+1]]:
            if distance[v]<0:
                distance[v]=distance[u]+1;queue.append(int(v))
    return distance


def prepare():
    from scipy.sparse import save_npz
    from scipy.sparse.csgraph import dijkstra
    check_frozen();p=protocol();env=environment();data=HERE/'data';data.mkdir(exist_ok=True)
    status('prepare','BUILDING_GRAPHS')
    began=time.time();grids={};checks={}
    for spacing in p['grid_spacings']:
        points,graph=make_graph(env,spacing)
        nchecked=verify_edges(env,points,graph,spacing==p['primary_spacing'],p['sampling_seed'])
        grids[spacing]=(points,graph)
        label=str(spacing).replace('.','p')
        save_npz(data/f'graph_{label}.npz',graph)
        np.save(data/f'points_{label}.npy',points)
        checks[str(spacing)]={'nodes':len(points),'directed_edges':graph.nnz,'simulator_edges_checked':nchecked}
        status('prepare','GRAPH_VERIFIED',spacing=spacing,**checks[str(spacing)])
    coarse_points=grids[p['primary_spacing']][0]
    left=np.flatnonzero(coarse_points[:,0]<100);right=np.flatnonzero(coarse_points[:,0]>124)
    rng=np.random.default_rng(p['sampling_seed'])
    goal_idx=np.concatenate([rng.choice(left,p['goals']//2,replace=False),rng.choice(right,p['goals']//2,replace=False)])
    rng.shuffle(goal_idx)
    pairs=[]
    for goal in goal_idx:
        same,other=(left,right) if coarse_points[goal,0]<100 else (right,left)
        same=same[same!=goal]
        ids=np.concatenate([rng.choice(same,p['sources_per_room'],replace=False),rng.choice(other,p['sources_per_room'],replace=False)])
        pairs.append({'goal':coarse_points[goal].tolist(),'sources':coarse_points[ids].tolist(),
                      'same_room':[True]*p['sources_per_room']+[False]*p['sources_per_room']})
    write(data/'pairs.json',{'seed':p['sampling_seed'],'groups':pairs,'sampling':p['sampling']})
    goals=np.array([x['goal'] for x in pairs],np.float32)
    sources=np.array([x['sources'] for x in pairs],np.float32)
    witnesses=[];distance_arrays={}
    for spacing,(points,graph) in grids.items():
        lookup={tuple(pos):i for i,pos in enumerate(points)}
        reverse=graph.T.tocsr();reverse.sort_indices()
        full=[];sampled=[];exact=[]
        for g,(goal,starts) in enumerate(zip(goals,sources)):
            goal_region=np.flatnonzero(np.square(points-goal).sum(1)<p['geometry']['success_radius']**2)
            target_index=lookup[tuple(goal)]
            source_idx=np.array([lookup[tuple(s)] for s in starts])
            dist=dijkstra(reverse,directed=True,indices=goal_region,unweighted=True,min_only=True)
            assert np.isfinite(dist).all() and np.equal(dist,np.round(dist)).all()
            full.append(dist.astype(np.int16));sampled.append(dist[source_idx])
            exact_dist=dijkstra(reverse,directed=True,indices=target_index,unweighted=True)
            exact.append(exact_dist[source_idx])
            if spacing==p['primary_spacing'] and g<p['independent_bfs_goals']:
                assert np.array_equal(bfs(reverse,goal_region),dist), 'Independent BFS mismatch'
            if g<p['witness_goals']:
                # Both room strata; descend the Bellman distance and replay every action.
                for source_number in [0,p['sources_per_room']]:
                    node=int(source_idx[source_number]);route=[points[node].tolist()]
                    while dist[node]>0:
                        neighbors=graph.indices[graph.indptr[node]:graph.indptr[node+1]]
                        candidates=neighbors[dist[neighbors]==dist[node]-1]
                        assert len(candidates)>0
                        nxt=int(candidates[0]);action=(points[nxt]-points[node])/p['geometry']['speed']
                        import torch
                        env.agent_position=torch.from_numpy(points[node].copy());env.step(action)
                        assert np.allclose(env.agent_position.numpy(),points[nxt],atol=1e-6,rtol=0)
                        node=nxt;route.append(points[node].tolist())
                    assert np.linalg.norm(np.array(route[-1])-goal)<p['geometry']['success_radius']
                    witnesses.append({'spacing':spacing,'goal_index':g,'source_index':source_number,'path':route})
            if g%32==0:status('prepare','ORACLE_DISTANCES',spacing=spacing,goals_done=g+1,goals_total=len(goals))
        label=str(spacing).replace('.','p')
        np.savez_compressed(data/f'oracle_{label}.npz',all_goal_region_steps=np.stack(full),
                            goal_region_steps=np.stack(sampled).astype(np.int16),exact_goal_steps=np.stack(exact).astype(np.int16))
        distance_arrays[spacing]=np.stack(sampled)
    a,b=[distance_arrays[x] for x in p['grid_spacings']]
    assert np.all(b<=a), 'Fine grid is a superset of the coarse action/state graph'
    write(data/'witness_paths.json',witnesses)
    names=sorted(x.name for x in data.iterdir() if x.is_file())
    report={'status':'PASS','goals':len(goals),'pairs':int(np.prod(sources.shape[:2])),
        'hashes':{n:sha(data/n) for n in names},'graph_checks':checks,
        'independent_bfs_goals':p['independent_bfs_goals'],'replayed_paths':len(witnesses),
        'refinement':{'fraction_identical':float(np.mean(a==b)),'mean_absolute_step_difference':float(np.abs(a-b).mean()),
                       'max_absolute_step_difference':float(np.abs(a-b).max())},
        'seconds':time.time()-began,'finished_at_unix':time.time(),'protocol_sha256':sha(HERE/'protocol.json')}
    write(HERE/'DATA_PASS.json',report);status('prepare','COMPLETE',seconds=report['seconds'],pairs=report['pairs'])


def score(name):
    import torch
    from original_checkpoint_compat import load_original_state_dict
    sys.path.insert(0,str(SOURCE))
    from planning_eval import img_transform
    check_frozen();p=protocol();data=json.loads((HERE/'DATA_PASS.json').read_text())
    assert data['status']=='PASS'
    for f,h in data['hashes'].items():assert sha(HERE/'data'/f)==h
    assert torch.cuda.is_available(), 'GPU inference requires a CUDA device'
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    torch.manual_seed(p['sampling_seed'])
    env=environment();model,cfg,provenance=load_original_state_dict(CHECKPOINT)
    assert Path(inspect.getfile(model.__class__)).resolve()==SOURCE/'jepa.py'
    model=model.cuda().eval().requires_grad_(False)
    pairs=json.loads((HERE/'data/pairs.json').read_text())['groups']
    goals=np.array([x['goal'] for x in pairs],np.float32);sources=np.array([x['sources'] for x in pairs],np.float32)
    points=np.unique(np.concatenate([goals,sources.reshape(-1,2)]),axis=0)
    lookup={tuple(x):i for i,x in enumerate(points)}
    transform=img_transform(224);embeddings=[];began=time.time()
    with torch.inference_mode():
        for start in range(0,len(points),p['encode_batch_size']):
            images=[]
            for point in points[start:start+p['encode_batch_size']]:
                env.agent_position=torch.from_numpy(point.copy());images.append(transform(env.render()))
            imgs=torch.stack(images).cuda()
            z=model.encode({'pixels':imgs[:,None]})['emb'][:,0]
            assert torch.isfinite(z).all();embeddings.append(z.cpu())
            if start%256==0:status(name,'ENCODING',positions_done=min(start+len(z),len(points)),total_positions=len(points))
        emb=torch.cat(embeddings).cuda()
        si=np.array([[lookup[tuple(s)] for s in group] for group in sources])
        gi=np.array([lookup[tuple(g)] for g in goals])
        zs=emb[si];zg=emb[gi][:,None].expand_as(zs)
        costs={name+'_l2':(zs-zg).square().sum(-1).cpu().numpy()}
        if name=='td':costs['td_dpsi']=model.distance(zs,zg).cpu().numpy()
    assert all(np.isfinite(v).all() for v in costs.values())
    output=HERE/f'scores_{name}.npz';np.savez_compressed(output,**costs)
    write(HERE/f'SCORE_{name}_PASS.json',{'status':'PASS','model':name,'provenance':provenance,
        'scores_sha256':sha(output),'data_pass_sha256':sha(HERE/'DATA_PASS.json'),
        'protocol_sha256':sha(HERE/'protocol.json'),'model_source':str(SOURCE.relative_to(ROOT)),
        'goals':len(goals),'pairs':data['pairs'],'unique_images':len(points),
        'seconds':time.time()-began,'job_id':os.getenv('SLURM_JOB_ID'),'node':os.uname().nodename,
        'gpu':torch.cuda.get_device_name(),'finished_at_unix':time.time(),'no_training':True})
    status(name,'COMPLETE',seconds=time.time()-began)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','score'])
    parser.add_argument('--model',choices=['td','lewm','rc_aux'])
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();HERE=args.output.resolve();CHECKPOINT=args.checkpoint
    if args.command=='prepare':
        HERE.mkdir(parents=True,exist_ok=False)
        import shutil
        shutil.copy2(ROOT/'results/camera_ready/oracle/protocol.json',HERE/'protocol.json')
        prepare()
    else:
        if not args.model or not CHECKPOINT:parser.error('score requires --model and --checkpoint')
        if (HERE/f'scores_{args.model}.npz').exists():raise FileExistsError('Score output already exists')
        score(args.model)
