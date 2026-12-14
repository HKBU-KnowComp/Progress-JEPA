#!/usr/bin/env python3
"""Recompute Appendix D/E statistics from released outcomes; no GPU or datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]

def interval(diff, seed):
    rng = np.random.default_rng(seed)
    n, p, g = diff.shape
    boot = []
    for _ in range(10000):
        t, q, e = rng.integers(n, size=n), rng.integers(p, size=p), rng.integers(g, size=g)
        boot.append(diff[np.ix_(t, q, e)].mean() * 100)
    return np.quantile(boot, [.025, .975]).tolist()

def summarize(folder):
    records = json.loads((folder/'pusht_outcomes.json').read_text())['records']
    def array(campaign, arm, cost='mse', split='test'):
        rows = [r for r in records if (r['campaign'],r['arm'],r['cost'],r['split']) == (campaign,arm,cost,split)]
        seeds = [3072,3073,3074] if campaign == 'target_gradient' else list(range(3072,3077))
        assert len(rows) == 3*len(seeds)
        grouped=[]; identity=None
        for seed in seeds:
            values=[]
            for planner in [20260714,7,11]:
                matches=[r for r in rows if r['training_seed']==seed and r['planning_seed']==planner]
                assert len(matches)==1
                row=matches[0]; ep=row['episodes']; ids=[(e['episode'],e['start']) for e in ep]
                assert len(ep)==(50 if split=='val' else 200)
                assert all(type(e['success']) is bool for e in ep)
                if identity is None:identity=ids
                assert identity==ids
                values.append([float(e['success']) for e in ep])
                assert np.isclose(np.mean(values[-1])*100,row['success_rate_percent'])
            grouped.append(values)
        return np.asarray(grouped),identity
    report={'training':{},'intervals':{},'selection':[],'oracle':{}}
    arrays={}; identities={}
    for campaign,arms in [('target_gradient',['lewm_window8','rollout_only','td_only','td_rollout']),('stop_gradient',['td_rollout','rc_aux'])]:
        report['training'][campaign]={}
        for arm in arms:
            x,ids=array(campaign,arm);arrays[campaign,arm]=x;identities[campaign,arm]=ids
            assert ids==identities[campaign,arms[0]]
            means=x.mean((1,2))*100
            report['training'][campaign][arm]={'per_run':means.tolist(),'mean':float(means.mean()),'sample_sd':float(means.std(ddof=1))}
    contrasts=[('target_gradient','td_added_to_rollout','td_rollout','rollout_only'),('target_gradient','rollout_without_td','rollout_only','lewm_window8'),('target_gradient','rollout_added_to_td','td_rollout','td_only'),('target_gradient','td_without_rollout','td_only','lewm_window8'),('stop_gradient','full_vs_rc_aux','td_rollout','rc_aux')]
    for campaign,name,a,b in contrasts:
        diff=arrays[campaign,a]-arrays[campaign,b]
        report['intervals'][name]={'difference_pp':float(diff.mean()*100),'interval':interval(diff,20261005 if campaign=='target_gradient' else 20260928)}
    for cost in ['mse','td_jepa']:
        val,vi=array('stop_gradient','td_rollout',cost,'val');test,ti=array('stop_gradient','td_rollout',cost,'test')
        assert not set(vi)&set(ti)
        if cost=='mse': v0,t0=val,test
        else: v1,t1=val,test
    for i,seed in enumerate(range(3072,3077)):
        v={'mse':float(v0[i].mean()*100),'td_jepa':float(v1[i].mean()*100)}
        t={'mse':float(t0[i].mean()*100),'td_jepa':float(t1[i].mean()*100)}
        report['selection'].append({'training_seed':seed,'val':v,'test':t,'choice':max(v,key=v.get)})
    base=folder/'oracle';groups=json.loads((base/'pairs.json').read_text())['groups']
    starts=np.asarray([g['sources'] for g in groups]);goals=np.asarray([g['goal'] for g in groups])
    costs={'physical_euclidean':np.linalg.norm(starts-goals[:,None],axis=-1)}
    for name in ['td','lewm','rc_aux']:
        with np.load(base/f'scores_{name}.npz') as z:costs.update({k:z[k] for k in z.files})
    indices=np.random.default_rng(20261003).integers(128,size=(5000,128))
    for grid in ['2p5','1p25']:
        truth=np.load(base/f'oracle_{grid}.npz')['goal_region_steps'];report['oracle'][grid]={}
        for name,cost in costs.items():
            x,y=rankdata(cost,axis=1),rankdata(truth,axis=1)
            x-=x.mean(1,keepdims=True);y-=y.mean(1,keepdims=True)
            rho=(x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
            report['oracle'][grid][name]={'mean_goal_spearman':float(rho.mean()),'bootstrap95':np.percentile(rho[indices].mean(1),[2.5,97.5]).tolist()}
    a=np.load(base/'oracle_2p5.npz')['goal_region_steps'];b=np.load(base/'oracle_1p25.npz')['goal_region_steps']
    assert np.all(np.isin(a-b,[0,1]))
    report['oracle']['grid_refinement_unchanged_percent']=float((a==b).mean()*100)
    return report

def verify(report, expected):
    for campaign,old in [('target_gradient','factorial'),('stop_gradient','training_repeats')]:
        for arm,row in report['training'][campaign].items():
            for key,value in row.items():np.testing.assert_allclose(value,expected['training'][old][arm][key],rtol=0,atol=1e-8)
    for key,row in expected['intervals'].items():
        actual=report['intervals'][key.split('/')[-1]]
        for field in ['difference_pp','interval']:np.testing.assert_allclose(actual[field],row[field],rtol=0,atol=1e-8)
    for a,b in zip(report['selection'],expected['selection']['cost_selections']):
        assert a['training_seed']==b['training_seed'] and a['choice']=='mse'
        for split in ['val','test']:
            for cost in ['mse','td_jepa']:np.testing.assert_allclose(a[split][cost],b[split][cost],rtol=0,atol=1e-8)
    for grid in ['2p5','1p25']:
        for name,row in report['oracle'][grid].items():
            for key,value in row.items():np.testing.assert_allclose(value,expected['oracle'][grid][name][key],rtol=0,atol=1e-8)
    assert report['oracle']['grid_refinement_unchanged_percent']==expected['oracle']['grid_refinement_unchanged_percent']

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'results/camera_ready');p.add_argument('--output',type=Path);p.add_argument('--verify',action='store_true');args=p.parse_args()
    if args.verify:
        hashes=json.loads((args.data/'SHA256SUMS.json').read_text())
        for name,digest in hashes.items():
            if hashlib.sha256((args.data/name).read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Released result file changed: {name}')
    report=summarize(args.data)
    if args.verify:
        verify(report,json.loads((args.data/'expected.json').read_text()))
        print('PASS: means, sample SDs, five crossed-bootstrap intervals, validation selections and both oracle resolutions match the paper artifacts.')
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    else:print(json.dumps(report,indent=2))
