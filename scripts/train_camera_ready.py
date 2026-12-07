#!/usr/bin/env python3
"""Launch one independent Push-T training run from a frozen scientific snapshot."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
VARIANTS={'lewm_window8':'lewm','rollout_only':'lewm_rollout','td_only':'td_jepa_no_rollout','td_rollout':'td_jepa','rc_aux':'rc_aux'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',choices=['target_gradient','stop_gradient'],required=True)
    p.add_argument('--arm',choices=VARIANTS,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--initialization',type=Path,help='Required shared initial state for target-gradient factorial')
    p.add_argument('--dry-run',action='store_true');args=p.parse_args()
    seeds=range(3072,3075) if args.study=='target_gradient' else range(3072,3077)
    arms=set(VARIANTS)-{'rc_aux'} if args.study=='target_gradient' else {'td_rollout','rc_aux'}
    if args.seed not in seeds or args.arm not in arms:p.error('Arm/seed is outside the published study')
    if args.study=='target_gradient' and args.initialization is None:p.error('--initialization is required')
    if args.study=='stop_gradient' and args.initialization is not None:p.error('The five-run study did not use shared initialization')
    if args.initialization and not args.dry_run and not args.initialization.is_file():p.error('Shared initialization file is missing')
    source=ROOT/'experiments/camera_ready'/args.study
    run=f'camera_ready/{args.study}/{args.arm}/seed_{args.seed}'
    command=[sys.executable,str(source/'train.py'),'--config-name=pusht_train','data=pusht',f'variant={VARIANTS[args.arm]}',f'seed={args.seed}',
             '+split_seed=3072','+record_reproducibility=true','+strict_optimizer_protocol=true','num_preds=5',
             'trainer.devices=1','trainer.max_epochs=10','loader.batch_size=32','trainer.accumulate_grad_batches=4',
             'loader.pin_memory=false','num_workers=4','diagnostics_interval=100','checkpoint_keep_last=1',
             'planning_eval.enabled=false','wandb.enabled=false',f'output_model_name={run}',f'subdir={run}',f'hydra.run.dir={ROOT/"outputs"/run}']
    if args.initialization:command.append(f'+shared_initialization={args.initialization.resolve()}')
    print(shlex.join(command),flush=True)
    if not args.dry_run:
        cache=Path(os.environ.get('STABLEWM_HOME',str(Path.home()/'.stable-wm'))).expanduser().resolve()
        checkpoint_dir=cache/'checkpoints'/run
        if checkpoint_dir.exists():
            raise FileExistsError(f'Refusing to overwrite an existing run: {checkpoint_dir}')
        subprocess.run(command,cwd=source,check=True)
        finished=json.loads((checkpoint_dir/'training_finished.json').read_text())
        if finished['epochs_completed']!=10 or finished['global_step']!=113060:
            raise RuntimeError(f'Completed budget differs from the published protocol: {finished}')
if __name__=='__main__':main()
