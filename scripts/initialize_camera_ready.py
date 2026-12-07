#!/usr/bin/env python3
"""Generate shared backbone/head tensors for the target-gradient factorial."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    sys.path.insert(0,str(ROOT/'experiments/camera_ready/target_gradient'))
    import hydra
    import torch
    from omegaconf import OmegaConf
    from reproducibility import state_hash
    torch.set_num_threads(4)
    cfg=json.loads((ROOT/'experiments/camera_ready/initial_model.json').read_text());args.output.mkdir(parents=True)
    records=[]
    for seed in [3072,3073,3074]:
        torch.manual_seed(seed);model=hydra.utils.instantiate(OmegaConf.create(cfg))
        file=args.output/f'seed_{seed}.pt';torch.save(model.state_dict(),file)
        records.append({'seed':seed,'file':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'model_sha256':state_hash(model),'backbone_sha256':state_hash(model,backbone_only=True)})
    (args.output/'manifest.json').write_text(json.dumps({'model_config':cfg,'records':records},indent=2)+'\n')
if __name__=='__main__':main()
