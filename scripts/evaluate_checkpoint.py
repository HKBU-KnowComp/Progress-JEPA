#!/usr/bin/env python3
"""Evaluate a fixed checkpoint and save paired, per-episode outcomes as JSON."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENVS = {
 "pusht": (None,None,None,None,"cem",30,1.0),
 "cube": (None,None,None,None,"cem",10,1.0),
 "tworoom": (None,None,None,None,"icem",30,1.0),
 "reacher": (None,None,None,None,"icem",30,0.3),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=ENVS, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--cost", choices=["mse", "td_jepa"], default="mse")
    p.add_argument("--source", type=Path, default=REPO)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    args.source = args.source.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path.insert(0, str(args.source))
    import hydra
    import lightning as pl
    import numpy as np
    import stable_worldmodel as swm
    from omegaconf import OmegaConf
    from planning_eval import run_planning_eval

    manifest = json.loads(args.manifest.read_text())
    entries = manifest["indices"]
    _, _, _, _, solver, n_steps, terminal_weight = ENVS[args.env]
    overrides = [
        f"policy={args.checkpoint.resolve()}", f"seed={args.seed}",
        f"eval.num_eval={len(entries)}", f"+eval.manifest_path={args.manifest.resolve()}",
        f"solver={solver}", f"solver.n_steps={n_steps}",
        "solver.num_samples=300", "solver.topk=30", "solver.batch_size=1",
        f"planning_cost.mode={args.cost}", f"planning_cost.terminal_weight={terminal_weight}",
        "+planning_cost.mse_blend=0.0",
    ]
    if args.cache_dir:
        overrides.append(f"cache_dir={args.cache_dir}")
    if args.pilot:
        overrides += ["solver.num_samples=16", "solver.n_steps=2", "solver.topk=4"]
    with hydra.initialize_config_dir(version_base=None, config_dir=str(args.source / "config/eval")):
        cfg = hydra.compose(config_name=args.env, overrides=overrides)
    pl.seed_everything(args.seed, workers=True)
    model = swm.wm.utils.load_pretrained(str(args.checkpoint.resolve()))
    result = run_planning_eval(model, cfg)
    successes = np.asarray(result["metrics"]["episode_successes"], dtype=bool)
    if len(successes) != len(entries):
        raise RuntimeError("Per-episode outcome count differs from the manifest")
    cfg_dict = OmegaConf.to_container(cfg, resolve=False)
    output = {
        "env": args.env, "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "planning_seed": args.seed, "cost": args.cost, "pilot": args.pilot,
        "episodes": [{**entry, "success": bool(ok)} for entry, ok in zip(entries, successes)],
        "success_rate_percent": float(100 * successes.mean()),
        "evaluation_time_seconds": result["evaluation_time"],
        "config": cfg_dict, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(f"Saved {len(entries)} paired outcomes to {args.output}", flush=True)


if __name__ == "__main__":
    main()
