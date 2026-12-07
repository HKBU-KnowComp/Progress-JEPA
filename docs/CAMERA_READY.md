# Camera-ready reproduction materials

This guide covers the Push-T training studies and the Two-Room shortest-path reference reported in [Appendices D and E of Progress-JEPA](https://arxiv.org/html/2607.25337v4). The [checkpoint catalog](../results/camera_ready/checkpoint_catalog.json) lists configurations, training records, and weight hashes for the 22 Push-T models. Training requires the datasets. Evaluating saved models also requires their checkpoint weights.

## Recompute the reported statistics without a GPU

From the repository root, in an environment with NumPy and SciPy:

```bash
python -m pip install numpy scipy
python scripts/reproduce_camera_ready.py --verify --output outputs/camera_ready_summary.json
```

This reads the original binary outcomes (126 evaluation records, including additional RC-aux validation records), verifies per-record rates and episode alignment, and recomputes:

- The target-gradient 2×2 factorial: 70.4±3.7 / 57.0±43.5 / 74.3±2.3 / 79.8±2.9%.
- The five-training-seed comparison: Progress-JEPA 76.4±1.8%, local RC-aux 74.9±3.4%.
- Five approximate paired 95% intervals, with shared resampling indices across methods for training runs, planner seeds and goals. The low rollout-only training run is retained.
- The five validation-based cost choices: all select L2, before evaluating separate test state-goal pairs.
- The Two-Room shortest-path reference at both grid resolutions, including goal-level bootstrap intervals.

`results/camera_ready/expected.json` records the independently audited reference values. `pusht_outcomes.json` preserves the episode IDs, start indices, binary outcomes, original source-file hashes and checkpoint hashes; private machine paths and scheduler metadata are omitted. Evaluation seeds are 20260714, 7 and 11. Each trained model's test score averages 600 outcomes (3 seeds × 200 goals); SD is then computed across the trained models, not across 600 binary samples.

## Training protocols

The scientific training snapshots under `experiments/camera_ready/` retain the implementation actually used. Their hashes are in `results/camera_ready/snapshot_hashes.json`. These snapshots are deliberately separate from the root implementation so the two gradient conventions cannot silently replace each other.

| Study | Prediction-target gradients | Training seeds | Arms |
|---|---|---|---|
| Five-run comparison | Stopped | 3072–3076 | `td_rollout`, `rc_aux` |
| Loss factorial | Retained | 3072–3074 | `lewm_window8`, `rollout_only`, `td_only`, `td_rollout` |

Both studies use Push-T, split seed 3072, eight-frame windows (3 history + 5 future), microbatch 32, accumulation 4, 10 epochs, AdamW lr 5e-5 / weight decay 1e-3, and 113,060 optimizer updates on the original dataset. Active TD / rollout / SIGReg weights are 1 / 0.5 / 0.09. The five-run study uses RC-aux's respective auxiliary losses. The target-gradient factorial shares saved initial backbone/projector/predictor/action-encoder tensors within each seed; the two TD arms also share the head. This is a matched factorial, not a full reproduction of every official LeWM training setting.

Set `STABLEWM_HOME` to the dataset/checkpoint cache, as described in the main README. On shared CPU hosts, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` avoids excessive import/startup thread overhead. Training requires the original Push-T data and an appropriate GPU. Commands below launch one run; repeat for every listed seed and arm. `--dry-run` prints the command without loading data or launching training.

```bash
# Independent stop-gradient run (repeat for both arms and all five seeds).
python scripts/train_camera_ready.py --study stop_gradient --arm td_rollout --seed 3072 --dry-run

# Generate the three shared initializations for the factorial (CPU; writes weights).
python scripts/initialize_camera_ready.py --output checkpoints/factorial_initialization

# Repeat for all four factorial arms and all three seeds.
python scripts/train_camera_ready.py --study target_gradient --arm td_rollout --seed 3072 \
  --initialization checkpoints/factorial_initialization/seed_3072.pt --dry-run
```

Remove `--dry-run` only when ready to train. The wrapper launches fresh runs; cluster-specific interruption/recovery launchers are not included. The archived experiments used recoverable full-state checkpoints and some runs were resumed; these commands do not promise bitwise identical replay of interruption histories. Check `training_finished.json` for the completed epoch/update budget and `training_provenance.json` for initialization and split hashes.

## Evaluate saved models

Use each model's fixed final `weights_epoch_10.pt`, together with its adjacent `config.json`. The new 200-goal manifest differs from the original 50-goal main-table manifest. Keep the manifest and planner budget fixed across methods.

```bash
python scripts/evaluate_checkpoint.py --env pusht \
  --checkpoint "$STABLEWM_HOME/checkpoints/camera_ready/target_gradient/td_rollout/seed_3072/weights_epoch_10.pt" \
  --source experiments/camera_ready/target_gradient \
  --manifest eval_manifests/pusht_test_seed20260928_n200.json \
  --seed 20260714 --cost mse --output outputs/example_test.json
```

Use the absolute source path or run from the repository root. Repeat for the three planning seeds. CEM uses 300 candidates, 30 iterations, top-k 30, horizon 5, replanning/action block 5 and evaluation budget 50.

For the five-run cost-selection study, use the `stop_gradient` snapshot, evaluate `mse` and `td_jepa` on `pusht_expert_train_val_seed20260714_n50.json`, freeze the larger mean validation-success choice, then evaluate the separate 200-goal manifest. The stored results preserve all five runs. The statistical script replays the recorded comparisons; it does not perform outcome-based checkpoint selection.

## Independent Two-Room oracle

The included arrays in `results/camera_ready/oracle/` suffice to reproduce the reported correlations. Regenerating the reference graph needs the original simulator version but no training data:

```bash
python scripts/run_oracle_reference.py prepare --output outputs/oracle_new
```

This verifies simulator transitions, independently checks BFS distances, replays shortest-path witnesses and regenerates the two grid resolutions. To rescore original epoch-10 checkpoints, provide a trusted local checkpoint and adjacent `config.json`:

```bash
python scripts/run_oracle_reference.py score --output outputs/oracle_new \
  --model td --checkpoint /path/to/td/weights_epoch_10.pt
```

Repeat for `lewm` and `rc_aux`. Scoring requires a CUDA device. The state-dict compatibility helper only translates the archived ViT parameter names and strictly checks names/shapes/dtypes. Original checkpoints are not yet hosted by this release; the stored score arrays allow statistical reproduction without them. `--data` on the statistics script expects the full camera-ready data directory, not an oracle-only directory.

## What is and is not covered

The release focuses on experiments retained in the final paper. The exploratory Two-Room IQL/curvature adaptations, perturbation and negative-filtering studies from the rebuttal are not added to the paper or this release. Existing original result summaries remain under `results/paper_locked/` and `results/rc_aux_locked/`.

The root trainer includes the previously exercised seed-before-construction, optional fixed-split, strict optimizer-budget and cache-path repairs. Existing configuration names and the default stop-gradient loss remain unchanged. The historical `variant=lewm` is a local baseline, not the official LeWM implementation.

The statistics command has been verified on CPU using the archived results. Running fresh training and checkpoint evaluation requires the matching datasets, model weights where applicable, and the GPU environment described above.
