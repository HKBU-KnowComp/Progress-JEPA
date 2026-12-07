"""Provenance and progress records for the rebuttal's independent training runs."""

import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch.callbacks import Callback
from omegaconf import OmegaConf


def atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def state_hash(model, backbone_only=False):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        if backbone_only and key.startswith(("dist_head.", "reach_head.")):
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def write_training_provenance(run_dir, cfg, model, train_set, val_set):
    def index_hash(subset):
        return hashlib.sha256(np.asarray(subset.indices, dtype="<i8").tobytes()).hexdigest()

    payload = {
        "training_seed": int(cfg.seed),
        "split_seed": int(cfg.seed if cfg.get("split_seed") is None else cfg.split_seed),
        "torch_seed_at_initialization": torch.initial_seed(),
        "initial_model_sha256": state_hash(model),
        "initial_backbone_sha256": state_hash(model, backbone_only=True),
        "train_indices_sha256": index_hash(train_set),
        "val_indices_sha256": index_hash(val_set),
        "train_examples": len(train_set),
        "val_examples": len(val_set),
        "train_batches_per_epoch": len(train_set) // int(cfg.loader.batch_size),
        "micro_batch_size": int(cfg.loader.batch_size),
        "gradient_accumulation": int(cfg.trainer.accumulate_grad_batches),
        "configured_epochs": int(cfg.trainer.max_epochs),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "torch_version": torch.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_json(Path(run_dir) / "training_provenance.json", payload)


class TrainingAuditCallback(Callback):
    """Record finite loss and throughput without treating pilot runs as results."""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.previous_end = None
        self.intervals = []
        self.started = None

    def on_train_start(self, trainer, pl_module):
        self.started = time.monotonic()

    def on_train_epoch_start(self, trainer, pl_module):
        self.previous_end = None
        self.intervals = []

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if batch_idx == 0:
            cfg = json.loads((self.run_dir / "training_provenance.json").read_text())["config"]
            if cfg.get("strict_optimizer_protocol", False):
                expected = cfg["trainer"]["accumulate_grad_batches"]
                if list(pl_module._optimizer_frequencies.values()) != [expected]:
                    raise RuntimeError("Actual optimizer frequency differs from the protocol")
                if list(pl_module._optimizer_gradient_clip_val.values()) != [cfg["trainer"]["gradient_clip_val"]]:
                    raise RuntimeError("Actual gradient clipping differs from the protocol")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        value = float(loss.detach().item()) if torch.is_tensor(loss) else None
        if value is not None and not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite training loss at batch {batch_idx}")
        now = time.monotonic()
        if self.previous_end is not None and batch_idx >= 8:
            self.intervals.append(now - self.previous_end)
        self.previous_end = now
        if (batch_idx + 1) % 20 == 0 or batch_idx + 1 == trainer.num_training_batches:
            atomic_json(self.run_dir / "training_progress.json", {
                "epoch": trainer.current_epoch + 1,
                "batch": batch_idx + 1,
                "batches_this_epoch": int(trainer.num_training_batches),
                "global_step": trainer.global_step,
                "optimizer_frequencies": pl_module._optimizer_frequencies,
                "learning_rates": [group["lr"] for opt in trainer.optimizers for group in opt.param_groups],
                "loss": value,
                "elapsed_training_seconds": now - self.started,
                "mean_seconds_per_batch_after_warmup": (
                    statistics.mean(self.intervals) if self.intervals else None
                ),
                "max_cuda_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
            })

    def on_train_end(self, trainer, pl_module):
        atomic_json(self.run_dir / "training_finished.json", {
            "epochs_completed": trainer.current_epoch,
            "global_step": trainer.global_step,
            "elapsed_training_seconds": time.monotonic() - self.started,
        })
