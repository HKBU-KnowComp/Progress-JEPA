#!/usr/bin/env python3
"""Load archived TD-JEPA state dicts with the installed ViT module layout.

Only parameter names are translated; source files and tensor values are unchanged.
The inverse ViTModel renames are documented by Hugging Face here:
https://github.com/huggingface/transformers/blob/main/src/transformers/conversion_mapping.py
This utility is separate from the running rebuttal experiment snapshot.
"""

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys

import hydra
from omegaconf import OmegaConf
import torch




def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def vit_457_name(name):
    """Reverse the documented modular ViT renames inside JEPA.encoder only."""
    match = re.fullmatch(r"encoder\.layers\.(\d+)\.(.+)", name)
    if match is None:
        return name
    index, tail = match.groups()
    prefixes = {
        "attention.q_proj.": "attention.attention.query.",
        "attention.k_proj.": "attention.attention.key.",
        "attention.v_proj.": "attention.attention.value.",
        "attention.o_proj.": "attention.output.dense.",
        "mlp.fc1.": "intermediate.dense.",
        "mlp.fc2.": "output.dense.",
    }
    for source, target in prefixes.items():
        if tail.startswith(source):
            tail = target + tail[len(source):]
            break
    return f"encoder.encoder.layer.{index}.{tail}"


def load_original_state_dict(checkpoint):
    """Construct from config, translate names if needed, and strictly load on CPU."""
    checkpoint = Path(checkpoint).resolve()
    config_path = checkpoint.with_name("config.json")
    config = json.loads(config_path.read_text())
    model = hydra.utils.instantiate(OmegaConf.create(config)).cpu().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    expected = model.state_dict()
    converted = OrderedDict()
    renames = {}
    for name, value in state.items():
        if not torch.is_tensor(value) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"Non-tensor or non-finite state entry: {name}")
        target = name if name in expected else vit_457_name(name)
        if target in converted:
            raise ValueError(f"Parameter name collision: {name} -> {target}")
        if target not in expected:
            raise ValueError(f"Unexpected parameter: {name} -> {target}")
        if value.shape != expected[target].shape or value.dtype != expected[target].dtype:
            raise ValueError(f"Shape/dtype mismatch: {name} -> {target}")
        converted[target] = value
        if target != name:
            renames[name] = target
    missing = sorted(set(expected) - set(converted))
    if missing:
        raise ValueError(f"Missing parameters: {missing}")
    model.load_state_dict(converted, strict=True)
    loaded = model.state_dict()
    if not all(torch.equal(loaded[name], value) for name, value in converted.items()):
        raise ValueError("Loaded tensor values differ from the archived state")
    report = {
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256(checkpoint),
        "config_sha256": sha256(config_path),
        "state_entries": len(state),
        "renamed_entries": len(renames),
        "renames": renames,
        "all_tensors_finite": True,
        "strict_load_passed": True,
        "loaded_tensors_equal_archived_tensors": True,
    }
    return model, config, report


def check_forward(model, config):
    """Synthetic inference check; this is not a planning success evaluation."""
    torch.manual_seed(20260928)
    frames = config["predictor"]["num_frames"]
    size = config["encoder"]["image_size"]
    action_dim = config["action_encoder"]["input_dim"]
    with torch.inference_mode():
        encoded = model.encode({
            "pixels": torch.randn(1, frames, 3, size, size),
            "action": torch.randn(1, frames, action_dim),
        })
        predicted = model.predict(encoded["emb"], encoded["act_emb"])
        distance = model.distance(encoded["emb"][:, 0], predicted[:, -1])
    outputs = {"embedding": encoded["emb"], "prediction": predicted, "distance": distance}
    if not all(bool(torch.isfinite(value).all()) for value in outputs.values()):
        raise ValueError("Non-finite synthetic forward output")
    return {"passed": True, "device": "cpu", "seed": 20260928,
            "output_shapes": {name: list(value.shape) for name, value in outputs.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dirs", nargs="+", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "stable-pretraining", "stable-worldmodel")},
        "name_conversion_reference": "https://github.com/huggingface/transformers/blob/main/src/transformers/conversion_mapping.py",
        "source_files_modified": False,
        "shared_environment_modified": False,
        "planning_success_evaluated": False,
        "historical_forward_equivalence_verified": False,
        "checks": [],
    }
    for directory in args.checkpoint_dirs:
        try:
            model, config, checked = load_original_state_dict(directory / "weights_epoch_10.pt")
            checked["synthetic_forward"] = check_forward(model, config)
            checked["status"] = "PASS"
            del model
        except Exception as error:
            checked = {"directory": str(directory), "status": "FAIL", "error": repr(error)}
        report["checks"].append(checked)
        print(directory.name, directory.parent.name, checked["status"], flush=True)
    report["all_passed"] = all(item["status"] == "PASS" for item in report["checks"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
