"""Evaluate a student-only V2 checkpoint on the shared four-task D4 protocol.

No teacher or CA-KS module is constructed. CUDA execution requires explicit
rented-GPU authorization; there is no CPU/MPS fallback.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train_frequency_kd import require_rented_cuda
from wifo_upa.data import LazyMatCSIDataset
from wifo_upa.frequency_distillation_v2 import (
    STUDENT_PARAMETERS,
    validate_student_checkpoint_payload,
)
from wifo_upa.model import UPAMAE
from wifo_upa.official_comparison import (
    TASKS, InferenceAdapter, add_fixed_awgn, file_sha256,
    make_common_mask, physical_mask, sample_nmse,
)
from wifo_upa.runtime import save_json


EVALUATION_BATCH_SIZE = 2
EVALUATION_SEED = 17


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=EVALUATION_BATCH_SIZE)
    parser.add_argument("--device", required=True, help="explicit rented CUDA device, for example cuda:0")
    parser.add_argument("--confirm-rented-gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=EVALUATION_SEED)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing evaluation")
    if args.batch_size != EVALUATION_BATCH_SIZE or args.seed != EVALUATION_SEED:
        parser.error("V2 formal evaluation fixes batch size 2 and seed 17")
    if args.split == "test" and not args.allow_test:
        parser.error("final test requires --allow-test; select checkpoints on validation first")
    if set(args.tasks) != set(TASKS) or len(args.tasks) != len(TASKS):
        parser.error("V2 formal evaluation requires all four tasks exactly once")
    return args


def main() -> None:
    args = parse_args()
    # Authorization precedes checkpoint content, MAT data, model and output creation.
    device = require_rented_cuda(args)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config, ca_ks_metadata = validate_student_checkpoint_payload(payload)
    config.noise_snr_db = None
    model = UPAMAE(config)
    model.load_state_dict(payload["model"], strict=True)
    if sum(parameter.numel() for parameter in model.parameters()) != STUDENT_PARAMETERS:
        raise ValueError("loaded V2 student is not the unchanged 21,326,720-parameter Full UPA")
    model.eval().requires_grad_(False).to(device)
    adapter = InferenceAdapter(
        "upa", model, {"checkpoint_sha256": file_sha256(args.checkpoint)}
    )
    dataset = LazyMatCSIDataset([args.input], [(4, 8)])
    expected_samples = 1000 if args.split == "validation" else 2000
    if len(dataset) != expected_samples:
        raise ValueError(f"{args.split} requires {expected_samples} samples")
    started = time.perf_counter()
    report = {
        "protocol": "d4-official-aligned-v2",
        "source_protocol": "hetercsi-frequency-output-ca-ks-v2",
        "split": args.split,
        "samples": len(dataset),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "noise_snr_db": 20.0,
        "input_sha256": file_sha256(args.input),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_kind": payload["checkpoint_kind"],
        "checkpoint_epoch": payload.get("epoch"),
        "lambda_kd": ca_ks_metadata.lambda_kd,
        "lambda_caks": ca_ks_metadata.lambda_caks,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "deployment_includes_teacher": False,
        "deployment_includes_ca_ks": False,
        "tasks": {},
        "normalization": "none; original physical complex CSI",
        "nmse_reduction": "mean per-sample hidden-region power ratio",
    }
    torch.cuda.reset_peak_memory_stats(device)
    for task in args.tasks:
        task_index = TASKS.index(task)
        task_started = time.perf_counter()
        scores = {"noisy_target": [], "clean_target": []}
        leak = None
        for start in range(0, len(dataset), args.batch_size):
            stop = min(start + args.batch_size, len(dataset))
            H = torch.stack([dataset[index] for index in range(start, stop)])
            H = H.reshape(stop - start, 16, 32, 32).permute(0, 1, 3, 2)
            clean = torch.stack((H.real, H.imag), dim=1).float()
            fixture_seed = args.seed + task_index * 1_000_003 + start
            noisy = add_fixed_awgn(clean, fixture_seed, 20.0)
            mask = make_common_mask(tuple(clean.shape), task, fixture_seed + 10_000_019)
            selected = physical_mask(mask)
            prediction = adapter.predict(noisy.to(device), mask, task)
            if start == 0:
                changed = noisy.clone()
                changed[:, :, selected] = 1000
                leak = float((adapter.predict(changed.to(device), mask, task) - prediction).abs().max())
                if leak != 0:
                    raise ValueError(f"student hidden-input leakage on {task}")
            for target_name, target in (("noisy_target", noisy), ("clean_target", clean)):
                scores[target_name].extend(sample_nmse(prediction, target, selected).tolist())
            if stop % 200 == 0:
                print(f"{task} {stop}/{len(dataset)}", flush=True)
        result = {
            "samples": len(dataset),
            "wall_seconds": time.perf_counter() - task_started,
            "hidden_target_perturbation_max_difference": leak,
        }
        for target, values in scores.items():
            mean = float(np.mean(values))
            result["nmse_" + target] = mean
            result["nmse_db_" + target] = 10 * math.log10(mean)
            result["per_sample_nmse_" + target] = values
        report["tasks"][task] = result
        save_json(args.output, report)
    report["wall_seconds"] = time.perf_counter() - started
    report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    save_json(args.output, report)
    print(f"COMPLETE {args.output}")


if __name__ == "__main__":
    main()
