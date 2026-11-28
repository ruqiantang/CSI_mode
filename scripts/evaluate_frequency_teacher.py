"""Teacher admission on the formal D4 validation split, never final test."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wifo_upa.data import LazyMatCSIDataset
from wifo_upa.official_comparison import (
    add_fixed_awgn, file_sha256, load_adapter, make_common_mask,
    physical_mask, sample_nmse,
)
from wifo_upa.public_candidates import CandidateAdapter
from wifo_upa.runtime import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--teacher-assets", type=Path, required=True)
    parser.add_argument("--candidate-config", type=Path, default=ROOT / "configs/d4_public_candidates.json")
    parser.add_argument("--input", type=Path, required=True, help="D4 X_test.mat validation file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--student-device", default="cpu")
    parser.add_argument("--teacher-device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing report")
    started = time.perf_counter()
    student = load_adapter(
        "upa", ROOT / "unused", {}, args.student_checkpoint,
        torch.device(args.student_device),
    )
    specification = json.loads(args.candidate_config.read_text())["models"]["heter"]
    teacher = CandidateAdapter(
        "heter", args.teacher_assets, specification, torch.device(args.teacher_device)
    )
    dataset = LazyMatCSIDataset([args.input], [(4, 8)])
    if len(dataset) != 1000:
        raise ValueError("teacher admission requires all 1000 formal validation samples")
    scores = {name: {"noisy_target": [], "clean_target": []} for name in ("full_upa", "hetercsi")}
    times = {name: 0.0 for name in scores}
    leak = None
    for start in range(0, len(dataset), 2):
        stop = min(start + 2, len(dataset))
        H = torch.stack([dataset[index] for index in range(start, stop)])
        H = H.reshape(stop - start, 16, 32, 32).permute(0, 1, 3, 2)
        clean = torch.stack((H.real, H.imag), dim=1).float()
        noisy = add_fixed_awgn(clean, 17 + start, 20.0)
        mask = make_common_mask(tuple(clean.shape), "frequency", 17 + start + 10_000_019)
        selected = physical_mask(mask)
        predictions = {}
        for name, model in (("full_upa", student), ("hetercsi", teacher)):
            before = time.perf_counter()
            prediction = model.predict(noisy, mask, "frequency")
            times[name] += time.perf_counter() - before
            predictions[name] = prediction
            for target_name, target in (("noisy_target", noisy), ("clean_target", clean)):
                scores[name][target_name].extend(sample_nmse(prediction, target, selected).tolist())
        if start == 0:
            changed = noisy.clone()
            changed[:, :, selected] = 1000
            leak = float((teacher.predict(changed, mask, "frequency") - predictions["hetercsi"]).abs().max())
            if leak != 0:
                raise ValueError("HeterCSI hidden-input leakage")
        if stop % 100 == 0:
            print(f"frequency {stop}/1000", flush=True)
    teacher.assert_frozen()
    metrics = {}
    for name in scores:
        metrics[name] = {"inference_seconds": times[name]}
        for target, values in scores[name].items():
            mean = float(np.mean(values))
            metrics[name][target] = {
                "nmse": mean, "nmse_db": 10 * math.log10(mean), "per_sample_nmse": values,
            }
    full_nmse = metrics["full_upa"]["clean_target"]["nmse"]
    heter_nmse = metrics["hetercsi"]["clean_target"]["nmse"]
    improvement = (full_nmse - heter_nmse) / full_nmse * 100
    save_json(args.output, {
        "protocol": "d4-validation-frequency-common-v1", "split": "validation",
        "source_file": "D4/X_test.mat", "samples": 1000, "batch_size": 2,
        "seed": 17, "noise_snr_db": 20.0, "task": "frequency",
        "mask": "last 16 of 32 subcarriers", "normalization": "none; original physical complex CSI",
        "nmse_reduction": "mean per-sample hidden-region power ratio",
        "input_sha256": file_sha256(args.input),
        "student_checkpoint": str(args.student_checkpoint.resolve()),
        "student_checkpoint_sha256": file_sha256(args.student_checkpoint),
        "student_parameters": student.metadata["total_parameters"],
        "teacher_checkpoint": teacher.metadata, "teacher_parameters": teacher.metadata["parameters"],
        "hidden_target_perturbation_max_difference": leak, "models": metrics,
        "teacher_relative_improvement_percent_clean_target": improvement,
        "teacher_admitted": improvement > 0, "wall_seconds": time.perf_counter() - started,
        "device": {"full_upa": args.student_device, "hetercsi": args.teacher_device},
    })
    print(f"Full={full_nmse:.8f} HeterCSI={heter_nmse:.8f} improvement={improvement:.4f}%")


if __name__ == "__main__":
    main()
