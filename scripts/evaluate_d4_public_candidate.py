"""Evaluate one frozen candidate against the pinned D4 comparison protocol."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wifo_upa.data import LazyMatCSIDataset
from wifo_upa.official_comparison import (
    TASKS, add_fixed_awgn, file_sha256, make_common_mask, physical_mask, sample_nmse, validate_iq,
)
from wifo_upa.public_candidates import CandidateAdapter, checked_file


def now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def save(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_batch(dataset, start: int, stop: int) -> torch.Tensor:
    if isinstance(dataset, torch.Tensor):
        return dataset[start:stop]
    channel = torch.stack([dataset[index] for index in range(start, stop)])
    channel = channel.reshape(stop - start, 16, 32, 32).permute(0, 1, 3, 2)
    return torch.stack((channel.real, channel.imag), dim=1).float()


def open_dataset(path: Path, mode: str, specification: dict):
    expected = specification["test_input_sha256" if mode == "full" else "validation_input_sha256"]
    checked_file(path, expected)
    if mode == "full":
        dataset = LazyMatCSIDataset([path], [(4, 8)])
        if len(dataset) != 2000:
            raise ValueError("Full evaluation requires the original 2000 final-test samples")
        return dataset
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["split"]) != "validation" or archive["indices"].tolist() != list(range(8)):
            raise ValueError("Smoke evaluation requires the pinned validation indices 0..7")
        data = torch.from_numpy(archive["iq"].copy()).float()
    if tuple(data.shape) != (8, 2, 16, 32, 32):
        raise ValueError("Invalid validation fixture shape")
    validate_iq(data)
    return data


def open_smoke_fixtures(path: Path, specification: dict, clean: torch.Tensor):
    """Use audited noise bytes: CPU random normals can differ across architectures."""
    checked_file(path, specification["validation_fixture_sha256"])
    with np.load(path, allow_pickle=False) as archive:
        fixture = {name: torch.from_numpy(archive[name].copy()) for name in archive.files}
    if not torch.equal(fixture["clean"], clean):
        raise ValueError("Frozen validation fixture does not match the clean samples")
    digest = hashlib.sha256()
    for task_index, task in enumerate(TASKS):
        noisy, masks = fixture[task + "_noisy"], fixture[task + "_masks"]
        if noisy.shape != clean.shape or noisy.dtype != torch.float32:
            raise ValueError("Invalid frozen validation input")
        validate_iq(noisy)
        if tuple(masks.shape) != (4, 4, 8, 8) or masks.dtype != torch.bool:
            raise ValueError("Invalid frozen validation masks")
        for start in range(0, 8, 2):
            seed = 17 + task_index * 1_000_003 + start
            mask = masks[start // 2]
            if not torch.equal(mask, make_common_mask(tuple(noisy[start:start+2].shape),
                                                       task, seed + 10_000_019)):
                raise ValueError("Frozen validation mask differs from the common policy")
            digest.update(task.encode())
            digest.update(noisy[start:start+2].contiguous().numpy().tobytes())
            digest.update(physical_mask(mask).contiguous().numpy().tobytes())
    if digest.hexdigest() != specification["validation_physical_fixture_sha256"]:
        raise ValueError("Frozen validation noise/mask fingerprint differs from reference")
    return fixture


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("rope", "heter"), required=True)
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "assets")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "references")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/d4_public_candidates.json")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing evaluation result")
    cfg = json.loads(args.config.read_text())
    checked_file(ROOT / "src/wifo_upa/official_comparison.py", cfg["common_protocol_sha256"])
    reference_path = args.reference_dir / cfg["reference_report_filename"]
    checked_file(reference_path, cfg["reference_report_sha256"])
    reference = json.loads(reference_path.read_text())
    if (not reference["complete"] or reference["samples"] != 2000 or
            any(m["fixture_sha256"] != cfg["test_fixture_sha256"] for m in reference["models"].values())):
        raise ValueError("Historical comparison reference does not match pinned protocol")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    dataset = open_dataset(args.input, args.mode, cfg)
    smoke_fixtures = (open_smoke_fixtures(
        args.input.parent / cfg["validation_fixture_filename"], cfg, dataset)
        if args.mode == "smoke" else None)
    count = len(dataset)
    report = {
        "protocol": cfg["protocol"], "mode": args.mode, "complete": False,
        "split": "test" if args.mode == "full" else "validation", "samples": count,
        "sample_indices": list(range(count)), "model": args.model,
        "input": str(args.input.resolve()), "input_sha256": file_sha256(args.input),
        "config_sha256": file_sha256(args.config),
        "reference_report_sha256": cfg["reference_report_sha256"],
        "common_protocol_sha256": cfg["common_protocol_sha256"],
        "batch_size": 2, "seed": 17, "noise_snr_db": 20.0, "precision": "fp32",
        "normalization": "unchanged source D4; no target-derived rescaling",
        "nmse_reduction": "mean_of_per_sample_masked_power_ratios",
        "target_columns": ["noisy_target", "clean_target"],
        "all_target_columns_use_noisy_input": True,
        "device": str(device), "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "created_at_beijing": now(), "no_training": True, "tasks": {},
        "progress": {"stage": "loading"},
        "evaluation_code_sha256": file_sha256(Path(__file__)),
        "adapter_code_sha256": file_sha256(ROOT / "src/wifo_upa/public_candidates.py"),
        "noise_fixture_source": "frozen audited validation bytes" if smoke_fixtures is not None
                                else "historical seeded Linux CPU generator",
        "validation_fixture_sha256": cfg["validation_fixture_sha256"]
                                      if smoke_fixtures is not None else None,
    }
    save(args.output, report)
    adapter = CandidateAdapter(args.model, args.assets_dir, cfg["models"][args.model], device)
    report["checkpoint"] = adapter.metadata
    fingerprint, physical_fingerprint = hashlib.sha256(), hashlib.sha256()
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for task_index, task in enumerate(TASKS):
        values = {"noisy_target": [], "clean_target": []}
        task_started = time.perf_counter()
        leak = None
        for start in range(0, count, 2):
            stop = min(start + 2, count)
            clean = read_batch(dataset, start, stop)
            validate_iq(clean)
            fixture_seed = 17 + task_index * 1_000_003 + start
            if smoke_fixtures is None:
                noisy = add_fixed_awgn(clean, fixture_seed, 20.0)
                mask = make_common_mask(tuple(clean.shape), task, fixture_seed + 10_000_019)
            else:
                noisy = smoke_fixtures[task + "_noisy"][start:stop]
                mask = smoke_fixtures[task + "_masks"][start // 2]
            selected = physical_mask(mask)
            for digest, mask_values in ((fingerprint, mask), (physical_fingerprint, selected)):
                digest.update(task.encode())
                digest.update(noisy.contiguous().numpy().tobytes())
                digest.update(mask_values.contiguous().numpy().tobytes())
            prediction = adapter.predict(noisy, mask, task)
            if start == 0:
                changed = noisy.clone()
                replacement = torch.randn(changed[:, :, selected].shape,
                    generator=torch.Generator().manual_seed(2718)) * 100
                changed[:, :, selected] = replacement
                leak = float((adapter.predict(changed, mask, task) - prediction).abs().max())
                if leak != 0:
                    raise ValueError(f"Hidden target leakage detected for {task}: {leak}")
            values["noisy_target"].extend(sample_nmse(prediction, noisy, selected).tolist())
            values["clean_target"].extend(sample_nmse(prediction, clean, selected).tolist())
            if stop % 200 == 0 or stop == count:
                report["progress"] = {"stage": "running", "task": task,
                    "completed_samples": stop, "total_samples": count,
                    "nmse_noisy_target_so_far": float(np.mean(values["noisy_target"])),
                    "nmse_clean_target_so_far": float(np.mean(values["clean_target"])),
                    "elapsed_seconds": time.perf_counter() - started, "updated_at_beijing": now()}
                save(args.output, report)
                print(f"{args.model} {task} {stop}/{count}: "
                      f"noisy={np.mean(values['noisy_target']):.8f} "
                      f"clean={np.mean(values['clean_target']):.8f}", flush=True)
        report["tasks"][task] = {"samples": count,
            "actual_mask_ratio": float(mask.float().mean()),
            "hidden_target_perturbation_max_difference": leak,
            "native_half_axis_mask": task in ("temporal", "frequency"),
            "common_mask_extension": task in ("random_block", "spatial_group"),
            "wall_seconds": time.perf_counter() - task_started}
        for target, scores in values.items():
            mean = float(np.mean(scores))
            report["tasks"][task]["nmse_" + target] = mean
            report["tasks"][task]["nmse_db_" + target] = 10 * math.log10(mean)
            report["tasks"][task]["per_sample_nmse_" + target] = scores
        save(args.output, report)
    report["fixture_sha256"] = fingerprint.hexdigest()
    report["physical_fixture_sha256"] = physical_fingerprint.hexdigest()
    if args.mode == "full":
        if report["fixture_sha256"] != cfg["test_fixture_sha256"]:
            raise ValueError("Inputs/noise/masks differ from the historical 2000-sample comparison")
        report["matches_historical_test_fixture"] = True
    else:
        if report["physical_fixture_sha256"] != cfg["validation_physical_fixture_sha256"]:
            raise ValueError("Validation noise/mask fixture differs from the audited smoke run")
        spec = cfg["models"][args.model]
        smoke_path = args.reference_dir / spec["smoke_reference_filename"]
        checked_file(smoke_path, spec["smoke_reference_sha256"])
        smoke_reference = json.loads(smoke_path.read_text())
        max_difference = 0.0
        for task in TASKS:
            for target in ("noisy_target", "clean_target"):
                actual = np.asarray(report["tasks"][task]["per_sample_nmse_" + target])
                expected = np.asarray(smoke_reference["metrics"][task][target]["per_sample"])
                max_difference = max(max_difference, float(np.max(np.abs(actual - expected))))
                if not np.allclose(actual, expected, rtol=5e-4, atol=3e-5):
                    raise ValueError(f"Pretrained smoke regression failed: {task}/{target}")
        report["smoke_reference_check"] = {"passed": True,
            "max_per_sample_nmse_absolute_difference": max_difference,
            "rtol": 5e-4, "atol": 3e-5}
    adapter.assert_frozen()
    checked_file(args.assets_dir / "weights" / cfg["models"][args.model]["weight_filename"],
                 cfg["models"][args.model]["weight_sha256"])
    report.update(complete=True, completed_at_beijing=now(),
        wall_seconds=time.perf_counter() - started, progress={"stage": "complete"},
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    save(args.output, report)
    print(f"COMPLETE {args.model}: {args.output}", flush=True)


if __name__ == "__main__":
    main()
