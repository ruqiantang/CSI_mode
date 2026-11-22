"""Compare frozen checkpoints with identical D4 inputs, noise and physical masks."""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import hashlib
import json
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
    TASKS, add_fixed_awgn, file_sha256, load_adapter, make_common_mask,
    physical_mask, sample_nmse, validate_iq,
)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def save_report(output: Path, report: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "runs/baseline-assets")
    parser.add_argument("--upa-checkpoint", type=Path, default=ROOT / "runs/d4-full-base-seed17-backup/best-inference.pt")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--models", nargs="+", choices=("upa", "wifo", "wifo2"), default=["upa", "wifo", "wifo2"])
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--samples", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-check", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing evaluation report")
    if args.batch_size <= 0 or args.progress_every <= 0 or (args.samples is not None and args.samples <= 0):
        parser.error("sample, batch and progress counts must be positive")
    if len(set(args.models)) != len(args.models) or len(set(args.tasks)) != len(args.tasks):
        parser.error("model and task selections must not contain duplicates")
    if args.mode == "full" and (args.split != "test" or args.samples not in (None, 2000)):
        parser.error("full evaluation requires the complete 2000-sample final test split")
    if args.mode == "smoke" and args.split != "validation":
        parser.error("use validation data for preparation; reserve final test data")
    device = torch.device(args.device)
    if device.type not in ("cpu", "mps", "cuda"):
        parser.error("supported devices are cpu, mps and cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; do not start a paid GPU for preparation")
    if device.type == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable; use CPU for preparation")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    specifications_path = ROOT / "configs/official_baselines.json"
    specifications = json.loads(specifications_path.read_text())["models"]
    input_source = str(args.input.resolve())
    if args.input.suffix == ".npz":
        with np.load(args.input, allow_pickle=False) as archive:
            if str(archive["split"]) != args.split:
                parser.error("requested split differs from the exported data split")
            samples = torch.from_numpy(archive["iq"].copy()).float()
            sample_indices = archive["indices"].tolist()
            if "source" in archive:
                input_source = str(archive["source"])
        validate_iq(samples)
        if len(sample_indices) != len(samples) or len(set(sample_indices)) != len(samples):
            parser.error("exported sample indices are incomplete or duplicated")
        dataset = samples
    else:
        dataset = LazyMatCSIDataset([args.input], [(4, 8)])
        sample_indices = list(range(len(dataset)))
    sample_count = args.samples or (8 if args.mode == "smoke" else len(dataset))
    if sample_count > len(dataset) or (args.mode == "full" and (len(dataset) != 2000 or sample_count != 2000)):
        parser.error("input length does not match the requested evaluation")
    report = {
        "protocol": "d4-official-aligned-v2", "mode": args.mode, "complete": False,
        "created_at_beijing": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "split": args.split, "samples": sample_count, "sample_indices": sample_indices[:sample_count],
        "input": str(args.input.resolve()), "input_sha256": file_sha256(args.input),
        "input_source": input_source, "antenna_geometry": [4, 8],
        "device": str(device), "torch_version": torch.__version__, "precision": "fp32",
        "requested_models": args.models, "requested_tasks": args.tasks,
        "asset_specification_sha256": file_sha256(specifications_path),
        "evaluation_source_sha256": {
            str(source_path.relative_to(ROOT)): file_sha256(source_path)
            for source_path in sorted([Path(__file__).resolve(), *(ROOT / "src/wifo_upa").glob("*.py")])
        },
        "batch_size": args.batch_size, "seed": args.seed, "noise_snr_db": 20.0,
        "noise_protocol": "CPU seeded I/Q noise scaled by fixed evaluation batch mean power",
        "nmse_reduction": "mean_of_per_sample_masked_power_ratios",
        "target_columns": ["noisy_target", "clean_target"],
        "mask_protocol": {
            "temporal": "last 50 percent of time patches",
            "frequency": "last 50 percent of frequency patches",
            "random_block": "85 percent on shared 4x4x4 time/antenna/frequency blocks; floor visible count",
            "spatial_group": "25 percent of antennas, selecting whole contiguous four-antenna groups",
        },
        "not_original_upa_random_or_independent_antenna_protocol": True,
        "official_inference_paths": {
            "temporal": "unaltered native temporal branch, including its positional-index convention",
            "frequency": "unaltered native fre branch, including its positional-index convention",
            "random_block": "native random branch with externally fixed block mask",
            "spatial_group": "exploratory forced block mask through native random branch; neither released interface supports an antenna task",
        },
        "comparison_tiers": {
            "primary": ["temporal", "frequency"],
            "aligned_block_reconstruction": ["random_block"],
            "exploratory_not_paper_spatial_benchmark": ["spatial_group"],
        },
        "training_budget_matched": False,
        "models": {},
    }
    expected_fingerprint = None
    for model_name in args.models:
        print(f"LOADING {model_name}", flush=True)
        adapter = load_adapter(model_name, args.assets_dir, specifications, args.upa_checkpoint, device)
        model_report = {**adapter.metadata, "tasks": {}, "native_checks": {}}
        report["models"][model_name] = model_report
        fingerprint = hashlib.sha256()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for task in args.tasks:
            noisy_scores, clean_scores = [], []
            elapsed_seconds = 0.0
            for start in range(0, sample_count, args.batch_size):
                stop = min(start + args.batch_size, sample_count)
                if isinstance(dataset, torch.Tensor):
                    clean = dataset[start:stop]
                else:
                    complex_batch = torch.stack([dataset[index] for index in range(start, stop)])
                    complex_batch = complex_batch.reshape(stop - start, 16, 32, 32).permute(0, 1, 3, 2)
                    clean = torch.stack((complex_batch.real, complex_batch.imag), dim=1).float()
                validate_iq(clean)
                fixture_seed = args.seed + TASKS.index(task) * 1_000_003 + start
                noisy = add_fixed_awgn(clean, fixture_seed)
                mask = make_common_mask(tuple(clean.shape), task, fixture_seed + 10_000_019)
                fingerprint.update(task.encode())
                fingerprint.update(noisy.numpy().tobytes())
                fingerprint.update(mask.numpy().tobytes())
                noisy_device = noisy.to(device)
                if args.native_check and start == 0 and model_name != "upa":
                    native = adapter.predict_native_forward(noisy_device, mask, task)
                    adapted = adapter.predict(noisy_device, mask, task=task)
                    difference = float((native - adapted).abs().max())
                    torch.testing.assert_close(native, adapted, atol=3e-5, rtol=3e-4)
                    model_report["native_checks"][task] = {
                        "passed": True, "maximum_absolute_difference": difference,
                        "check": "complete official forward with duplicate noise disabled; exact native target packing",
                    }
                synchronize(device)
                started = time.perf_counter()
                prediction = adapter.predict(noisy_device, mask, task=task)
                synchronize(device)
                elapsed_seconds += time.perf_counter() - started
                selected = physical_mask(mask)
                noisy_scores.extend(sample_nmse(prediction, noisy, selected).tolist())
                clean_scores.extend(sample_nmse(prediction, clean, selected).tolist())
                if (start // args.batch_size + 1) % args.progress_every == 0 or stop == sample_count:
                    report["progress"] = {
                        "stage": "running", "model": model_name, "task": task,
                        "completed_samples": stop, "total_samples": sample_count,
                        "nmse_noisy_target_so_far": float(np.mean(noisy_scores)),
                        "nmse_clean_target_so_far": float(np.mean(clean_scores)),
                        "updated_at_beijing": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                    }
                    save_report(args.output, report)
                    print(f"PROGRESS {model_name} {task} {stop}/{sample_count}", flush=True)
            model_report["tasks"][task] = {
                "samples": len(noisy_scores), "nmse_noisy_target": float(np.mean(noisy_scores)),
                "nmse_clean_target": float(np.mean(clean_scores)),
                "per_sample_nmse_noisy_target": noisy_scores, "per_sample_nmse_clean_target": clean_scores,
                "inference_seconds_including_cpu_output_transfer": elapsed_seconds,
                "actual_mask_ratio": float(mask.float().mean()),
            }
            print(f"{model_name} {task}: noisy={np.mean(noisy_scores):.8f} clean={np.mean(clean_scores):.8f} samples={len(noisy_scores)}", flush=True)
        model_report["fixture_sha256"] = fingerprint.hexdigest()
        if expected_fingerprint is None:
            expected_fingerprint = fingerprint.hexdigest()
        elif fingerprint.hexdigest() != expected_fingerprint:
            raise ValueError("models were not evaluated on identical noise/mask fixtures")
        model_report["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        report["models"][model_name] = model_report
        save_report(args.output, report)
        del adapter
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
    report["complete"] = True
    report["progress"] = {"stage": "complete"}
    report["completed_at_beijing"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    save_report(args.output, report)


if __name__ == "__main__":
    main()
