"""Staged, single-seed D4 Full Base run. The default stage only prints a plan."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

import torch
from torch.utils.data import DataLoader, Subset

from check_data import FORMAL_SPLITS, inspect_mat
from wifo_upa.config import ModelConfig
from wifo_upa.data import LazyMatCSIDataset
from wifo_upa.evaluate import parameter_count
from wifo_upa.model import UPAMAE
from wifo_upa.runtime import atomic_path, isolated_rng, save_json, seed_all
from wifo_upa.train import DEFAULT_RATIOS, Trainer


ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = ROOT / "configs" / "full_base_geometry.yaml"
PROTOCOL = {
    "name": "d4-full-base-seed17-v1",
    "model_type": "upa",
    "model_config": "configs/full_base_geometry.yaml",
    "parameter_count": 21326720,
    "dataset": "D4",
    "sample_shape": [16, 32, 4, 8],
    "epochs": 200,
    "warmup_epochs": 5,
    "effective_batch_size": 128,
    "lr": 5e-4,
    "weight_decay": 0.05,
    "grad_clip": 1.0,
    "task_schedule": "sequential",
    "ratios": DEFAULT_RATIOS,
    "spatial_types": ["antenna"],
    "precision": "tf32",
    "noise_snr_db": 20.0,
    "seed": 17,
    "validation_seed": 10017,
    "selection_tasks": ["random", "temporal", "frequency"],
    "nmse_reduction": "mean_of_per_sample_ratios",
    "samples": {"training": 9000, "validation": 1000, "inference": 2000},
}
STAGES = ("plan", "download", "prepare", "benchmark", "train", "resume", "evaluate")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="plan")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "d4")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "d4-full-base-seed17")
    parser.add_argument("--micro-batch", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.micro_batch <= 0 or 128 % args.micro_batch:
        parser.error("--micro-batch must be a positive divisor of 128")
    if args.eval_batch_size is None:
        args.eval_batch_size = args.micro_batch
    if not 0 < args.eval_batch_size <= 128 or args.num_workers < 0:
        parser.error("evaluation batch size must be 1-128; workers must be non-negative")
    args.data_root = args.data_root.resolve()
    args.run_dir = args.run_dir.resolve()
    args.grad_accum_steps = 128 // args.micro_batch
    return args


def full_config() -> ModelConfig:
    config = ModelConfig.from_yaml(MODEL_CONFIG)
    expected = ModelConfig(
        embed_dim=512, decoder_embed_dim=512, spatial_types=("antenna",)
    )
    if config.to_dict() != expected.to_dict():
        raise ValueError("Full Base config changed; refusing a silently modified D4 protocol")
    return config


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_paths() -> list[Path]:
    paths = [ROOT / "pyproject.toml", ROOT / "requirements.txt"]
    for folder, pattern in (("src", "*.py"), ("scripts", "*.py"), ("configs", "*.yaml")):
        paths.extend((ROOT / folder).rglob(pattern))
    return sorted(paths)


def source_sha256() -> str:
    digest = hashlib.sha256()
    for path in source_paths():
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0")
        digest.update(file_sha256(path).encode() + b"\0")
    return digest.hexdigest()


def manifest_path(args: argparse.Namespace) -> Path:
    return args.data_root / "prepared" / "d4-manifest.json"


def verify_manifest(args: argparse.Namespace) -> dict[str, Path]:
    manifest = json.loads(manifest_path(args).read_text(encoding="utf-8"))
    if (manifest.get("version") != 1 or manifest.get("dataset") != "D4"
            or manifest.get("sample_shape") != PROTOCOL["sample_shape"]
            or set(manifest.get("splits", {})) != set(PROTOCOL["samples"])):
        raise ValueError("invalid D4 manifest; run the prepare stage first")
    paths = {}
    for filename, (role, expected_samples) in FORMAL_SPLITS.items():
        path = args.data_root / "prepared" / "D4" / filename
        record = manifest["splits"][role]
        if (record["raw"]["samples"] != expected_samples
                or Path(record["raw"]["path"]).name != filename
                or Path(record["prepared"]["path"]).resolve() != path.resolve()
                or record["prepared"]["checked_samples"] != expected_samples):
            raise ValueError(f"invalid {role} split provenance or sample count")
        actual = inspect_mat(path, "D4", expected_samples, scan_all=True, sha256=True, require_hdf5=True)
        if actual["sha256"] != record["prepared"]["sha256"]:
            raise ValueError(f"{role} data changed since preparation; refusing to train/evaluate")
        paths[role] = path
    return paths


def cuda_environment(device_name: str) -> dict:
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("D4 production stages require NVIDIA CUDA; CPU fallback is disabled")
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    if capability[0] < 8:
        raise RuntimeError("the frozen TF32 run requires an Ampere-or-newer GPU")
    packages = {
        name: importlib.metadata.version(name)
        for name in ("torch", "numpy", "scipy", "h5py", "pyyaml", "wifo-upa")
    }
    return {
        "gpu": properties.name,
        "total_memory_bytes": properties.total_memory,
        "capability": list(capability),
        "visible_gpu_count": torch.cuda.device_count(),
        "device": str(device),
        "python": sys.version.split()[0],
        "cuda_version": torch.version.cuda,
        "packages": packages,
    }


def run_contract(args: argparse.Namespace, environment: dict) -> dict:
    micro_batches = math.ceil(9000 / args.micro_batch)
    return {
        "protocol": PROTOCOL,
        "config": json.loads(json.dumps(full_config().to_dict())),
        "micro_batch": args.micro_batch,
        "grad_accum_steps": args.grad_accum_steps,
        "eval_batch_size": args.eval_batch_size,
        "num_workers": args.num_workers,
        "micro_batches_per_epoch": micro_batches,
        "optimizer_updates_per_epoch": math.ceil(micro_batches / args.grad_accum_steps),
        "last_update_samples": 9000 % 128,
        "data_manifest_sha256": file_sha256(manifest_path(args)),
        "source_sha256": source_sha256(),
        "environment": environment,
    }


def pretrain_command(args: argparse.Namespace, paths: dict[str, Path]) -> list[str]:
    command = [
        sys.executable, "-u", str(ROOT / "scripts" / "pretrain.py"),
        "--config", str(MODEL_CONFIG), "--model-type", "upa",
        "--data", f"D4={paths['training']}",
        "--val-data", f"D4={paths['validation']}",
        "--epochs", "200", "--warmup-epochs", "5",
        "--batch-size", str(args.micro_batch), "--grad-accum-steps", str(args.grad_accum_steps),
        "--eval-batch-size", str(args.eval_batch_size), "--num-workers", str(args.num_workers),
        "--lr", "0.0005", "--weight-decay", "0.05", "--task-schedule", "sequential",
        "--precision", "tf32", "--seed", "17", "--val-seed", "10017",
        "--val-every", "1", "--save-every", "1", "--device", args.device, "--pin-memory",
        "--checkpoint", str(args.run_dir / "last.pt"),
        "--best-checkpoint", str(args.run_dir / "best.pt"),
        "--history", str(args.run_dir / "history.json"),
        "--metadata-json", str(args.run_dir / "run.json"),
    ]
    if args.stage == "resume":
        command.append("--resume")
    return command


def evaluation_command(args: argparse.Namespace, paths: dict[str, Path]) -> list[str]:
    return [
        sys.executable, "-u", str(ROOT / "scripts" / "evaluate_checkpoint.py"),
        "--config", str(MODEL_CONFIG), "--checkpoint", str(args.run_dir / "best.pt"),
        "--dataset", "D4", "--source", "mat", "--mat-path", str(paths["inference"]),
        "--batch-size", str(args.eval_batch_size), "--seed", "17", "--device", args.device,
        "--precision", "tf32", "--output", str(args.run_dir / "test-best.json"),
    ]


def execute(command: list[str]) -> None:
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def benchmark(args: argparse.Namespace, paths: dict[str, Path], contract: dict) -> dict:
    if (args.run_dir / "run.json").exists() or (args.run_dir / "last.pt").exists():
        raise ValueError("do not re-tune an active run; use a separate run directory")
    receipt_path = args.run_dir / "preflight.json"
    save_json(receipt_path, {"ok": False, "contract": contract})
    seed_all(17)
    dataset = LazyMatCSIDataset(
        [paths["training"]], [(4, 8)], max_samples_per_file=384, preload=args.num_workers > 0
    )
    loader_options = {"num_workers": args.num_workers, "pin_memory": True}
    trainer = Trainer(
        UPAMAE(full_config()), device=args.device, precision="tf32",
        task_schedule="sequential", grad_accum_steps=args.grad_accum_steps,
    )
    if parameter_count(trainer.model) != PROTOCOL["parameter_count"]:
        raise ValueError("unexpected Full Base parameter count")
    trainer.make_scheduler(total_steps=200 * 71, warmup_steps=5 * 71)
    warmup = DataLoader(Subset(dataset, range(128)), batch_size=args.micro_batch, **loader_options)
    measured = DataLoader(Subset(dataset, range(128, 384)), batch_size=args.micro_batch, **loader_options)
    trainer.train_epoch(warmup)
    metrics = trainer.train_epoch(measured)
    eval_samples = min(384, max(64, args.eval_batch_size))
    eval_loader = DataLoader(
        Subset(dataset, range(eval_samples)), batch_size=args.eval_batch_size, **loader_options
    )
    with isolated_rng(10017):
        evaluation = {task: trainer.evaluate_task(eval_loader, task) for task in trainer.available_tasks()}
    if any(not math.isfinite(result["nmse"]) for result in evaluation.values()):
        raise RuntimeError("non-finite preflight evaluation")
    checkpoint = args.run_dir / "preflight.pt"
    trainer.save_checkpoint(checkpoint, epoch=0)
    if trainer.load_checkpoint(checkpoint, require_reproducible=True) != 0:
        raise RuntimeError("preflight checkpoint round-trip failed")
    peak_memory = max([metrics["peak_memory_bytes"]] + [result["peak_memory_bytes"] for result in evaluation.values()])
    if peak_memory > contract["environment"]["total_memory_bytes"] * 0.9:
        raise RuntimeError("less than 10% GPU memory headroom; benchmark a smaller micro/evaluation batch")
    samples_per_second = metrics["samples"] / metrics["train_time_seconds"]
    validation_seconds = sum(result["inference_time_seconds"] for result in evaluation.values())
    estimated_epoch_seconds = 9000 / samples_per_second + 1000 / eval_samples * validation_seconds
    receipt = {
        "ok": True, "contract": contract, "train": metrics, "evaluation_on_training_only": evaluation,
        "peak_memory_bytes": peak_memory, "samples_per_second": samples_per_second,
        "rough_200_epoch_hours_excluding_checkpoint_io": 200 * estimated_epoch_seconds / 3600,
        "note": "Short warmed-up estimate, not a runtime or cost guarantee. No inference data was evaluated.",
    }
    save_json(receipt_path, receipt)
    return receipt


def require_preflight(args: argparse.Namespace, contract: dict) -> dict:
    receipt = json.loads((args.run_dir / "preflight.json").read_text(encoding="utf-8"))
    if receipt.get("ok") is not True or receipt.get("contract") != contract:
        raise ValueError("a successful matching CUDA benchmark is required; code/data/batch/environment changed")
    return receipt


def snapshot_source(args: argparse.Namespace) -> None:
    with atomic_path(args.run_dir / "source.tar.gz") as temporary:
        with tarfile.open(temporary, "w:gz") as archive:
            for path in source_paths():
                archive.add(path, arcname=str(path.relative_to(ROOT)))


def require_complete_training(args: argparse.Namespace, contract: dict) -> dict:
    last = torch.load(args.run_dir / "last.pt", map_location="cpu", weights_only=True)
    extra = last.get("extra", {})
    history = extra.get("history", [])
    if (last.get("epoch") != 200 or extra.get("run_metadata") != contract or len(history) != 200):
        raise ValueError("final inference requires all 200 completed D4 epochs, not a smoke/partial checkpoint")
    for epoch, record in enumerate(history, start=1):
        training = record.get("train", {})
        validation = record.get("validation", {}).get("D4", {})
        if (record.get("epoch") != epoch or training.get("samples") != 9000
                or training.get("optimizer_steps") != 71
                or set(validation) != set(DEFAULT_RATIOS)
                or any(result.get("samples") != 1000 for result in validation.values())):
            raise ValueError(f"epoch {epoch} did not use the full training/validation protocol")
    best = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=True)
    if (best.get("epoch") != extra.get("best_epoch")
            or best.get("extra", {}).get("run_metadata") != contract
            or best.get("extra", {}).get("best_score") != extra.get("best_score")):
        raise ValueError("best checkpoint does not match the validation selection recorded in last.pt")
    return {"epoch": last["epoch"], "best_epoch": best["epoch"]}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    full_config()
    paths = {
        role: args.data_root / "prepared" / "D4" / filename
        for filename, (role, _) in FORMAL_SPLITS.items()
    }
    if args.stage == "plan":
        print(json.dumps({
            "stage": "plan_only_no_download_no_training",
            "protocol": PROTOCOL,
            "micro_batch": args.micro_batch, "grad_accum_steps": args.grad_accum_steps,
            "eval_batch_size": args.eval_batch_size, "updates_per_epoch": 71, "last_update_samples": 40,
            "data_root": str(args.data_root), "run_dir": str(args.run_dir),
            "stages": list(STAGES),
            "training_command_after_successful_benchmark": shlex.join(pretrain_command(args, paths)),
            "evaluation_command_after_epoch_200": shlex.join(evaluation_command(args, paths)),
        }, indent=2))
        return
    if args.stage == "download":
        execute([
            sys.executable, str(ROOT / "scripts" / "download_api.py"), "--datasets", "D4",
            "--files", *FORMAL_SPLITS, "--output", str(args.data_root / "raw"),
        ])
        return
    if args.stage == "prepare":
        execute([
            sys.executable, str(ROOT / "scripts" / "prepare_d4.py"),
            "--raw-root", str(args.data_root / "raw"), "--output-root", str(args.data_root / "prepared"),
        ])
        return
    environment = cuda_environment(args.device)
    paths = verify_manifest(args)
    contract = run_contract(args, environment)
    if args.stage == "benchmark":
        print(json.dumps(benchmark(args, paths, contract), indent=2))
        return
    receipt = require_preflight(args, contract)
    run_path = args.run_dir / "run.json"
    if args.stage == "train":
        if any((args.run_dir / name).exists() for name in ("last.pt", "best.pt", "history.json")):
            raise ValueError("training artifacts exist; use resume, not train")
        if run_path.exists() and json.loads(run_path.read_text(encoding="utf-8")) != contract:
            raise ValueError("run directory belongs to a different protocol")
        save_json(run_path, contract)
        snapshot_source(args)
    elif not run_path.exists() or json.loads(run_path.read_text(encoding="utf-8")) != contract:
        raise ValueError("saved run contract differs from the current code/data/batch/environment")
    if args.stage in ("train", "resume"):
        free_memory, _ = torch.cuda.mem_get_info(torch.device(args.device))
        if free_memory < receipt["peak_memory_bytes"] * 1.1:
            raise RuntimeError("not enough currently free GPU memory for the validated configuration")
        execute(pretrain_command(args, paths))
    else:
        completed = require_complete_training(args, contract)
        execute(evaluation_command(args, paths))
        results = json.loads((args.run_dir / "test-best.json").read_text(encoding="utf-8"))
        if results["samples"] != 2000 or any(result["samples"] != 2000 for result in results["tasks"].values()):
            raise RuntimeError("final inference did not cover all 2000 samples")
        save_json(args.run_dir / "completion.json", dict(
            completed, status="complete", inference_samples=2000,
            best_checkpoint_sha256=file_sha256(args.run_dir / "best.pt"),
            source_sha256=contract["source_sha256"],
            data_manifest_sha256=contract["data_manifest_sha256"],
        ))


if __name__ == "__main__":
    main()
