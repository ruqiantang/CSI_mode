"""Fair Full UPA Frequency continuation with optional frozen HeterCSI KD."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wifo_upa.config import ModelConfig
from wifo_upa.data import LazyMatCSIDataset, SyntheticCSIDataset
from wifo_upa.frequency_distillation import FrequencyDistillationTrainer, frequency_preflight
from wifo_upa.hetercsi_teacher import HeterCSIFrequencyTeacher
from wifo_upa.noise import check_checkpoint_noise
from wifo_upa.model import UPAMAE
from wifo_upa.official_comparison import file_sha256
from wifo_upa.runtime import isolated_rng, save_json, seed_all


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/full_base_geometry.yaml")
    parser.add_argument("--student-init", type=Path, required=True)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--val-data", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lambda-kd", type=float, required=True)
    parser.add_argument("--teacher-assets", type=Path)
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--candidate-config", type=Path, default=ROOT / "configs/d4_public_candidates.json")
    parser.add_argument("--admission-report", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--val-seed", type=int, default=10017)
    parser.add_argument("--precision", choices=("tf32", "bf16", "fp16", "fp32"), default="tf32")
    parser.add_argument("--device", help="explicit CUDA device, for example cuda:0")
    parser.add_argument(
        "--confirm-rented-gpu", action="store_true",
        help="explicitly authorize model execution on a rented CUDA GPU",
    )
    parser.add_argument(
        "--validate-only", action="store_true",
        help="validate arguments, configuration syntax and paths without loading data or weights",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--smoke-test", action="store_true", help="synthetic engineering check, never an experiment result")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size
    positive = (args.epochs, args.batch_size, args.eval_batch_size, args.grad_accum_steps)
    if any(value <= 0 for value in positive) or args.num_workers < 0:
        parser.error("epochs, batches and accumulation must be positive; workers non-negative")
    if not math.isfinite(args.lambda_kd) or args.lambda_kd < 0:
        parser.error("--lambda-kd must be finite and non-negative")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.weight_decay < 0:
        parser.error("invalid optimizer settings")
    if not 0 <= args.warmup_epochs <= args.epochs:
        parser.error("warmup must be between zero and epochs")
    if args.smoke_test:
        if args.train_data or args.val_data:
            parser.error("--smoke-test uses synthetic data; do not pass MAT paths")
    elif not args.train_data or not args.val_data:
        parser.error("formal training requires --train-data and --val-data")
    if args.lambda_kd > 0 and not args.teacher_assets:
        parser.error("KD requires --teacher-assets")
    if args.lambda_kd > 0 and not args.smoke_test and not args.admission_report:
        parser.error("KD requires a passing full-validation --admission-report")
    return args


def require_rented_cuda(args: argparse.Namespace) -> torch.device:
    """Fail closed before any dataset, checkpoint, model or output operation."""
    if not args.confirm_rented_gpu:
        raise RuntimeError(
            "refusing model execution: pass --confirm-rented-gpu on a rented GPU server"
        )
    if not args.device:
        raise RuntimeError("refusing model execution: explicitly pass --device cuda:N")
    try:
        device = torch.device(args.device)
    except (TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"invalid --device {args.device!r}; expected cuda:N") from error
    if device.type != "cuda" or device.index is None:
        raise RuntimeError("CPU, MPS and unindexed CUDA devices are forbidden; use --device cuda:N")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to fall back to CPU or MPS")
    if device.index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device index {device.index} is not present")
    torch.cuda.get_device_properties(device)
    return device


def validate_configuration(args: argparse.Namespace) -> dict:
    """Perform read-only local validation without opening MAT or checkpoint payloads."""
    files = {"config": args.config, "student_init": args.student_init}
    if not args.smoke_test:
        files.update(train_data=args.train_data, val_data=args.val_data)
    if args.lambda_kd > 0:
        files["candidate_config"] = args.candidate_config
        if args.teacher_checkpoint is not None:
            files["teacher_checkpoint"] = args.teacher_checkpoint
        if not args.smoke_test:
            files["admission_report"] = args.admission_report
    for name, path in files.items():
        if path is None or not path.is_file():
            raise ValueError(f"required {name} file does not exist: {path}")
    if args.lambda_kd > 0:
        if not args.teacher_assets.is_dir():
            raise ValueError(f"teacher assets directory does not exist: {args.teacher_assets}")
        specification = json.loads(args.candidate_config.read_text())["models"]["heter"]
        if args.teacher_checkpoint is None:
            checkpoint = (
                args.teacher_assets / "weights" / specification["weight_filename"]
            )
            if not checkpoint.is_file():
                raise ValueError(f"default teacher checkpoint does not exist: {checkpoint}")
    ModelConfig.from_yaml(args.config)
    if args.admission_report is not None:
        normalize_admission_report(json.loads(args.admission_report.read_text()))
    artifacts = [args.output_dir / name for name in ("run.json", "last.pt", "best.pt", "history.json")]
    if not args.resume and any(path.exists() for path in artifacts):
        raise ValueError("training artifacts exist; choose a new directory or --resume")
    if args.resume and not (args.output_dir / "last.pt").is_file():
        raise ValueError("--resume requires last.pt")
    return {
        "validated": True,
        "mode": "smoke-test" if args.smoke_test else "formal-training",
        "lambda_kd": args.lambda_kd,
        "device": args.device,
        "note": "configuration and paths only; no MAT data, checkpoints or models were loaded",
    }


def make_datasets(args: argparse.Namespace):
    if args.smoke_test:
        return SyntheticCSIDataset("D4", 2, args.seed), SyntheticCSIDataset("D4", 2, args.seed + 1)
    train = LazyMatCSIDataset([args.train_data], [(4, 8)], args.max_train_samples)
    val = LazyMatCSIDataset([args.val_data], [(4, 8)], args.max_val_samples)
    if train.shapes != [(16, 32, 4, 8)] or val.shapes != [(16, 32, 4, 8)]:
        raise ValueError("both files must contain D4 [T,K,Nh,Nv]=[16,32,4,8]")
    if not args.smoke_test and args.max_train_samples is None and len(train) != 9000:
        raise ValueError("the formal D4 training split must contain all 9000 samples")
    if not args.smoke_test and args.max_val_samples is None and len(val) != 1000:
        raise ValueError("the formal D4 validation split must contain all 1000 samples")
    return train, val


def _admission_field(mapping: dict, key: str, path: str):
    if key not in mapping:
        raise ValueError(f"admission report is missing {path}{key}")
    return mapping[key]


def _admission_mapping(mapping: dict, key: str, path: str) -> dict:
    value = _admission_field(mapping, key, path)
    if not isinstance(value, dict):
        raise ValueError(f"admission report field {path}{key} must be an object")
    return value


def normalize_admission_report(report: dict) -> dict:
    """Normalize and fully validate the original and tracked summary formats."""
    if not isinstance(report, dict):
        raise ValueError("admission report must be a JSON object")
    models = _admission_mapping(report, "models", "")
    full_upa = _admission_mapping(models, "full_upa", "models.")
    hetercsi = _admission_mapping(models, "hetercsi", "models.")
    if "sha256" in report:
        hashes = _admission_mapping(report, "sha256", "")
        validation_sha = _admission_field(hashes, "validation_data", "sha256.")
        student_sha = _admission_field(hashes, "student_checkpoint", "sha256.")
        teacher_sha = _admission_field(hashes, "teacher_checkpoint", "sha256.")
        full_nmse = _admission_field(full_upa, "frequency_nmse", "models.full_upa.")
        teacher_nmse = _admission_field(hetercsi, "frequency_nmse", "models.hetercsi.")
        frequency_mask = _admission_field(report, "frequency_mask", "")
        supervision_target = _admission_field(report, "supervision_target", "")
    else:
        teacher_checkpoint = _admission_mapping(report, "teacher_checkpoint", "")
        full_metrics = _admission_mapping(full_upa, "clean_target", "models.full_upa.")
        teacher_metrics = _admission_mapping(hetercsi, "clean_target", "models.hetercsi.")
        validation_sha = _admission_field(report, "input_sha256", "")
        student_sha = _admission_field(report, "student_checkpoint_sha256", "")
        teacher_sha = _admission_field(
            teacher_checkpoint, "inference_checkpoint_sha256", "teacher_checkpoint."
        )
        full_nmse = _admission_field(full_metrics, "nmse", "models.full_upa.clean_target.")
        teacher_nmse = _admission_field(
            teacher_metrics, "nmse", "models.hetercsi.clean_target."
        )
        frequency_mask = _admission_field(report, "mask", "")
        # The original format identifies its target structurally through clean_target.
        supervision_target = "clean CSI"
    normalized = {
        "protocol": _admission_field(report, "protocol", ""),
        "split": _admission_field(report, "split", ""),
        "task": _admission_field(report, "task", ""),
        "samples": _admission_field(report, "samples", ""),
        "noise_snr_db": _admission_field(report, "noise_snr_db", ""),
        "supervision_target": supervision_target,
        "frequency_mask": frequency_mask,
        "validation_data_sha256": validation_sha,
        "student_checkpoint_sha256": student_sha,
        "teacher_checkpoint_sha256": teacher_sha,
        "full_frequency_nmse": full_nmse,
        "teacher_frequency_nmse": teacher_nmse,
        "teacher_admitted": _admission_field(report, "teacher_admitted", ""),
    }
    expected = {
        "protocol": "d4-validation-frequency-common-v1",
        "split": "validation",
        "task": "frequency",
        "supervision_target": "clean CSI",
        "frequency_mask": "last 16 of 32 subcarriers",
    }
    for key, expected_value in expected.items():
        if normalized[key] != expected_value:
            raise ValueError(
                f"admission report {key} must be {expected_value!r}, got {normalized[key]!r}"
            )
    if type(normalized["samples"]) is not int or normalized["samples"] != 1000:
        raise ValueError("admission report samples must be integer 1000")
    noise = normalized["noise_snr_db"]
    if isinstance(noise, bool) or not isinstance(noise, (int, float)) or noise != 20.0:
        raise ValueError("admission report noise_snr_db must be numeric 20.0")
    if normalized["teacher_admitted"] is not True:
        raise ValueError("admission report teacher_admitted must be true")
    for key in (
        "validation_data_sha256", "student_checkpoint_sha256", "teacher_checkpoint_sha256"
    ):
        value = normalized[key]
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"admission report {key} must be a lowercase SHA256 digest")
    for key in ("full_frequency_nmse", "teacher_frequency_nmse"):
        value = normalized[key]
        if (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
        ):
            raise ValueError(f"admission report {key} must be finite and non-negative")
        normalized[key] = float(value)
    if normalized["teacher_frequency_nmse"] >= normalized["full_frequency_nmse"]:
        raise ValueError("teacher admission requires HeterCSI NMSE below Full UPA NMSE")
    return normalized


def verify_admission(args: argparse.Namespace, student_sha256: str) -> None:
    if args.lambda_kd == 0 or args.smoke_test:
        return
    report = json.loads(args.admission_report.read_text())
    normalized = normalize_admission_report(report)
    specification = json.loads(args.candidate_config.read_text())["models"]["heter"]
    teacher_checkpoint = args.teacher_checkpoint
    if teacher_checkpoint is None:
        teacher_checkpoint = args.teacher_assets / "weights" / specification["weight_filename"]
    actual_validation_sha = file_sha256(args.val_data)
    actual_teacher_sha = file_sha256(teacher_checkpoint)
    mismatches = []
    if normalized["validation_data_sha256"] != actual_validation_sha:
        mismatches.append("validation data/report")
    if normalized["student_checkpoint_sha256"] != student_sha256:
        mismatches.append("student checkpoint/report")
    if normalized["teacher_checkpoint_sha256"] != actual_teacher_sha:
        mismatches.append("teacher checkpoint/report")
    if actual_teacher_sha != specification["weight_sha256"]:
        mismatches.append("teacher checkpoint/candidate config")
    if mismatches:
        raise ValueError("teacher admission SHA256 mismatch: " + ", ".join(mismatches))


def main() -> None:
    args = parse_args()
    if args.validate_only:
        print(json.dumps(validate_configuration(args), indent=2, sort_keys=True))
        return
    device = require_rented_cuda(args)
    args.output_dir = args.output_dir.resolve()
    artifacts = [args.output_dir / name for name in ("run.json", "last.pt", "best.pt", "history.json")]
    if not args.resume and any(path.exists() for path in artifacts):
        raise ValueError("training artifacts exist; choose a new directory or --resume")
    if args.resume and not (args.output_dir / "last.pt").is_file():
        raise ValueError("--resume requires last.pt")
    train_dataset, val_dataset = make_datasets(args)
    config = ModelConfig.from_yaml(args.config)
    student_sha256 = file_sha256(args.student_init)
    verify_admission(args, student_sha256)
    payload = torch.load(args.student_init, map_location="cpu", weights_only=True)
    check_checkpoint_noise(config.noise_snr_db, payload)
    if payload.get("extra", {}).get("config", config.to_dict()) != config.to_dict():
        raise ValueError("student initialization config differs from --config")
    seed_all(args.seed)
    model = UPAMAE(config)
    model.load_state_dict(payload["model"], strict=True)
    teacher = None
    if args.lambda_kd > 0:
        specification = json.loads(args.candidate_config.read_text())["models"]["heter"]
        # Teacher construction has its own RNG scope and cannot change B/C noise parity.
        with isolated_rng(29017):
            teacher = HeterCSIFrequencyTeacher(
                args.teacher_assets, specification, device, args.teacher_checkpoint
            )
    trainer = FrequencyDistillationTrainer(
        model, teacher=teacher, lambda_kd=args.lambda_kd,
        lr=args.lr, weight_decay=args.weight_decay, grad_clip=args.grad_clip,
        precision=args.precision, device=device, grad_accum_steps=args.grad_accum_steps,
    )
    steps_per_epoch = math.ceil(math.ceil(len(train_dataset) / args.batch_size) / args.grad_accum_steps)
    trainer.make_scheduler(
        args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    )
    settings = {
        "protocol": "hetercsi-frequency-output-kd-v2",
        "supervision_target": "clean_csi",
        "teacher_input": "student_noisy_target_and_identical_frequency_mask",
        "config": config.to_dict(),
        "student_init": str(args.student_init.resolve()),
        "student_init_sha256": student_sha256,
        "teacher_checkpoint_sha256": teacher.checkpoint_sha256 if teacher else None,
        "lambda_kd": args.lambda_kd,
        "train_data": "synthetic-smoke" if args.smoke_test else str(args.train_data.resolve()),
        "val_data": "synthetic-smoke" if args.smoke_test else str(args.val_data.resolve()),
        "train_samples": len(train_dataset), "val_samples": len(val_dataset),
        "smoke_test": args.smoke_test,
        "training_settings": {
            name: getattr(args, name) for name in (
                "epochs", "batch_size", "eval_batch_size", "grad_accum_steps", "lr",
                "weight_decay", "warmup_epochs", "grad_clip", "seed", "val_seed",
                "precision", "device", "num_workers",
            )
        },
    }
    if args.resume:
        previous = json.loads((args.output_dir / "run.json").read_text())
        if previous != json.loads(json.dumps(settings, sort_keys=True)):
            raise ValueError("saved run contract differs from resume settings")
        start_epoch = trainer.load_checkpoint(
            args.output_dir / "last.pt", expected_extra=settings, require_reproducible=True
        )
        history = trainer.checkpoint_extra["history"]
        best_score = trainer.checkpoint_extra["best_score"]
        best_epoch = trainer.checkpoint_extra["best_epoch"]
    else:
        start_epoch = 0
        history, best_score, best_epoch = [], None, None
        save_json(args.output_dir / "run.json", settings)
        with isolated_rng(args.seed + 500_000):
            preflight_batch = torch.stack([
                train_dataset[index] for index in range(min(args.batch_size, len(train_dataset)))
            ]).to(trainer.device)
            preflight = frequency_preflight(trainer, preflight_batch)
        preflight.update(
            student_checkpoint_strict_load=True,
            teacher_checkpoint_strict_load=teacher is not None,
            single_epoch_checkpoint_save="checked after epoch 1",
            scientific_result=not args.smoke_test,
        )
        save_json(args.output_dir / "preflight.json", preflight)
    generator = torch.Generator()
    loader_options = {"num_workers": args.num_workers, "pin_memory": trainer.device.type == "cuda"}
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        generator=generator, **loader_options,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.eval_batch_size, **loader_options)
    print(
        f"train_samples={len(train_dataset)} val_samples={len(val_dataset)} "
        f"lambda_kd={args.lambda_kd} updates_per_epoch={steps_per_epoch} "
        f"resume_epoch={start_epoch}", flush=True,
    )
    for epoch in range(start_epoch, args.epochs):
        generator.manual_seed(args.seed + epoch)
        metrics = trainer.train_epoch(train_loader, epoch)
        with isolated_rng(args.val_seed):
            validation = {
                task: trainer.evaluate_task(val_loader, task)
                for task in ("temporal", "frequency", "random", "spatial")
            }
        score = validation["frequency"]["nmse"]
        improved = best_score is None or score < best_score
        if improved:
            best_score, best_epoch = score, epoch + 1
        record = {
            "epoch": epoch + 1, "train": metrics, "validation": validation,
            "selection_frequency_nmse": score,
            "next_lr": trainer.optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        extra = dict(settings, history=history, best_score=best_score, best_epoch=best_epoch)
        if improved:
            trainer.save_checkpoint(args.output_dir / "best.pt", epoch + 1, extra)
        trainer.save_checkpoint(args.output_dir / "last.pt", epoch + 1, extra)
        save_json(args.output_dir / "history.json", history)
        print(
            f"epoch={epoch + 1}/{args.epochs} total={metrics['loss']:.8f} "
            f"gt={metrics['gt_loss']:.8f} kd={metrics['kd_loss']:.8f} "
            f"val_frequency={score:.8f} best_epoch={best_epoch}", flush=True,
        )
    if teacher is not None:
        teacher.assert_frozen()


if __name__ == "__main__":
    main()
