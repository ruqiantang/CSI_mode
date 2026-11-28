"""Fixed three-seed V2: Full UPA + HeterCSI Output KD + CA-KS.

No CPU/MPS fallback, smoke training, lambda search, or alternate feature layers.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train_frequency_kd import require_rented_cuda, verify_admission
from wifo_upa.ca_ks import CAKSConfig, CrossAttentionKnowledgeSelection
from wifo_upa.config import ModelConfig
from wifo_upa.data import LazyMatCSIDataset
from wifo_upa.evaluate import parameter_count
from wifo_upa.frequency_distillation_v2 import (
    FrequencyCAKSDistillationTrainer,
    frequency_ca_ks_preflight,
)
from wifo_upa.hetercsi_teacher import HeterCSIFrequencyTeacher
from wifo_upa.model import UPAMAE
from wifo_upa.noise import check_checkpoint_noise
from wifo_upa.official_comparison import file_sha256
from wifo_upa.runtime import isolated_rng, save_json, seed_all


EXPECTED_TRAINING = {
    "epochs": 5,
    "batch_size": 128,
    "eval_batch_size": 128,
    "grad_accum_steps": 1,
    "lr": 1e-5,
    "weight_decay": 0.05,
    "warmup_epochs": 0,
    "grad_clip": 1.0,
    "val_seed": 10017,
    "precision": "tf32",
    "noise_snr_db": 20.0,
}
STUDENT_PARAMETERS = 21_326_720


def load_experiment_configuration(path: Path) -> tuple[CAKSConfig, dict]:
    with path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict) or set(payload) != {"ca_ks", "training"}:
        raise ValueError("V2 config must contain exactly ca_ks and training sections")
    ca_ks = CAKSConfig.from_dict(payload["ca_ks"])
    training = payload["training"]
    if training != EXPECTED_TRAINING:
        raise ValueError(
            "V2 formal protocol is fixed at five epochs, batch 128, V1 optimization, "
            "TF32 and 20 dB; do not tune it in the config"
        )
    return ca_ks, dict(training)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/full_base_geometry.yaml")
    parser.add_argument("--v2-config", type=Path, default=ROOT / "configs/hetercsi_frequency_kd_v2.yaml")
    parser.add_argument("--student-init", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-assets", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--candidate-config", type=Path, default=ROOT / "configs/d4_public_candidates.json")
    parser.add_argument(
        "--admission-report",
        type=Path,
        default=ROOT / "docs/results/hetercsi-frequency-kd/teacher-admission-summary.json",
    )
    parser.add_argument("--seed", type=int, choices=(17, 42, 73), required=True)
    parser.add_argument("--device", required=True, help="explicit rented CUDA device, for example cuda:0")
    parser.add_argument("--confirm-rented-gpu", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="read configs, report structure and paths only; no data/checkpoint/model loading",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    return args


def _artifact_paths(output_dir: Path) -> list[Path]:
    return [output_dir / name for name in ("run.json", "last.pt", "best.pt", "history.json")]


def validate_configuration(args: argparse.Namespace) -> dict:
    """Fail closed on paths/contracts without opening MAT or checkpoint content."""
    load_experiment_configuration(args.v2_config)
    ModelConfig.from_yaml(args.config)
    files = {
        "student initialization": args.student_init,
        "training data": args.train_data,
        "validation data": args.val_data,
        "candidate config": args.candidate_config,
        "admission report": args.admission_report,
    }
    if args.teacher_checkpoint is not None:
        files["teacher checkpoint"] = args.teacher_checkpoint
    for name, path in files.items():
        if not path.is_file():
            raise ValueError(f"required {name} file does not exist: {path}")
    if not args.teacher_assets.is_dir():
        raise ValueError(f"teacher assets directory does not exist: {args.teacher_assets}")
    specification = json.loads(args.candidate_config.read_text())["models"]["heter"]
    if args.teacher_checkpoint is None:
        default = args.teacher_assets / "weights" / specification["weight_filename"]
        if not default.is_file():
            raise ValueError(f"default teacher checkpoint does not exist: {default}")
    # Structural admission validation only; large SHA256 checks happen after CUDA authorization.
    from train_frequency_kd import normalize_admission_report
    normalize_admission_report(json.loads(args.admission_report.read_text()))
    if not args.resume and any(path.exists() for path in _artifact_paths(args.output_dir)):
        raise ValueError("training artifacts exist; choose a new seed directory or --resume")
    if args.resume and not (args.output_dir / "last.pt").is_file():
        raise ValueError("--resume requires the auxiliary training last.pt")
    return {
        "validated": True,
        "protocol": "hetercsi-frequency-output-ca-ks-v2",
        "seed": args.seed,
        "device": args.device,
        "note": "configuration, admission structure and paths only; no MAT/checkpoint/model loaded",
    }


def main() -> None:
    args = parse_args()
    if args.validate_only:
        print(json.dumps(validate_configuration(args), indent=2, sort_keys=True))
        return
    # Authorization precedes every dataset, checkpoint, model and output operation.
    device = require_rented_cuda(args)
    ca_ks_config, training = load_experiment_configuration(args.v2_config)
    if not args.resume and any(path.exists() for path in _artifact_paths(args.output_dir)):
        raise ValueError("training artifacts exist; choose a new seed directory or --resume")
    if args.resume and not (args.output_dir / "last.pt").is_file():
        raise ValueError("--resume requires the auxiliary training last.pt")

    train_dataset = LazyMatCSIDataset([args.train_data], [(4, 8)])
    val_dataset = LazyMatCSIDataset([args.val_data], [(4, 8)])
    if train_dataset.shapes != [(16, 32, 4, 8)] or val_dataset.shapes != [(16, 32, 4, 8)]:
        raise ValueError("both files must use D4 [T,K,Nh,Nv]=[16,32,4,8]")
    if len(train_dataset) != 9000 or len(val_dataset) != 1000:
        raise ValueError("V2 requires the fixed 9000-sample train and 1000-sample validation splits")

    config = ModelConfig.from_yaml(args.config)
    if config.noise_snr_db != training["noise_snr_db"]:
        raise ValueError("student and V2 AWGN protocols differ")
    student_sha256 = file_sha256(args.student_init)
    verify_admission(args, student_sha256)
    payload = torch.load(args.student_init, map_location="cpu", weights_only=True)
    check_checkpoint_noise(config.noise_snr_db, payload)
    if payload.get("extra", {}).get("config", config.to_dict()) != config.to_dict():
        raise ValueError("student initialization config differs from --config")

    seed_all(args.seed)
    model = UPAMAE(config)
    model.load_state_dict(payload["model"], strict=True)
    if parameter_count(model) != STUDENT_PARAMETERS:
        raise ValueError("V2 requires the unchanged 21,326,720-parameter Full UPA Base")
    specification = json.loads(args.candidate_config.read_text())["models"]["heter"]
    with isolated_rng(29017):
        teacher = HeterCSIFrequencyTeacher(
            args.teacher_assets, specification, device, args.teacher_checkpoint
        )
    # Auxiliary initialization cannot shift V1's student AWGN/mask random stream.
    with isolated_rng(args.seed + 600_000):
        ca_ks = CrossAttentionKnowledgeSelection(ca_ks_config)
    trainer = FrequencyCAKSDistillationTrainer(
        model,
        teacher=teacher,
        ca_ks=ca_ks,
        ca_ks_config=ca_ks_config,
        lr=training["lr"],
        weight_decay=training["weight_decay"],
        grad_clip=training["grad_clip"],
        precision=training["precision"],
        device=device,
        grad_accum_steps=training["grad_accum_steps"],
    )
    steps_per_epoch = math.ceil(
        math.ceil(len(train_dataset) / training["batch_size"]) / training["grad_accum_steps"]
    )
    trainer.make_scheduler(
        training["epochs"] * steps_per_epoch,
        training["warmup_epochs"] * steps_per_epoch,
    )
    settings = {
        "protocol": "hetercsi-frequency-output-ca-ks-v2",
        "supervision_target": "clean_csi",
        "teacher_input": "student_noisy_target_and_identical_frequency_mask",
        "student_feature_layer": "decoder_norm output before pred; gradients retained",
        "teacher_feature_layer": "official decoder_norm output before decoder_pred; no_grad",
        "config": config.to_dict(),
        "ca_ks": ca_ks_config.to_dict(),
        "student_init": str(args.student_init.resolve()),
        "student_init_sha256": student_sha256,
        "teacher_checkpoint_sha256": teacher.checkpoint_sha256,
        "train_data": str(args.train_data.resolve()),
        "val_data": str(args.val_data.resolve()),
        "train_data_sha256": file_sha256(args.train_data),
        "val_data_sha256": file_sha256(args.val_data),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "student_parameter_count": parameter_count(model),
        "auxiliary_parameter_count": trainer.auxiliary_parameter_count,
        "training_settings": dict(training, seed=args.seed, device=str(device), num_workers=args.num_workers),
    }
    if args.resume:
        previous = json.loads((args.output_dir / "run.json").read_text())
        if previous != json.loads(json.dumps(settings, sort_keys=True)):
            raise ValueError("saved run contract differs from resume settings")
        start_epoch = trainer.load_training_checkpoint(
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
                train_dataset[index]
                for index in range(min(training["batch_size"], len(train_dataset)))
            ]).to(trainer.device)
            preflight = frequency_ca_ks_preflight(trainer, preflight_batch)
        preflight.update(
            student_checkpoint_strict_load=True,
            teacher_checkpoint_strict_load=True,
            single_epoch_checkpoint_save="checked after epoch 1",
            scientific_result=True,
        )
        save_json(args.output_dir / "preflight.json", preflight)

    generator = torch.Generator()
    loader_options = {
        "num_workers": args.num_workers,
        "pin_memory": trainer.device.type == "cuda",
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=training["batch_size"],
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=training["eval_batch_size"], **loader_options
    )
    print(
        f"train_samples={len(train_dataset)} val_samples={len(val_dataset)} "
        f"seed={args.seed} lambda_kd={ca_ks_config.lambda_kd} "
        f"lambda_caks={ca_ks_config.lambda_caks} updates_per_epoch={steps_per_epoch} "
        f"resume_epoch={start_epoch}",
        flush=True,
    )
    for epoch in range(start_epoch, training["epochs"]):
        generator.manual_seed(args.seed + epoch)
        metrics = trainer.train_epoch(train_loader, epoch)
        with isolated_rng(training["val_seed"]):
            validation = {
                task: trainer.evaluate_task(val_loader, task)
                for task in ("temporal", "frequency", "random", "spatial")
            }
        score = validation["frequency"]["nmse"]
        improved = best_score is None or score < best_score
        if improved:
            best_score, best_epoch = score, epoch + 1
        record = {
            "epoch": epoch + 1,
            "train": metrics,
            "validation": validation,
            "selection_frequency_nmse": score,
            "next_lr": trainer.optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        extra = dict(settings, history=history, best_score=best_score, best_epoch=best_epoch)
        if improved:
            trainer.save_student_checkpoint(args.output_dir / "best.pt", epoch + 1, extra)
        trainer.save_training_checkpoint(args.output_dir / "last.pt", epoch + 1, extra)
        save_json(args.output_dir / "history.json", history)
        print(
            f"epoch={epoch + 1}/{training['epochs']} total={metrics['loss']:.8f} "
            f"gt={metrics['gt_loss']:.8f} kd={metrics['kd_loss']:.8f} "
            f"caks={metrics['caks_loss']:.8f} "
            f"attention_entropy={metrics['ca_ks_attention']['entropy']:.6f} "
            f"val_frequency={score:.8f} best_epoch={best_epoch}",
            flush=True,
        )
    teacher.assert_frozen()


if __name__ == "__main__":
    main()
