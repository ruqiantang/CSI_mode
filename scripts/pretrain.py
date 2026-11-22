"""Mixed-dataset pretraining with resumable checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from wifo_upa.baseline import WiFoLikeBaseline
from wifo_upa.config import ModelConfig
from wifo_upa.data import (
    DATASET_SHAPES,
    LazyMatCSIDataset,
    ShapeBucketBatchSampler,
)
from wifo_upa.model import UPAMAE
from wifo_upa.runtime import isolated_rng, save_json, seed_all
from wifo_upa.train import Trainer


DataSpec = Tuple[str, Path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--model-type", choices=("upa", "baseline"), default="upa"
    )
    parser.add_argument(
        "--data",
        action="append",
        required=True,
        metavar="DATASET=PATH",
        help="MATLAB v7.3 training file, e.g. D1=data/D1/X_train.mat",
    )
    parser.add_argument(
        "--val-data",
        action="append",
        default=[],
        metavar="DATASET=PATH",
        help="Optional held-out validation file",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument(
        "--task-schedule", choices=("sample", "sequential"), default="sequential"
    )
    parser.add_argument(
        "--precision",
        choices=("tf32", "bf16", "fp16", "fp32"),
        default="tf32",
        help="training precision; tf32 is the WiFo paper default",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="deprecated alias for --precision fp16",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--samples-per-dataset", type=int, default=None)
    parser.add_argument("--val-samples-per-dataset", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--val-seed", type=int, default=10017)
    parser.add_argument("--best-checkpoint", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--metadata-json", type=Path)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--preload",
        action="store_true",
        help="read all training samples into RAM up front (fork-safe for num_workers>0)",
    )
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--prefetch-factor", type=int, default=None)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    if args.amp:
        args.precision = "fp16"
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size
    if args.history is None:
        args.history = args.checkpoint.with_suffix(".history.json")
    if args.val_data and args.best_checkpoint is None:
        args.best_checkpoint = args.checkpoint.with_name(
            args.checkpoint.stem + ".best" + args.checkpoint.suffix
        )
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("--epochs and --batch-size must be positive")
    if args.warmup_epochs < 0 or args.warmup_epochs > args.epochs:
        parser.error("warmup epochs must be between 0 and --epochs")
    if args.save_every <= 0:
        parser.error("--save-every must be positive")
    if args.grad_accum_steps <= 0 or args.eval_batch_size <= 0 or args.val_every <= 0:
        parser.error("accumulation steps, evaluation batch size and validation interval must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("learning rate must be positive and weight decay non-negative, both finite")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.prefetch_factor is not None and args.prefetch_factor <= 0:
        parser.error("--prefetch-factor must be positive")
    if args.num_workers == 0 and (args.persistent_workers or args.prefetch_factor is not None):
        parser.error("persistent workers and prefetch factor require --num-workers > 0")
    if args.samples_per_dataset is not None and args.samples_per_dataset <= 0:
        parser.error("--samples-per-dataset must be positive")
    if args.val_samples_per_dataset is not None and args.val_samples_per_dataset <= 0:
        parser.error("--val-samples-per-dataset must be positive")
    if args.best_checkpoint is not None and not args.val_data:
        parser.error("--best-checkpoint requires held-out --val-data")
    outputs = [path.resolve() for path in (args.checkpoint, args.best_checkpoint, args.history) if path is not None]
    if len(set(outputs)) != len(outputs):
        parser.error("last checkpoint, best checkpoint and history must have distinct paths")
    if args.resume and not args.checkpoint.exists():
        parser.error(f"resume checkpoint does not exist: {args.checkpoint}")
    if not args.resume and args.checkpoint.exists():
        parser.error(f"checkpoint already exists: {args.checkpoint}")
    if not args.resume and any(path.exists() for path in outputs):
        parser.error("output artifacts already exist; use --resume or a new output directory")
    return args


def parse_data_specs(
    values: Sequence[str],
) -> List[DataSpec]:
    specs = []
    for value in values:
        dataset, separator, path = value.partition("=")
        if not separator or not path or dataset not in DATASET_SHAPES:
            raise ValueError(f"invalid DATASET=PATH value: {value!r}")
        specs.append((dataset, Path(path)))
    return specs


def make_dataset(specs: Sequence[DataSpec], max_samples: int | None, preload: bool = False):
    return LazyMatCSIDataset(
        [path for _, path in specs],
        [DATASET_SHAPES[dataset].upa for dataset, _ in specs],
        max_samples_per_file=max_samples,
        preload=preload,
    )


def validate_data_specs(train_specs: Sequence[DataSpec], val_specs: Sequence[DataSpec]) -> None:
    train_paths = [path.resolve() for _, path in train_specs]
    val_paths = [path.resolve() for _, path in val_specs]
    if len(set(train_paths)) != len(train_paths) or len(set(val_paths)) != len(val_paths):
        raise ValueError("duplicate data files are not permitted")
    if set(train_paths) & set(val_paths):
        raise ValueError("training and held-out validation files must be disjoint")
    if len({name for name, _ in val_specs}) != len(val_specs):
        raise ValueError("use one validation file per dataset")


def validate_epoch(trainer: Trainer, loaders: dict, seed: int) -> tuple[dict, float]:
    with isolated_rng(seed):
        results = {
            name: {
                task: trainer.evaluate_task(loader, task)
                for task in trainer.available_tasks()
            }
            for name, loader in loaders.items()
        }
    scores = [
        metrics[task]["nmse"]
        for metrics in results.values()
        for task in ("random", "temporal", "frequency")
    ]
    if any(not math.isfinite(task["nmse"]) or not math.isfinite(task["nmse_full"])
           for metrics in results.values() for task in metrics.values()):
        raise RuntimeError("non-finite validation NMSE")
    return results, sum(scores) / len(scores)


def main() -> None:
    args = parse_args()
    try:
        train_specs = parse_data_specs(args.data)
        val_specs = parse_data_specs(args.val_data)
        validate_data_specs(train_specs, val_specs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    seed_all(args.seed)

    preload = args.preload or args.num_workers > 0
    dataset = make_dataset(train_specs, args.samples_per_dataset, preload=preload)
    sampler = ShapeBucketBatchSampler(dataset, args.batch_size, seed=args.seed)
    config = ModelConfig.from_yaml(args.config)
    model = (
        WiFoLikeBaseline(config)
        if args.model_type == "baseline"
        else UPAMAE(config)
    )
    trainer = Trainer(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        task_schedule=args.task_schedule,
        precision=args.precision,
        device=args.device,
        grad_accum_steps=args.grad_accum_steps,
    )

    steps_per_epoch = math.ceil(len(sampler) / args.grad_accum_steps)
    trainer.make_scheduler(
        total_steps=args.epochs * steps_per_epoch,
        warmup_steps=args.warmup_epochs * steps_per_epoch,
    )
    loader_options = {
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory,
        "persistent_workers": args.persistent_workers,
        "prefetch_factor": args.prefetch_factor,
    }
    loader_generator = torch.Generator()
    loader = DataLoader(dataset, batch_sampler=sampler, generator=loader_generator, **loader_options)
    val_loaders = {
        name: DataLoader(
            make_dataset([(name, path)], args.val_samples_per_dataset, preload=preload),
            batch_size=args.eval_batch_size,
            **loader_options,
        )
        for name, path in val_specs
    }
    metadata = json.loads(args.metadata_json.read_text(encoding="utf-8")) if args.metadata_json else None
    settings = {
        "config": config.to_dict(),
        "model_type": args.model_type,
        "train_data": [[name, str(path.resolve())] for name, path in train_specs],
        "val_data": [[name, str(path.resolve())] for name, path in val_specs],
        "samples_per_dataset": args.samples_per_dataset,
        "val_samples_per_dataset": args.val_samples_per_dataset,
        "precision": args.precision,
        "preload": preload,
        "seed": args.seed,
        "run_metadata": metadata,
        "training_settings": {
            name: getattr(args, name)
            for name in (
                "epochs", "warmup_epochs", "lr", "weight_decay", "task_schedule",
                "batch_size", "grad_accum_steps", "eval_batch_size", "num_workers",
                "pin_memory", "persistent_workers", "prefetch_factor", "val_every", "val_seed",
            )
        },
    }
    start_epoch = 0
    history = []
    best_score = None
    best_epoch = None
    if args.resume:
        start_epoch = trainer.load_checkpoint(
            args.checkpoint, expected_extra=settings, require_reproducible=True
        )
        history = trainer.checkpoint_extra["history"]
        best_score = trainer.checkpoint_extra["best_score"]
        best_epoch = trainer.checkpoint_extra["best_epoch"]
        save_json(args.history, history)
    print(
        f"samples={len(dataset)} micro_batch={args.batch_size} "
        f"accumulation={args.grad_accum_steps} nominal_effective_batch={args.batch_size * args.grad_accum_steps} "
        f"updates_per_epoch={steps_per_epoch} resume_epoch={start_epoch}", flush=True,
    )

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        loader_generator.manual_seed(args.seed + epoch)
        metrics = trainer.train_epoch(loader, epoch=epoch)
        if not math.isfinite(metrics["loss"]):
            raise RuntimeError(f"non-finite loss at epoch {epoch + 1}")
        print(
            f"epoch={epoch + 1}/{args.epochs} loss={metrics['loss']:.6f} "
            f"batches={int(metrics['batches'])} "
            f"samples={int(metrics['samples'])} updates={int(metrics['optimizer_steps'])} "
            f"time={metrics['train_time_seconds']:.3f}s "
            f"train_flops={int(metrics['estimated_forward_flops'])} "
            f"peak_memory_bytes={int(metrics['peak_memory_bytes'])}", flush=True,
        )
        record = {"epoch": epoch + 1, "train": metrics, "next_lr": trainer.optimizer.param_groups[0]["lr"]}
        improved = False
        if val_loaders and ((epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs):
            evaluation, score = validate_epoch(trainer, val_loaders, args.val_seed)
            record.update({"validation": evaluation, "selection_nmse": score})
            improved = best_score is None or score < best_score
            if improved:
                best_score, best_epoch = score, epoch + 1
            print(f"validation_nmse={score:.8f} best_epoch={best_epoch}", flush=True)
        history.append(record)
        extra = dict(settings, history=history, best_score=best_score, best_epoch=best_epoch)
        if improved:
            trainer.save_checkpoint(args.best_checkpoint, epoch=epoch + 1, extra=extra)
        if (epoch + 1 - start_epoch) % args.save_every == 0 or epoch + 1 == args.epochs:
            trainer.save_checkpoint(args.checkpoint, epoch=epoch + 1, extra=extra)
            print(f"checkpoint={args.checkpoint}", flush=True)
        save_json(args.history, history)


if __name__ == "__main__":
    main()
