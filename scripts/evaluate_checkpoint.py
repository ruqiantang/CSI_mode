"""Evaluate a saved checkpoint on public or local MATLAB test data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from wifo_upa.baseline import WiFoLikeBaseline
from wifo_upa.config import ModelConfig
from wifo_upa.data import (
    DATASET_SHAPES,
    LazyMatCSIDataset,
    SyntheticCSIDataset,
    TensorCSIDataset,
    load_mat_csi,
)
from wifo_upa.model import UPAMAE
from wifo_upa.noise import check_checkpoint_noise
from wifo_upa.runtime import isolated_rng, save_json, seed_all
from wifo_upa.train import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", default="D17")
    parser.add_argument(
        "--source", choices=("synthetic", "mat"), default="mat"
    )
    parser.add_argument("--mat-path", type=Path)
    parser.add_argument("--samples", type=int, default=None, help="default: every MAT sample; 8 for synthetic smoke tests")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--precision",
        choices=("tf32", "bf16", "fp16", "fp32"),
        default="tf32",
        help="falls back to the checkpoint's stored precision when present",
    )
    parser.add_argument(
        "--amp", action="store_true", help="deprecated alias for --precision fp16"
    )
    args = parser.parse_args()
    if args.amp:
        args.precision = "fp16"
    if args.source == "mat" and args.mat_path is None:
        parser.error("--source mat requires --mat-path")
    if args.dataset not in DATASET_SHAPES:
        parser.error(f"unknown dataset {args.dataset}")
    if args.batch_size <= 0 or (args.samples is not None and args.samples <= 0):
        parser.error("batch size and an explicit sample count must be positive")
    if args.output is not None and args.output.exists():
        parser.error("evaluation output already exists; choose a new --output path")
    return args


def make_dataset(args: argparse.Namespace):
    if args.source == "synthetic":
        return SyntheticCSIDataset(args.dataset, num_samples=args.samples or 8)
    import h5py

    if h5py.is_hdf5(args.mat_path):
        return LazyMatCSIDataset(
            [args.mat_path], [DATASET_SHAPES[args.dataset].upa],
            max_samples_per_file=args.samples,
        )
    data = load_mat_csi(
        args.mat_path, DATASET_SHAPES[args.dataset].upa
    )[: args.samples]
    return TensorCSIDataset(list(data))


def main() -> None:
    args = parse_args()
    seed_all(args.seed)
    config = ModelConfig.from_yaml(args.config)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    check_checkpoint_noise(config.noise_snr_db, payload)
    stored_config = payload.get("extra", {}).get("config")
    if stored_config is not None and stored_config != config.to_dict():
        raise ValueError("evaluation config does not match checkpoint config")
    model_type = payload.get("extra", {}).get("model_type", "upa")
    model = (
        WiFoLikeBaseline(config)
        if model_type == "baseline"
        else UPAMAE(config)
    )
    model.load_state_dict(payload["model"])

    dataset = make_dataset(args)
    loader = DataLoader(dataset, batch_size=args.batch_size)
    precision = payload.get("precision", args.precision)
    trainer = Trainer(
        model,
        task_schedule=payload.get("task_schedule", "sample"),
        ratios=payload.get("ratios"),
        precision=precision,
        device=args.device,
    )
    with isolated_rng(args.seed):
        tasks = {
            task: trainer.evaluate_task(loader, task)
            for task in trainer.available_tasks()
        }
    results = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": payload.get("epoch"),
        "dataset": args.dataset,
        "samples": len(dataset),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "noise_snr_db": config.noise_snr_db,
        "precision": precision,
        "nmse_reduction": "mean_of_per_sample_ratios",
        "tasks": tasks,
    }
    if args.output is not None:
        save_json(args.output, results)
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
