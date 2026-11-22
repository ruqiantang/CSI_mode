"""Training loop with sampled or sequential reconstruction tasks."""

from __future__ import annotations

import math
from itertools import islice
import random
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import torch
from torch import nn
from torch.optim import AdamW

from .baseline import WiFoLikeBaseline, baseline_masked_nmse
from .evaluate import (
    estimate_model_flops,
    estimate_baseline_flops,
    masked_nmse,
    nmse_full,
    parameter_count,
    peak_memory_bytes,
)
from .model import UPAMAE
from .noise import check_checkpoint_noise
from .runtime import atomic_path, capture_rng_state, restore_rng_state

DEFAULT_RATIOS = {
    "random": 0.85,
    "temporal": 0.50,
    "frequency": 0.50,
    "spatial": 0.25,
}


class Trainer:
    def __init__(
        self,
        model: UPAMAE,
        lr: float = 5e-4,
        weight_decay: float = 0.05,
        task_schedule: str = "sample",
        ratios: Mapping[str, float] | None = None,
        grad_clip: float | None = 1.0,
        use_amp: bool = False,
        device: torch.device | str | None = None,
        precision: str = "tf32",
        grad_accum_steps: int = 1,
    ) -> None:
        if task_schedule not in ("sample", "sequential"):
            raise ValueError("task_schedule must be 'sample' or 'sequential'")
        if isinstance(grad_accum_steps, bool) or not isinstance(grad_accum_steps, int) or grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be a positive integer")
        if use_amp:
            # Legacy alias: --amp historically selected fp16 autocast.
            precision = "fp16"
        if precision not in ("tf32", "bf16", "fp16", "fp32"):
            raise ValueError(
                f"precision must be one of tf32/bf16/fp16/fp32, got {precision!r}"
            )
        self.model = model
        self.task_schedule = task_schedule
        self.ratios = dict(DEFAULT_RATIOS if ratios is None else ratios)
        self.grad_clip = grad_clip
        self.grad_accum_steps = grad_accum_steps
        self.optimizer_updates = 0
        self.checkpoint_extra: dict = {}
        self.scheduler_settings: dict | None = None
        self.precision = precision
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        # TF32 is the WiFo paper's training precision: fp32 with TF32 tensor
        # cores enabled. fp32 disables it; bf16/fp16 use autocast instead.
        if precision == "tf32":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        elif precision == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        # Only fp16 needs loss scaling; bf16 and tf32 have fp32-like range.
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.precision == "fp16") and self.device.type == "cuda",
        )
        self.optimizer = AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.base_lr = lr
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        self._eval_task_index = 0

    def available_tasks(self) -> list[str]:
        tasks = ["random", "temporal", "frequency"]
        if self.model.config.allow_spatial_mask:
            tasks.append("spatial")
        return tasks

    def _choose_task(self) -> str:
        return random.choice(self.available_tasks())

    def _sample_spatial_type(self, H: torch.Tensor) -> str:
        strategies = list(self.model.config.spatial_types)
        if H.shape[3] == 1 and "row" in strategies:
            strategies.remove("row")
        if H.shape[4] == 1 and "column" in strategies:
            strategies.remove("column")
        return random.choice(strategies)

    def _autocast_context(self):
        if self.precision == "fp16":
            if self.device.type == "cuda":
                return torch.autocast("cuda", dtype=torch.float16)
            return torch.autocast("cpu", dtype=torch.bfloat16)
        if self.precision == "bf16":
            if self.device.type == "cuda":
                return torch.autocast("cuda", dtype=torch.bfloat16)
            return torch.autocast("cpu", dtype=torch.bfloat16)
        # tf32 and fp32 run without autocast.
        return torch.autocast("cpu", enabled=False)

    def _next_eval_task(self) -> str:
        tasks = self.available_tasks()
        task = tasks[self._eval_task_index % len(tasks)]
        self._eval_task_index += 1
        return task

    def _estimate_output_flops(
        self,
        H: torch.Tensor,
        output: Dict[str, Any],
    ) -> int:
        B, T, K, Nh, Nv = H.shape
        visible_ratio = (
            output["num_visible_tokens"] / output["num_tokens"]
        )
        estimator = (
            estimate_baseline_flops
            if isinstance(self.model, WiFoLikeBaseline)
            else estimate_model_flops
        )
        return estimator(
            self.model.config,
            T,
            K,
            Nh,
            Nv,
            batch_size=B,
            visible_ratio=visible_ratio,
        )

    def _run_one(
        self,
        H: torch.Tensor,
        task: str,
        training: bool,
    ) -> Dict[str, Any]:
        ratio = self.ratios[task]
        spatial_type = self._sample_spatial_type(H)
        with torch.set_grad_enabled(training):
            with self._autocast_context():
                output = self.model(
                    H,
                    mask_type=task,
                    ratio=ratio,
                    spatial_type=spatial_type,
                )
        return output

    def train_epoch(
        self,
        loader: Iterable[torch.Tensor],
        epoch: int = 0,
    ) -> Dict[str, Any]:
        self.model.train()
        total_loss = 0.0
        total_flops = 0
        task_token_counts = {}
        batches = 0
        samples = 0
        optimizer_steps = 0
        skipped_steps = 0
        last_update_samples = 0
        start_time = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        iterator = iter(loader)
        while True:
            window = list(islice(iterator, self.grad_accum_steps))
            if not window:
                break
            tensors = [batch[0] if isinstance(batch, (tuple, list)) else batch for batch in window]
            for tensor in tensors:
                if not isinstance(tensor, torch.Tensor) or not torch.is_complex(tensor):
                    raise TypeError("CSI batches must be complex tensors")
                if tensor.ndim != 5 or tensor.shape[0] == 0:
                    raise ValueError("CSI batches must have nonempty shape [B,T,K,Nh,Nv]")
            window_samples = sum(tensor.shape[0] for tensor in tensors)
            self.optimizer.zero_grad(set_to_none=True)
            for tensor in tensors:
                channel = tensor.to(self.device)
                batch_samples = channel.shape[0]
                tasks = (
                    [self._choose_task()]
                    if self.task_schedule == "sample"
                    else self.available_tasks()
                )
                for task in tasks:
                    output = self._run_one(channel, task, True)
                    counts = task_token_counts.setdefault(
                        task,
                        {"num_tokens": 0, "num_visible_tokens": 0, "batches": 0},
                    )
                    counts["num_tokens"] += int(output["num_tokens"])
                    counts["num_visible_tokens"] += int(output["num_visible_tokens"])
                    counts["batches"] += 1
                    total_flops += self._estimate_output_flops(channel, output)
                    task_loss = float(output["loss"].detach().cpu())
                    if not math.isfinite(task_loss):
                        self.optimizer.zero_grad(set_to_none=True)
                        raise RuntimeError(f"non-finite loss at epoch {epoch + 1}: {task_loss}")
                    total_loss += task_loss * batch_samples / len(tasks)
                    loss = output["loss"] * (batch_samples / window_samples / len(tasks))
                    if self.scaler.is_enabled():
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    del output, loss
                batches += 1
                samples += batch_samples
                del channel

            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
            if self.grad_clip is not None:
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip,
                    error_if_nonfinite=not self.scaler.is_enabled(),
                )
            stepped = True
            if self.scaler.is_enabled():
                previous_scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                stepped = self.scaler.get_scale() >= previous_scale
            else:
                self.optimizer.step()
            if stepped:
                optimizer_steps += 1
                self.optimizer_updates += 1
                if self.scheduler is not None:
                    self.scheduler.step()
            else:
                skipped_steps += 1
            last_update_samples = window_samples

        if batches == 0:
            raise ValueError("training loader yielded no batches")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            "loss": total_loss / samples,
            "batches": float(batches),
            "samples": float(samples),
            "optimizer_steps": float(optimizer_steps),
            "skipped_optimizer_steps": float(skipped_steps),
            "last_update_samples": float(last_update_samples),
            "train_time_seconds": time.perf_counter() - start_time,
            "estimated_forward_flops": float(total_flops),
            "parameter_count": float(parameter_count(self.model)),
            "peak_memory_bytes": float(peak_memory_bytes(self.device)),
            "task_token_counts": task_token_counts,
        }

    @torch.no_grad()
    def evaluate(
        self,
        loader: Iterable[torch.Tensor],
    ) -> Dict[str, float]:
        self.model.eval()
        values = []
        full_values = []
        sample_counts = []
        total_flops = 0
        task_token_counts = {}
        start_time = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        for batch in loader:
            H = batch[0] if isinstance(batch, (tuple, list)) else batch
            H = H.to(self.device)
            sample_counts.append(H.shape[0])
            task = self._next_eval_task()
            output = self._run_one(H, task, False)
            counts = task_token_counts.setdefault(
                task,
                {"num_tokens": 0, "num_visible_tokens": 0, "batches": 0},
            )
            counts["num_tokens"] += int(output["num_tokens"])
            counts["num_visible_tokens"] += int(
                output["num_visible_tokens"]
            )
            counts["batches"] += 1
            if isinstance(self.model, WiFoLikeBaseline):
                values.append(
                    baseline_masked_nmse(
                        output["target"],
                        output["prediction"],
                        output["mask"],
                        self.model.config.pt,
                        self.model.config.pf,
                    )
                )
            else:
                values.append(
                    masked_nmse(
                        output["target"],
                        output["prediction"],
                        output["mask"],
                        self.model.config.pt,
                        self.model.config.pf,
                    )
                )
            full_values.append(
                nmse_full(output["target"], output["prediction"])
            )
            total_flops += self._estimate_output_flops(H, output)
        if not values:
            raise ValueError("evaluation loader yielded no batches")
        return {
            "nmse": sum(value * count for value, count in zip(values, sample_counts)) / sum(sample_counts),
            "nmse_full": sum(value * count for value, count in zip(full_values, sample_counts)) / sum(sample_counts),
            "samples": float(sum(sample_counts)),
            "batches": float(len(values)),
            "inference_time_seconds": time.perf_counter() - start_time,
            "estimated_forward_flops": float(total_flops),
            "parameter_count": float(parameter_count(self.model)),
            "peak_memory_bytes": float(peak_memory_bytes(self.device)),
            "task_token_counts": task_token_counts,
        }

    @torch.no_grad()
    def evaluate_task(
        self,
        loader: Iterable[torch.Tensor],
        task: str,
    ) -> Dict[str, float]:
        """Evaluate one reconstruction task over every batch in a loader."""
        if task not in self.available_tasks():
            raise ValueError(f"task {task!r} is not available for this model")
        self.model.eval()
        values = []
        full_values = []
        sample_counts = []
        total_flops = 0
        total_tokens = 0
        total_visible_tokens = 0
        start_time = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        for batch in loader:
            H = batch[0] if isinstance(batch, (tuple, list)) else batch
            if not isinstance(H, torch.Tensor) or not torch.is_complex(H):
                raise TypeError("CSI batches must be complex tensors")
            H = H.to(self.device)
            sample_counts.append(H.shape[0])
            output = self._run_one(H, task, False)
            total_tokens += int(output["num_tokens"])
            total_visible_tokens += int(output["num_visible_tokens"])
            if isinstance(self.model, WiFoLikeBaseline):
                values.append(
                    baseline_masked_nmse(
                        output["target"],
                        output["prediction"],
                        output["mask"],
                        self.model.config.pt,
                        self.model.config.pf,
                    )
                )
            else:
                values.append(
                    masked_nmse(
                        output["target"],
                        output["prediction"],
                        output["mask"],
                        self.model.config.pt,
                        self.model.config.pf,
                    )
                )
            full_values.append(nmse_full(output["target"], output["prediction"]))
            total_flops += self._estimate_output_flops(H, output)
        if not values:
            raise ValueError("evaluation loader yielded no batches")
        batches = len(values)
        return {
            "nmse": sum(value * count for value, count in zip(values, sample_counts)) / sum(sample_counts),
            "nmse_full": sum(value * count for value, count in zip(full_values, sample_counts)) / sum(sample_counts),
            "samples": float(sum(sample_counts)),
            "batches": float(batches),
            "inference_time_seconds": time.perf_counter() - start_time,
            "estimated_forward_flops": float(total_flops),
            "parameter_count": float(parameter_count(self.model)),
            "peak_memory_bytes": float(peak_memory_bytes(self.device)),
            "num_tokens": float(total_tokens / batches),
            "num_visible_tokens": float(total_visible_tokens / batches),
        }

    def make_scheduler(
        self,
        total_steps: int,
        warmup_steps: int = 0,
    ) -> torch.optim.lr_scheduler.LRScheduler:
        if total_steps <= 0 or warmup_steps < 0 or warmup_steps > total_steps:
            raise ValueError("invalid scheduler step counts")

        def schedule(step: int) -> float:
            if warmup_steps and step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(
                1, total_steps - warmup_steps
            )
            progress = min(1.0, max(0.0, progress))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, schedule
        )
        self.scheduler_settings = {"total_steps": total_steps, "warmup_steps": warmup_steps}
        return self.scheduler

    def save_checkpoint(
        self,
        path: str | Path,
        epoch: int,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        payload = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "epoch": epoch,
            "task_schedule": self.task_schedule,
            "ratios": self.ratios,
            "precision": self.precision,
            "noise_snr_db": self.model.config.noise_snr_db,
            "grad_accum_steps": self.grad_accum_steps,
            "grad_clip": self.grad_clip,
            "optimizer_updates": self.optimizer_updates,
            "scheduler_settings": self.scheduler_settings,
            "rng_state": capture_rng_state(),
            "scaler": self.scaler.state_dict(),
            "extra": dict(extra or {}),
        }
        with atomic_path(path) as temporary:
            torch.save(payload, temporary)

    def load_checkpoint(
        self, path: str | Path, expected_extra: Mapping[str, Any] | None = None,
        require_reproducible: bool = False,
    ) -> int:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        check_checkpoint_noise(self.model.config.noise_snr_db, payload)
        for name, expected in {
            "precision": self.precision,
            "task_schedule": self.task_schedule,
            "ratios": self.ratios,
            "grad_accum_steps": self.grad_accum_steps,
            "grad_clip": self.grad_clip,
            "scheduler_settings": self.scheduler_settings,
        }.items():
            if name in payload and payload[name] != expected:
                raise ValueError(f"checkpoint {name} mismatch: {payload[name]!r} != {expected!r}")
        for name, expected in (expected_extra or {}).items():
            if payload.get("extra", {}).get(name) != expected:
                raise ValueError(f"resume setting mismatch: {name}")
        has_restart_state = "rng_state" in payload and "scaler" in payload
        if not has_restart_state:
            if require_reproducible:
                raise ValueError("checkpoint lacks RNG/GradScaler restart state")
            warnings.warn("legacy checkpoint lacks RNG/GradScaler restart state", RuntimeWarning)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if payload.get("scheduler") is not None and self.scheduler is not None:
            self.scheduler.load_state_dict(payload["scheduler"])
        self.optimizer_updates = int(payload.get("optimizer_updates", 0))
        self.checkpoint_extra = payload.get("extra", {})
        if has_restart_state:
            self.scaler.load_state_dict(payload["scaler"])
            restore_rng_state(payload["rng_state"])
        return int(payload["epoch"])
