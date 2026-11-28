"""Frequency-only continuation training with optional HeterCSI output KD."""

from __future__ import annotations

from itertools import islice
import math
import time
from typing import Iterable

import torch
from torch import nn

from .evaluate import (
    estimate_model_flops, masked_nmse, nmse_full, parameter_count,
    peak_memory_bytes,
)
from .hetercsi_teacher import HeterCSIFrequencyTeacher
from .kd_loss import frequency_output_kd_loss
from .runtime import capture_rng_state, restore_rng_state
from .train import Trainer


def predict_frequency_with_isolated_rng(
    teacher: HeterCSIFrequencyTeacher,
    noisy_H: torch.Tensor,
    student_token_mask: torch.Tensor,
    pt: int = 4,
    pf: int = 4,
) -> torch.Tensor:
    """Prevent any teacher-side RNG consumption from changing B/C student streams."""
    state = capture_rng_state()
    try:
        return teacher.predict_frequency(noisy_H, student_token_mask, pt, pf)
    finally:
        restore_rng_state(state)


class FrequencyDistillationTrainer(Trainer):
    """Reuse the original optimizer/checkpoint stack for one frozen protocol."""

    def __init__(
        self,
        *args,
        teacher: HeterCSIFrequencyTeacher | None = None,
        lambda_kd: float = 0.0,
        kd_eps: float = 1e-12,
        **kwargs,
    ) -> None:
        kwargs["task_schedule"] = "sample"
        super().__init__(*args, **kwargs)
        if not math.isfinite(lambda_kd) or lambda_kd < 0:
            raise ValueError("lambda_kd must be finite and non-negative")
        if (lambda_kd > 0) != (teacher is not None):
            raise ValueError("a teacher is required exactly when lambda_kd > 0")
        self.teacher = teacher
        self.lambda_kd = float(lambda_kd)
        self.kd_eps = float(kd_eps)

    def forward_frequency(self, H: torch.Tensor) -> dict:
        """Share noisy inputs/masks while supervising against clean CSI."""
        with self._autocast_context():
            output = self.model(H, mask_type="frequency", ratio=0.5)
        teacher_prediction = None
        if self.teacher is not None:
            self.teacher.model.eval()
            teacher_prediction = predict_frequency_with_isolated_rng(
                self.teacher,
                output["target"], output["mask"],
                self.model.config.pt, self.model.config.pf,
            )
        losses = frequency_output_kd_loss(
            output["prediction"],
            teacher_prediction if teacher_prediction is not None else H.detach(),
            H, output["mask"], self.lambda_kd,
            self.model.config.pt, self.model.config.pf, self.kd_eps,
        )
        if self.teacher is None:
            losses["kd"] = losses["gt"].detach() * 0
        return {"losses": losses, "student": output, "teacher": teacher_prediction}

    @torch.no_grad()
    def evaluate_task(self, loader: Iterable[torch.Tensor], task: str) -> dict:
        """Evaluate the original tasks against clean, rather than noisy, CSI."""
        if task not in self.available_tasks():
            raise ValueError(f"task {task!r} is not available for this model")
        self.model.eval()
        values = []
        full_values = []
        sample_counts = []
        total_flops = 0
        total_tokens = 0
        total_visible_tokens = 0
        started = time.perf_counter()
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
            values.append(masked_nmse(
                H, output["prediction"], output["mask"],
                self.model.config.pt, self.model.config.pf,
            ))
            full_values.append(nmse_full(H, output["prediction"]))
            total_flops += self._estimate_output_flops(H, output)
        if not values:
            raise ValueError("evaluation loader yielded no batches")
        batches = len(values)
        samples = sum(sample_counts)
        return {
            "nmse": sum(value * count for value, count in zip(values, sample_counts)) / samples,
            "nmse_full": sum(
                value * count for value, count in zip(full_values, sample_counts)
            ) / samples,
            "samples": float(samples),
            "batches": float(batches),
            "inference_time_seconds": time.perf_counter() - started,
            "estimated_forward_flops": float(total_flops),
            "parameter_count": float(parameter_count(self.model)),
            "peak_memory_bytes": float(peak_memory_bytes(self.device)),
            "num_tokens": float(total_tokens / batches),
            "num_visible_tokens": float(total_visible_tokens / batches),
        }

    def train_epoch(self, loader: Iterable[torch.Tensor], epoch: int = 0) -> dict:
        self.model.train()
        if self.teacher is not None:
            self.teacher.model.eval()
        totals = {"total": 0.0, "gt": 0.0, "kd": 0.0}
        total_flops = 0
        batches = samples = optimizer_steps = skipped_steps = last_update_samples = 0
        started = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        iterator = iter(loader)
        while True:
            window = list(islice(iterator, self.grad_accum_steps))
            if not window:
                break
            tensors = [batch[0] if isinstance(batch, (tuple, list)) else batch for batch in window]
            window_samples = sum(tensor.shape[0] for tensor in tensors)
            self.optimizer.zero_grad(set_to_none=True)
            for tensor in tensors:
                if not isinstance(tensor, torch.Tensor) or not torch.is_complex(tensor) or tensor.ndim != 5:
                    raise TypeError("CSI batches must be complex [B,T,K,Nh,Nv]")
                H = tensor.to(self.device)
                B = H.shape[0]
                result = self.forward_frequency(H)
                losses = result["losses"]
                for name, value in losses.items():
                    scalar = float(value.detach().cpu())
                    if not math.isfinite(scalar):
                        raise RuntimeError(f"non-finite {name} loss at epoch {epoch + 1}")
                    totals[name] += scalar * B
                loss = losses["total"] * (B / window_samples)
                if self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                if self.teacher is not None:
                    self.teacher.assert_frozen()
                total_flops += estimate_model_flops(
                    self.model.config, *H.shape[1:], batch_size=B,
                    visible_ratio=result["student"]["num_visible_tokens"] / result["student"]["num_tokens"],
                )
                batches += 1
                samples += B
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
        if not batches:
            raise ValueError("training loader yielded no batches")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            "loss": totals["total"] / samples,
            "gt_loss": totals["gt"] / samples,
            "kd_loss": totals["kd"] / samples,
            "batches": float(batches), "samples": float(samples),
            "optimizer_steps": float(optimizer_steps),
            "skipped_optimizer_steps": float(skipped_steps),
            "last_update_samples": float(last_update_samples),
            "train_time_seconds": time.perf_counter() - started,
            "estimated_forward_flops": float(total_flops),
            "parameter_count": float(parameter_count(self.model)),
            "peak_memory_bytes": float(peak_memory_bytes(self.device)),
        }


def frequency_preflight(
    trainer: FrequencyDistillationTrainer,
    H: torch.Tensor,
) -> dict:
    """Check one real backward pass without changing weights or optimizer state."""
    trainer.model.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    result = trainer.forward_frequency(H.to(trainer.device))
    result["losses"]["total"].backward()
    student_gradients = [p.grad for p in trainer.model.parameters() if p.grad is not None]
    if not student_gradients or not all(torch.isfinite(g).all() for g in student_gradients):
        raise RuntimeError("student gradients are absent or non-finite")
    nonzero = any(torch.count_nonzero(g).item() > 0 for g in student_gradients)
    if not nonzero:
        raise RuntimeError("student gradients are all zero")
    report = {
        "single_batch_forward_backward": True,
        "student_gradients_finite_and_nonzero": True,
        "supervision_target": "clean_csi",
        "losses": {name: float(value.detach().cpu()) for name, value in result["losses"].items()},
        "same_noisy_input_and_token_mask": True,
        "output_shape": list(result["student"]["prediction"].shape),
    }
    if trainer.teacher is not None:
        trainer.teacher.assert_frozen()
        teacher = result["teacher"]
        if teacher is None or teacher.shape != result["student"]["prediction"].shape:
            raise RuntimeError("teacher/student output grids differ")
        noisy = result["student"]["target"]
        mask = result["student"]["mask"]
        changed = noisy.clone()
        physical = mask.reshape(
            noisy.shape[0], noisy.shape[1] // 4, noisy.shape[2] // 4,
            noisy.shape[3], noisy.shape[4],
        ).repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)
        changed = torch.where(physical, noisy * 0 + 100, noisy)
        alternative = predict_frequency_with_isolated_rng(
            trainer.teacher, changed, mask,
            trainer.model.config.pt, trainer.model.config.pf,
        )
        leak = float((alternative - teacher).abs().max().cpu())
        if leak != 0:
            raise RuntimeError(f"teacher hidden-input leakage: {leak}")
        report.update(
            teacher_gradients_empty=True,
            teacher_eval_and_frozen=True,
            hidden_target_perturbation_max_difference=leak,
        )
    trainer.optimizer.zero_grad(set_to_none=True)
    return report
