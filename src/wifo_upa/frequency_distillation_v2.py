"""V2 Frequency Output KD + CA-KS, with student-only deployment export."""

from __future__ import annotations

from itertools import islice
import math
from pathlib import Path
import time
from typing import Iterable, Mapping

import torch
from torch import nn

from .ca_ks import CAKSConfig, CrossAttentionKnowledgeSelection
from .config import ModelConfig
from .evaluate import estimate_model_flops, parameter_count, peak_memory_bytes
from .feature_distillation import (
    capture_layer_output,
    cosine_feature_distance,
    frequency_feature_masks,
)
from .frequency_distillation import FrequencyDistillationTrainer
from .hetercsi_feature_teacher import predict_frequency_with_decoder_features
from .kd_loss import frequency_output_kd_loss
from .runtime import atomic_path, capture_rng_state, restore_rng_state


STUDENT_CHECKPOINT_KIND = "full_upa_student_inference"
TRAINING_CHECKPOINT_KIND = "full_upa_ca_ks_training"
STUDENT_PARAMETERS = 21_326_720
STUDENT_CHECKPOINT_KEYS = {
    "checkpoint_kind", "model", "epoch", "noise_snr_db",
    "student_parameter_count", "extra",
}


def validate_student_checkpoint_payload(
    payload: Mapping[str, object],
) -> tuple[ModelConfig, CAKSConfig]:
    """Fail closed unless a payload is the student-only V2 deployment export."""
    if not isinstance(payload, dict) or set(payload) != STUDENT_CHECKPOINT_KEYS:
        raise ValueError("V2 evaluation requires the exact student-only best.pt contract")
    if payload.get("checkpoint_kind") != STUDENT_CHECKPOINT_KIND:
        raise ValueError("V2 evaluation rejects last.pt, V1, teacher and CA-KS training checkpoints")
    if not isinstance(payload.get("model"), dict):
        raise ValueError("student checkpoint model state must be a state dictionary")
    epoch = payload.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
        raise ValueError("student checkpoint epoch must be a positive integer")
    if payload.get("noise_snr_db") != 20.0:
        raise ValueError("the shared D4 evaluation requires a 20 dB checkpoint")
    if payload.get("student_parameter_count") != STUDENT_PARAMETERS:
        raise ValueError("student checkpoint must contain the unchanged Full UPA Base")
    extra = payload.get("extra")
    if not isinstance(extra, dict):
        raise ValueError("student checkpoint metadata must be an object")
    if extra.get("protocol") != "hetercsi-frequency-output-ca-ks-v2":
        raise ValueError("checkpoint is not a V2 Output KD + CA-KS student export")
    if extra.get("student_parameter_count") != STUDENT_PARAMETERS:
        raise ValueError("student metadata parameter count mismatch")
    config_values = extra.get("config")
    if not isinstance(config_values, dict):
        raise ValueError("student checkpoint model config must be an object")
    try:
        config = ModelConfig.from_dict(config_values)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid student checkpoint model config") from error
    if config.noise_snr_db != 20.0:
        raise ValueError("student training configuration must record 20 dB AWGN")
    ca_ks = CAKSConfig.from_dict(extra.get("ca_ks"))
    return config, ca_ks


def predict_features_with_isolated_rng(teacher, noisy_H, student_token_mask, pt=4, pf=4):
    """Keep all teacher-side RNG consumption out of the student random stream."""
    state = capture_rng_state()
    try:
        return predict_frequency_with_decoder_features(
            teacher, noisy_H, student_token_mask, pt, pf
        )
    finally:
        restore_rng_state(state)


class FrequencyCAKSDistillationTrainer(FrequencyDistillationTrainer):
    """V1 trainer extension; CA-KS is auxiliary and never part of ``model``."""

    def __init__(
        self,
        *args,
        teacher,
        ca_ks: CrossAttentionKnowledgeSelection,
        ca_ks_config: CAKSConfig,
        kd_eps: float = 1e-12,
        **kwargs,
    ) -> None:
        super().__init__(
            *args,
            teacher=teacher,
            lambda_kd=ca_ks_config.lambda_kd,
            kd_eps=kd_eps,
            **kwargs,
        )
        if teacher is None:
            raise ValueError("V2 requires the frozen HeterCSI teacher")
        if self.model.config.decoder_embed_dim != ca_ks_config.student_feature_dim:
            raise ValueError("student decoder width differs from the CA-KS config")
        teacher_width = int(teacher.model.decoder_norm.normalized_shape[0])
        if teacher_width != ca_ks_config.teacher_feature_dim:
            raise ValueError("teacher decoder width differs from the CA-KS config")
        self.ca_ks = ca_ks.to(self.device)
        self.ca_ks_config = ca_ks_config
        # A separate group leaves the original student group and its empty state
        # intact while applying the same AdamW and scheduler settings to CA-KS.
        self.optimizer.add_param_group({
            "params": list(self.ca_ks.parameters()),
            "lr": self.base_lr,
            "weight_decay": self.optimizer.param_groups[0]["weight_decay"],
        })

    @property
    def auxiliary_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.ca_ks.parameters())

    def forward_frequency(self, H: torch.Tensor) -> dict:
        """Run one shared-mask teacher/student forward and all three losses."""
        with capture_layer_output(self.model.decoder_norm) as captured:
            with self._autocast_context():
                output = self.model(H, mask_type="frequency", ratio=0.5)
        if "features" not in captured:
            raise RuntimeError("Full UPA decoder_norm did not produce features")
        student_features = captured["features"]
        B = H.shape[0]
        expected_tokens = math.prod(output["mask"].shape[1:])
        if tuple(student_features.shape[:2]) != (B, expected_tokens):
            raise ValueError("student Decoder features do not cover the full token grid")

        self.teacher.model.eval()
        teacher_result = predict_features_with_isolated_rng(
            self.teacher,
            output["target"],
            output["mask"],
            self.model.config.pt,
            self.model.config.pf,
        )
        output_losses = frequency_output_kd_loss(
            output["prediction"],
            teacher_result["prediction"],
            H,
            output["mask"],
            self.lambda_kd,
            self.model.config.pt,
            self.model.config.pf,
            self.kd_eps,
        )
        student_mask, teacher_mask = frequency_feature_masks(
            output["mask"], tuple(H.shape), self.model.config.pt, self.model.config.pf
        )
        if not torch.equal(teacher_mask, teacher_result["token_mask"]):
            raise ValueError("teacher prediction and CA-KS feature masks differ")
        with self._autocast_context():
            selected = self.ca_ks(
                student_features,
                teacher_result["decoder_features"],
                student_mask,
                teacher_mask,
            )
        caks = cosine_feature_distance(
            selected["student"], selected["selected_teacher"], self.ca_ks_config.eps
        )
        losses = {
            "total": output_losses["total"] + self.ca_ks_config.lambda_caks * caks,
            "gt": output_losses["gt"],
            "kd": output_losses["kd"],
            "caks": caks,
        }
        return {
            "losses": losses,
            "student": output,
            "teacher": teacher_result["prediction"],
            "student_features": student_features,
            "teacher_features": teacher_result["decoder_features"],
            "ca_ks": selected,
            "feature_masks": {"student": student_mask, "teacher": teacher_mask},
        }

    def train_epoch(self, loader: Iterable[torch.Tensor], epoch: int = 0) -> dict:
        """Train student + CA-KS only; validation/inference never invokes either teacher."""
        self.model.train()
        self.ca_ks.train()
        self.teacher.model.eval()
        totals = {"total": 0.0, "gt": 0.0, "kd": 0.0, "caks": 0.0}
        attention_totals = {"mean": 0.0, "std": 0.0, "max": 0.0, "entropy": 0.0}
        total_flops = 0.0
        batches = samples = optimizer_steps = skipped_steps = last_update_samples = 0
        query_tokens = key_value_tokens = 0.0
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
                for name in attention_totals:
                    scalar = float(result["ca_ks"]["attention_stats"][name].detach().cpu())
                    if not math.isfinite(scalar):
                        raise RuntimeError(f"non-finite CA-KS attention {name}")
                    attention_totals[name] += scalar * B
                query_tokens = float(result["ca_ks"]["attention_stats"]["query_tokens"].cpu())
                key_value_tokens = float(result["ca_ks"]["attention_stats"]["key_value_tokens"].cpu())
                loss = losses["total"] * (B / window_samples)
                if self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                self.teacher.assert_frozen()
                total_flops += estimate_model_flops(
                    self.model.config,
                    *H.shape[1:],
                    batch_size=B,
                    visible_ratio=(
                        result["student"]["num_visible_tokens"]
                        / result["student"]["num_tokens"]
                    ),
                )
                batches += 1
                samples += B
            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
            if self.grad_clip is not None:
                # Preserve V1's student clip contract and clip auxiliary params separately.
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip,
                    error_if_nonfinite=not self.scaler.is_enabled(),
                )
                nn.utils.clip_grad_norm_(
                    self.ca_ks.parameters(), self.grad_clip,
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
            "caks_loss": totals["caks"] / samples,
            "ca_ks_attention": {name: value / samples for name, value in attention_totals.items()},
            "ca_ks_query_tokens": query_tokens,
            "ca_ks_key_value_tokens": key_value_tokens,
            "batches": float(batches),
            "samples": float(samples),
            "optimizer_steps": float(optimizer_steps),
            "skipped_optimizer_steps": float(skipped_steps),
            "last_update_samples": float(last_update_samples),
            "train_time_seconds": time.perf_counter() - started,
            # This estimate intentionally remains the V1 student-only estimate.
            "estimated_forward_flops": float(total_flops),
            "parameter_count": float(parameter_count(self.model)),
            "auxiliary_parameter_count": float(self.auxiliary_parameter_count),
            "peak_memory_bytes": float(peak_memory_bytes(self.device)),
        }

    def save_training_checkpoint(
        self, path: str | Path, epoch: int, extra: Mapping[str, object]
    ) -> None:
        """Save resumable student + CA-KS state; this is not a deployment file."""
        payload = {
            "checkpoint_kind": TRAINING_CHECKPOINT_KIND,
            "model": self.model.state_dict(),
            "ca_ks": self.ca_ks.state_dict(),
            "ca_ks_config": self.ca_ks_config.to_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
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
            "extra": dict(extra),
        }
        with atomic_path(path) as temporary:
            torch.save(payload, temporary)

    def save_student_checkpoint(
        self, path: str | Path, epoch: int, extra: Mapping[str, object]
    ) -> None:
        """Export only the unchanged Full UPA student and inference metadata."""
        payload = {
            "checkpoint_kind": STUDENT_CHECKPOINT_KIND,
            "model": self.model.state_dict(),
            "epoch": epoch,
            "noise_snr_db": self.model.config.noise_snr_db,
            "student_parameter_count": parameter_count(self.model),
            "extra": dict(extra),
        }
        forbidden = {"ca_ks", "teacher", "optimizer"} & set(payload)
        if forbidden:
            raise RuntimeError(f"auxiliary state entered student checkpoint: {sorted(forbidden)}")
        with atomic_path(path) as temporary:
            torch.save(payload, temporary)

    def load_training_checkpoint(
        self,
        path: str | Path,
        expected_extra: Mapping[str, object] | None = None,
        require_reproducible: bool = True,
    ) -> int:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("checkpoint_kind") != TRAINING_CHECKPOINT_KIND or "ca_ks" not in payload:
            raise ValueError("resume requires a V2 auxiliary training checkpoint (last.pt)")
        if payload.get("ca_ks_config") != self.ca_ks_config.to_dict():
            raise ValueError("resume CA-KS config mismatch")
        epoch = super().load_checkpoint(path, expected_extra, require_reproducible)
        self.ca_ks.load_state_dict(payload["ca_ks"], strict=True)
        return epoch


def frequency_ca_ks_preflight(trainer: FrequencyCAKSDistillationTrainer, H: torch.Tensor) -> dict:
    """Rented-GPU-only real gradient/leak checks before the first Epoch."""
    trainer.model.train()
    trainer.ca_ks.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    result = trainer.forward_frequency(H.to(trainer.device))

    # Isolate CA-KS gradients to prove they reach the student Decoder itself,
    # rather than updating only the auxiliary projections.
    probes = (
        trainer.model.decoder[-1].mlp[0].weight,
        trainer.model.decoder_norm.weight,
        trainer.ca_ks.query.weight,
        trainer.ca_ks.output.weight,
    )
    probe_gradients = torch.autograd.grad(
        result["losses"]["caks"], probes, retain_graph=True, allow_unused=False
    )
    if not all(torch.isfinite(gradient).all() for gradient in probe_gradients):
        raise RuntimeError("non-finite isolated CA-KS gradients")
    if not all(torch.count_nonzero(gradient).item() > 0 for gradient in probe_gradients):
        raise RuntimeError("CA-KS does not produce nonzero student/selector gradients")

    result["losses"]["total"].backward()
    student_gradients = [p.grad for p in trainer.model.parameters() if p.grad is not None]
    auxiliary_gradients = [p.grad for p in trainer.ca_ks.parameters() if p.grad is not None]
    if not student_gradients or not auxiliary_gradients:
        raise RuntimeError("student or CA-KS gradients are absent")
    if not all(torch.isfinite(g).all() for g in student_gradients + auxiliary_gradients):
        raise RuntimeError("student or CA-KS gradients are non-finite")
    if not any(torch.count_nonzero(g).item() > 0 for g in student_gradients):
        raise RuntimeError("student gradients are all zero")
    trainer.teacher.assert_frozen()

    noisy = result["student"]["target"]
    mask = result["student"]["mask"]
    physical = mask.reshape(
        noisy.shape[0], noisy.shape[1] // 4, noisy.shape[2] // 4,
        noisy.shape[3], noisy.shape[4],
    ).repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)
    changed = torch.where(physical, noisy * 0 + 100, noisy)
    alternative = predict_features_with_isolated_rng(
        trainer.teacher, changed, mask, trainer.model.config.pt, trainer.model.config.pf
    )
    prediction_leak = float((alternative["prediction"] - result["teacher"]).abs().max().cpu())
    feature_leak = float(
        (alternative["decoder_features"] - result["teacher_features"]).abs().max().cpu()
    )
    if prediction_leak != 0 or feature_leak != 0:
        raise RuntimeError(
            f"teacher hidden-input leakage: prediction={prediction_leak}, features={feature_leak}"
        )
    report = {
        "single_batch_forward_backward": True,
        "student_gradients_finite_and_nonzero": True,
        "caks_student_decoder_gradients_finite_and_nonzero": True,
        "caks_auxiliary_gradients_finite_and_nonzero": True,
        "teacher_gradients_empty": True,
        "teacher_eval_and_frozen": True,
        "hidden_target_perturbation_prediction_max_difference": prediction_leak,
        "hidden_target_perturbation_feature_max_difference": feature_leak,
        "same_noisy_input_and_token_mask": True,
        "losses": {name: float(value.detach().cpu()) for name, value in result["losses"].items()},
        "attention": {
            name: float(value.detach().cpu())
            for name, value in result["ca_ks"]["attention_stats"].items()
        },
        "student_feature_shape": list(result["student_features"].shape),
        "teacher_feature_shape": list(result["teacher_features"].shape),
        "student_parameter_count": parameter_count(trainer.model),
        "auxiliary_parameter_count": trainer.auxiliary_parameter_count,
        "deployment_student_checkpoint_excludes_teacher_and_ca_ks": True,
    }
    trainer.optimizer.zero_grad(set_to_none=True)
    return report
