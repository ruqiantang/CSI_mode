"""Differentiable output-level losses for masked frequency distillation."""

from __future__ import annotations

import math

import torch

from .geometry import flatten_token_patches, patchify_tf


def _masked_values(
    values: torch.Tensor,
    mask: torch.Tensor,
    pt: int,
    pf: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if values.ndim != 5 or not torch.is_complex(values):
        raise ValueError("CSI values must be complex [B,T,K,Nh,Nv]")
    tokens = flatten_token_patches(
        patchify_tf(torch.stack((values.real, values.imag), dim=1), pt, pf)
    )
    expected = (values.shape[0], tokens.shape[1])
    if tuple(mask.shape) == (values.shape[0], *values.shape[1:]):
        raise ValueError("use the student token mask, not a physical CSI mask")
    if tuple(mask.shape) != expected:
        raise ValueError(f"mask shape {tuple(mask.shape)} != {expected}")
    selected = mask.to(device=values.device, dtype=torch.bool)
    if not selected.any(dim=1).all():
        raise ValueError("every sample needs at least one masked token")
    return tokens, selected


def masked_complex_nmse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    token_mask: torch.Tensor,
    pt: int = 4,
    pf: int = 4,
    eps: float = 1e-12,
    denominator_target: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean per-sample complex power ratio over masked tokens only.

    Unlike :func:`wifo_upa.evaluate.masked_nmse`, this function is deliberately
    differentiable. Both arguments must already use the same physical CSI
    normalization and real/imaginary convention.
    """
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical CSI shapes")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    if denominator_target is not None and denominator_target.shape != target.shape:
        raise ValueError("denominator target must have the same CSI shape")
    pred, selected = _masked_values(prediction, token_mask, pt, pf)
    truth, truth_selected = _masked_values(target, token_mask, pt, pf)
    denominator, denominator_selected = _masked_values(
        denominator_target if denominator_target is not None else target,
        token_mask, pt, pf,
    )
    if not torch.equal(selected, truth_selected) or not torch.equal(selected, denominator_selected):
        raise ValueError("prediction and target masks differ")
    error = (pred - truth).square().sum(dim=-1)
    power = denominator.square().sum(dim=-1)
    error = error.masked_fill(~selected, 0).sum(dim=1)
    power = power.masked_fill(~selected, 0).sum(dim=1)
    if (power.detach() <= 0).any():
        raise ValueError("masked ground truth must have nonzero power")
    result = (error / (power + eps)).mean()
    if not torch.isfinite(result):
        raise ValueError("non-finite masked complex NMSE")
    return result


def frequency_output_kd_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    ground_truth: torch.Tensor,
    token_mask: torch.Tensor,
    lambda_kd: float,
    pt: int = 4,
    pf: int = 4,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Return ``L_GT + lambda_kd * L_KD`` and its two components."""
    if not math.isfinite(lambda_kd) or lambda_kd < 0:
        raise ValueError("lambda_kd must be finite and non-negative")
    if student.shape != teacher.shape or student.shape != ground_truth.shape:
        raise ValueError("student, teacher and ground truth CSI shapes must match")
    if teacher.requires_grad:
        raise ValueError("teacher prediction must be detached")
    gt = masked_complex_nmse(student, ground_truth, token_mask, pt, pf, eps)
    kd = masked_complex_nmse(
        student, teacher, token_mask, pt, pf, eps, denominator_target=ground_truth
    )
    total = gt + lambda_kd * kd
    if not torch.isfinite(total):
        raise ValueError("non-finite distillation loss")
    return {"total": total, "gt": gt, "kd": kd}
