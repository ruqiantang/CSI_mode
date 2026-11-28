"""Normalized feature loss and physical Frequency feature-grid contracts."""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch
from torch.nn import functional as F

from .hetercsi_teacher import student_mask_to_hetercsi


def frequency_feature_masks(
    student_token_mask: torch.Tensor,
    shape: tuple[int, int, int, int, int],
    pt: int = 4,
    pf: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return full-grid student/teacher masks in their native token orders."""
    B = shape[0]
    teacher_mask = student_mask_to_hetercsi(student_token_mask, shape, pt, pf)
    student_mask = student_token_mask.reshape(B, -1).to(dtype=torch.bool)
    return student_mask, teacher_mask.flatten(1).to(dtype=torch.bool)


def student_to_teacher_patch_indices(
    shape: tuple[int, int, int, int, int],
    pt: int = 4,
    pf: int = 4,
) -> torch.Tensor:
    """Map each student antenna token to its four-antenna HeterCSI Patch.

    The returned indices describe position ownership only; CA-KS does not repeat
    teacher features or use these indices as a hard attention assignment.
    """
    B, T, K, Nh, Nv = shape
    if B <= 0 or (T, K, Nh, Nv) != (16, 32, 4, 8) or (pt, pf) != (4, 4):
        raise ValueError("the V2 feature bridge requires D4 and 4x4 TF patches")
    Tp, Kp, antennas = T // pt, K // pf, Nh * Nv
    if antennas % 4:
        raise ValueError("HeterCSI antenna patches require groups of four")
    teacher = torch.arange(Tp * Kp * (antennas // 4), dtype=torch.long)
    teacher = teacher.reshape(Tp, Kp, antennas // 4)
    return teacher.repeat_interleave(4, dim=2).flatten()


def cosine_feature_distance(
    student_target: torch.Tensor,
    selected_teacher: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean cosine distance over already-masked, query-aligned features."""
    if student_target.ndim != 3 or student_target.shape != selected_teacher.shape:
        raise ValueError("student and selected teacher target features must be [B,L,D] with equal shapes")
    if student_target.shape[1] == 0:
        raise ValueError("feature distillation requires at least one target token")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("feature-loss eps must be positive and finite")
    # Similarity is scale invariant and accumulated in float32. Gradients still
    # flow through the cast into both the student backbone and CA-KS projections.
    student = F.normalize(student_target.float(), dim=-1, eps=eps)
    teacher = F.normalize(selected_teacher.float(), dim=-1, eps=eps)
    similarity = (student * teacher).sum(dim=-1).clamp(-1.0, 1.0)
    loss = (1.0 - similarity).mean()
    if not torch.isfinite(loss):
        raise ValueError("non-finite CA-KS feature loss")
    return loss


@contextmanager
def capture_layer_output(module: torch.nn.Module):
    """Capture a layer's exact output without detach, clone, or model changes."""
    captured: dict[str, torch.Tensor] = {}

    def capture(_module, _inputs, output) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError("the selected feature layer must return one tensor")
        if "features" in captured:
            raise RuntimeError("the selected feature layer was executed more than once")
        captured["features"] = output

    handle = module.register_forward_hook(capture)
    try:
        yield captured
    finally:
        handle.remove()
