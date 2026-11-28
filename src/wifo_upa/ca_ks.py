"""Cross-attention knowledge selection for Frequency-only feature distillation.

This is a HeterCSI/Full UPA structural adaptation, not a claim of line-by-line
Tiny-WiFo reproduction. Queries retain the student target-token order.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import yaml
import torch
from torch import nn


@dataclass(frozen=True)
class CAKSConfig:
    student_feature_dim: int
    teacher_feature_dim: int
    projection_dim: int
    num_heads: int
    lambda_kd: float
    lambda_caks: float
    eps: float

    def __post_init__(self) -> None:
        dimensions = (
            self.student_feature_dim,
            self.teacher_feature_dim,
            self.projection_dim,
            self.num_heads,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in dimensions):
            raise ValueError("CA-KS dimensions and heads must be positive integers")
        if self.projection_dim % self.num_heads:
            raise ValueError("projection_dim must be divisible by num_heads")
        if self.lambda_kd != 0.5 or self.lambda_caks != 0.1:
            raise ValueError("V2 fixes lambda_kd=0.5 and lambda_caks=0.1")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("CA-KS eps must be positive and finite")

    @classmethod
    def from_dict(cls, payload: dict) -> "CAKSConfig":
        if not isinstance(payload, dict):
            raise ValueError("CA-KS config must be a mapping")
        required = set(cls.__dataclass_fields__)
        missing = required - set(payload)
        unknown = set(payload) - required
        if missing or unknown:
            raise ValueError(f"CA-KS config fields mismatch; missing={sorted(missing)}, unknown={sorted(unknown)}")
        return cls(**payload)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CAKSConfig":
        with Path(path).open("r", encoding="utf-8") as stream:
            payload = yaml.safe_load(stream)
        if isinstance(payload, dict) and "ca_ks" in payload:
            payload = payload["ca_ks"]
        return cls.from_dict(payload)

    def to_dict(self) -> dict:
        return asdict(self)


def select_masked_features(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Select target tokens without detaching or changing their feature width."""
    if features.ndim != 3:
        raise ValueError("features must be [B,L,D]")
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("feature mask must be boolean [B,L]")
    if tuple(mask.shape) != tuple(features.shape[:2]):
        raise ValueError("feature mask and token grid differ")
    mask = mask.to(features.device)
    counts = mask.sum(dim=1)
    if (counts == 0).any() or not (counts == counts[0]).all():
        raise ValueError("each sample must have the same nonzero target-token count")
    selected = features[mask]
    return selected.reshape(features.shape[0], int(counts[0]), features.shape[-1])


class CrossAttentionKnowledgeSelection(nn.Module):
    """Select teacher values with student queries, then align to student width."""

    def __init__(self, config: CAKSConfig) -> None:
        super().__init__()
        self.config = config
        width = config.projection_dim
        self.query = nn.Linear(config.student_feature_dim, width)
        self.key = nn.Linear(config.teacher_feature_dim, width)
        self.value = nn.Linear(config.teacher_feature_dim, width)
        self.output = nn.Linear(width, config.student_feature_dim)
        self.num_heads = config.num_heads
        self.head_dim = width // config.num_heads

    def _project(
        self,
        projection: nn.Linear,
        features: torch.Tensor,
        expected_dim: int,
        name: str,
    ) -> torch.Tensor:
        if features.shape[-1] != expected_dim:
            raise ValueError(
                f"{name} width {features.shape[-1]} != configured {expected_dim}; "
                "use a learned projection, never truncation or repetition"
            )
        B, L, _ = features.shape
        projected = projection(features)
        return projected.reshape(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        student_features: torch.Tensor,
        teacher_features: torch.Tensor,
        student_target_mask: torch.Tensor,
        teacher_target_mask: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Compute CA-KS only at the supplied Frequency target positions.

        Student queries stay in student physical-token order. Teacher keys and
        values are the corresponding coarse target-patch population. The output
        is read at each query position, so no feature-width or token repetition
        is used to align the two architectures.
        """
        if teacher_features.requires_grad:
            raise ValueError("raw teacher features must be detached")
        student = select_masked_features(student_features, student_target_mask)
        teacher = select_masked_features(teacher_features, teacher_target_mask)
        if student.shape[0] != teacher.shape[0]:
            raise ValueError("student and teacher feature batches differ")

        Q = self._project(self.query, student, self.config.student_feature_dim, "student")
        K = self._project(self.key, teacher, self.config.teacher_feature_dim, "teacher")
        V = self._project(self.value, teacher, self.config.teacher_feature_dim, "teacher")
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Float32 softmax avoids fp16/bf16 attention normalization instability.
        attention = torch.softmax(scores.float(), dim=-1).to(V.dtype)
        selected = torch.matmul(attention, V)
        B, _, queries, _ = selected.shape
        selected = selected.transpose(1, 2).reshape(B, queries, self.config.projection_dim)
        selected = self.output(selected)
        if selected.shape != student.shape:
            raise RuntimeError("CA-KS output does not align with student target features")

        detached = attention.detach().float()
        entropy = -(detached * detached.clamp_min(self.config.eps).log()).sum(dim=-1).mean()
        stats = {
            "mean": detached.mean(),
            "std": detached.std(unbiased=False),
            "max": detached.max(),
            "entropy": entropy,
            "query_tokens": torch.tensor(float(queries), device=features_device(student)),
            "key_value_tokens": torch.tensor(float(teacher.shape[1]), device=features_device(student)),
        }
        result: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "student": student,
            "selected_teacher": selected,
            "attention_stats": stats,
        }
        if return_attention:
            result["attention"] = attention
        return result


def features_device(features: torch.Tensor) -> torch.device:
    """Small helper kept separate to make stats device placement explicit."""
    return features.device
