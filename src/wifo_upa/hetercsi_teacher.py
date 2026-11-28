"""Frozen HeterCSI frequency teacher with an explicit Full UPA mask bridge."""

from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
import pdb
import sys
from unittest.mock import patch

import torch
from torch import nn

from .official_comparison import file_sha256, validate_iq
from .public_candidates import checked_file, pack_candidate, unpack_candidate


def student_mask_to_hetercsi(
    token_mask: torch.Tensor,
    shape: tuple[int, int, int, int, int],
    pt: int = 4,
    pf: int = 4,
) -> torch.Tensor:
    """Map ``[T,K,Nh,Nv]`` student tokens to HeterCSI ``[T,K,A]`` tokens."""
    B, T, K, Nh, Nv = shape
    if (T, K, Nh, Nv) != (16, 32, 4, 8) or (pt, pf) != (4, 4):
        raise ValueError("the pinned HeterCSI teacher requires D4 [16,32,4,8] and 4x4 TF patches")
    Tp, Kp, Ap = T // pt, K // pf, Nh * Nv // 4
    expected = (B, Tp, Kp, Nh, Nv)
    if token_mask.ndim == 2:
        token_mask = token_mask.reshape(expected)
    if tuple(token_mask.shape) != expected or token_mask.dtype != torch.bool:
        raise ValueError(f"expected boolean student token mask {expected}")
    # Four adjacent flattened antennas form one official HeterCSI antenna patch.
    grouped = token_mask.reshape(B, Tp, Kp, Ap, 4)
    if not torch.equal(grouped.all(dim=-1), grouped.any(dim=-1)):
        raise ValueError("student mask is not constant inside a HeterCSI antenna patch")
    teacher_mask = grouped.all(dim=-1)
    expected_frequency = (
        torch.arange(Kp, device=token_mask.device) >= Kp // 2
    ).reshape(1, 1, Kp, 1).expand(B, Tp, Kp, Ap)
    if not torch.equal(teacher_mask, expected_frequency):
        raise ValueError("teacher bridge only accepts the unchanged last-half frequency mask")
    return teacher_mask


def complex_to_hetercsi_iq(H: torch.Tensor) -> torch.Tensor:
    if H.ndim != 5 or not torch.is_complex(H):
        raise ValueError("H must be complex [B,T,K,Nh,Nv]")
    B, T, K, Nh, Nv = H.shape
    iq = torch.stack((H.real, H.imag), dim=1).float()
    return iq.reshape(B, 2, T, K, Nh * Nv).permute(0, 1, 2, 4, 3).contiguous()


def hetercsi_iq_to_complex(iq: torch.Tensor, shape: tuple[int, int, int, int, int]) -> torch.Tensor:
    B, T, K, Nh, Nv = shape
    if tuple(iq.shape) != (B, 2, T, Nh * Nv, K):
        raise ValueError("HeterCSI output does not match the original D4 grid")
    values = torch.complex(iq[:, 0], iq[:, 1]).permute(0, 1, 3, 2).contiguous()
    return values.reshape(B, T, K, Nh, Nv)


class HeterCSIFrequencyTeacher(nn.Module):
    """Load the pinned official checkpoint and predict without gradients."""

    def __init__(
        self,
        assets_dir: str | Path,
        specification: dict,
        device: torch.device | str,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        if any(key in sys.modules for key in ("models", "util")):
            raise RuntimeError("load HeterCSI in a fresh process before other official models")
        assets_dir = Path(assets_dir)
        vendor = assets_dir / "vendor" / specification["source_directory"]
        for filename, expected in specification["source_files"].items():
            checked_file(vendor / filename, expected)
        checkpoint = Path(checkpoint_path) if checkpoint_path else (
            assets_dir / "weights" / specification["weight_filename"]
        )
        checked_file(checkpoint, specification["weight_sha256"])
        if checkpoint.stat().st_size != specification["weight_bytes"]:
            raise ValueError("HeterCSI checkpoint byte count mismatch")
        receipt_path = assets_dir / "weights" / specification["weight_filename"]
        receipt_path = receipt_path.with_suffix(".receipt.json")
        checked_file(receipt_path, specification["receipt_sha256"])
        receipt = json.loads(receipt_path.read_text())
        if (not receipt["model_members_crc_verified"]
                or receipt["output_sha256"] != specification["weight_sha256"]
                or receipt["model_keys"] != specification["model_keys"]):
            raise ValueError("HeterCSI extraction receipt does not match")
        with torch.serialization.safe_globals([argparse.Namespace]):
            payload = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
        sys.path.insert(0, str(vendor))
        module = importlib.import_module("models.heter_csi")
        model = module.mae_vit_csi(cls_embed=False, device=str(device))
        model.load_state_dict(payload["model"], strict=True)
        self.model = model.to(device).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint.resolve()
        self.checkpoint_sha256 = file_sha256(checkpoint)
        self.metadata = {
            "name": "HeterCSI",
            "source_commit": specification["source_commit"],
            "checkpoint_epoch": payload.get("epoch"),
            "checkpoint_sha256": self.checkpoint_sha256,
            "strict_load": True,
            "parameters": sum(p.numel() for p in model.parameters()),
            "normalization": "none; original physical CSI",
            "iq_packing": "channel_first after T/K/A permutation",
        }
        self.assert_frozen()

    def forward(self, *args, **kwargs):
        raise RuntimeError("use predict_frequency so the physical mask bridge cannot be bypassed")

    def assert_frozen(self) -> None:
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("HeterCSI teacher must remain frozen in eval mode")
        if any(p.grad is not None for p in self.model.parameters()):
            raise RuntimeError("HeterCSI teacher received a gradient")

    @torch.no_grad()
    def predict_frequency(
        self,
        noisy_H: torch.Tensor,
        student_token_mask: torch.Tensor,
        pt: int = 4,
        pf: int = 4,
    ) -> torch.Tensor:
        self.model.eval()
        self.assert_frozen()
        teacher_mask = student_mask_to_hetercsi(student_token_mask, tuple(noisy_H.shape), pt, pf)
        iq = complex_to_hetercsi_iq(noisy_H)
        validate_iq(iq)
        tokens = pack_candidate(iq).to(self.device)
        token_mask = teacher_mask.to(self.device)
        B = tokens.shape[0]
        lengths = torch.full((B,), 256, dtype=torch.long, device=self.device)
        sizes = torch.tensor([16, 32, 32], device=self.device).unsqueeze(1).expand(3, B)
        with patch.object(pdb, "set_trace", lambda: None):
            # The pinned official freq_masking branch is deterministic: with D4's
            # eight frequency patches and ratio 0.5 it keeps k_idx < 4 and masks
            # k_idx >= 4 using arange/sort/gather only. tokens are packed in
            # [T,K,A] patch order, exactly matching token_mask.flatten(1).
            # Eval mode disables dropout; random_masking is not on this branch.
            _, prediction, returned = self.model(
                tokens, lengths, sizes, mask_ratio=0.5, mask_strategy="freq"
            )
        # This is an independent alignment assertion, not a mask repair step.
        if not torch.equal(returned.bool(), token_mask.flatten(1)):
            raise ValueError("HeterCSI used a different physical frequency mask")
        output_iq = unpack_candidate(prediction, tuple(iq.shape)).float()
        output = hetercsi_iq_to_complex(output_iq, tuple(noisy_H.shape))
        if output.shape != noisy_H.shape or not torch.isfinite(output).all():
            raise ValueError("non-finite or misaligned HeterCSI prediction")
        return output.detach()
