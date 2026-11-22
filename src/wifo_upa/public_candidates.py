"""Frozen public HeterCSI and Adaptive 3D-RoPE inference on physical D4 masks.

Load one candidate per process: upstream repositories both use models/ and util/.
Only input packing and mask selection are adapted; network definitions are intact.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import pdb
import sys
from unittest.mock import patch

import torch

from .official_comparison import (
    TASKS, file_sha256, forced_random_mask, pack_iq, unpack_iq, validate_iq,
)


def checked_file(path: Path, expected_sha256: str) -> None:
    if not path.is_file() or file_sha256(path) != expected_sha256:
        raise ValueError(f"Missing or mismatched pinned file: {path}")


def pack_candidate(iq: torch.Tensor) -> torch.Tensor:
    return pack_iq(iq.transpose(-1, -2).contiguous(), "channel_first")


def unpack_candidate(tokens: torch.Tensor, shape: tuple) -> torch.Tensor:
    changed = shape[:-2] + (shape[-1], shape[-2])
    return unpack_iq(tokens, changed, "channel_first").transpose(-1, -2).contiguous()


class CandidateAdapter:
    def __init__(self, name: str, assets: Path, specification: dict, device: torch.device):
        if name not in ("rope", "heter"):
            raise ValueError(f"Unknown candidate: {name}")
        if any(key in sys.modules for key in ("models", "util")):
            raise RuntimeError("Run each candidate in a separate fresh Python process")
        vendor = assets / "vendor" / specification["source_directory"]
        for filename, expected in specification["source_files"].items():
            checked_file(vendor / filename, expected)
        checkpoint_path = assets / "weights" / specification["weight_filename"]
        checked_file(checkpoint_path, specification["weight_sha256"])
        if checkpoint_path.stat().st_size != specification["weight_bytes"]:
            raise ValueError("Checkpoint byte count mismatch")
        receipt_path = checkpoint_path.with_suffix(".receipt.json")
        checked_file(receipt_path, specification["receipt_sha256"])
        receipt = json.loads(receipt_path.read_text())
        if (not receipt["model_members_crc_verified"] or
                receipt["output_sha256"] != specification["weight_sha256"] or
                receipt["model_keys"] != specification["model_keys"]):
            raise ValueError("Checkpoint extraction receipt does not match")
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu", mmap=True)
        sys.path.insert(0, str(vendor))
        if name == "heter":
            module = importlib.import_module("models.heter_csi")
            model = module.mae_vit_csi(cls_embed=False, device=str(device))
        else:
            from util.profiles import resolve_profile, validate_checkpoint_profile
            from util.cli import POSITIONAL_ENCODING_ALIASES
            from models import csi_mae
            validate_checkpoint_profile(checkpoint, "proposed_std_only")
            # Exact public constructor, without importing training-only runtime code.
            names = {"_build_model", "_parse_rope_theta", "_parse_positive_ints"}
            tree = ast.parse((vendor / "util/runtime.py").read_text())
            selected = ast.Module(body=[n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
            scope = {"csi_mae": csi_mae, "POSITIONAL_ENCODING_ALIASES": POSITIONAL_ENCODING_ALIASES}
            exec(compile(ast.fix_missing_locations(selected), "upstream_build_model", "exec"), scope)
            model = scope["_build_model"](
                argparse.Namespace(**resolve_profile("proposed_std_only")), str(device))
        model.load_state_dict(checkpoint["model"], strict=True)
        self.name, self.device = name, device
        self.model = model.to(device).eval().requires_grad_(False)
        self.assert_frozen()
        self.metadata = {
            "name": specification["name"], "source_commit": specification["source_commit"],
            "source_weight_url": specification["source_weight_url"],
            "inference_checkpoint_sha256": specification["weight_sha256"],
            "checkpoint_version": specification["checkpoint_version"],
            "checkpoint_epoch": checkpoint.get("epoch"), "strict_load": True,
            "original_model_tensor_records_verified": specification["model_keys"],
            "original_full_training_checkpoint_sha256_verified": False,
            "parameters": sum(p.numel() for p in model.parameters()),
            "no_training": True, "calibration_frozen": name == "rope",
            "unseen_D4_zero_shot_verified": False,
            "antenna_task": "additional common-mask evaluation; not a published native benchmark",
        }

    def assert_frozen(self) -> None:
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("Inference model must remain frozen")
        if self.name == "rope":
            from util.checkpoint import assert_controller_calibration_frozen
            assert_controller_calibration_frozen(self.model)

    @torch.inference_mode()
    def predict(self, iq: torch.Tensor, mask: torch.Tensor, task: str) -> torch.Tensor:
        validate_iq(iq)
        if tuple(iq.shape[1:]) != (2, 16, 32, 32) or task not in TASKS:
            raise ValueError("Expected D4 IQ input and a supported common task")
        tokens = pack_candidate(iq).to(self.device)
        if self.name == "rope":
            tokens = torch.complex(tokens[..., :64], tokens[..., 64:])
        token_mask = mask.permute(0, 2, 1).contiguous()
        batch = tokens.shape[0]
        lengths = torch.full((batch,), 256, dtype=torch.long, device=self.device)
        sizes = torch.tensor([16, 32, 32], device=self.device).unsqueeze(1).expand(3, batch)
        strategy = {"temporal": "temporal", "frequency": "freq"}.get(task, "random")
        context = (patch.object(self.model, "random_masking",
            lambda x, *a, **kw: forced_random_mask(x, token_mask))
            if strategy == "random" else nullcontext())
        with patch.object(pdb, "set_trace", lambda: None), context:
            _, prediction, returned = self.model(tokens, lengths, sizes,
                mask_ratio=float(mask.float().mean()), mask_strategy=strategy)
        if not torch.equal(returned.bool().cpu(), token_mask.flatten().expand(batch, -1)):
            raise ValueError("Vendor model used a different physical mask")
        result = unpack_candidate(prediction, tuple(iq.shape)).float().cpu()
        if not torch.isfinite(result).all():
            raise ValueError("Non-finite model prediction")
        return result
