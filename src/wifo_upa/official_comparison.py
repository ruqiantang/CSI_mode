"""Fixed-input inference adapters for the released WiFo and WiFo-2 weights."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .config import ModelConfig
from . import model as upa_module
from .model import UPAMAE


TASKS = ("temporal", "frequency", "random_block", "spatial_group")
PATCH_SIZE = 4


def file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_upa_checkpoint(checkpoint_path: Path) -> dict:
    completion_path = checkpoint_path.parent / "completion.json"
    if not completion_path.is_file():
        raise ValueError("UPA checkpoint requires the original completion receipt")
    completion = json.loads(completion_path.read_text())
    if completion.get("status") != "complete" or completion.get("epoch") != 200:
        raise ValueError("UPA comparison requires the completed 200-epoch D4 run")
    checkpoint_hash = file_sha256(checkpoint_path)
    original_hash = completion["best_checkpoint_sha256"]
    metadata = {
        "original_best_checkpoint_sha256": original_hash,
        "checkpoint_sha256": checkpoint_hash,
        "completion_receipt_sha256": file_sha256(completion_path),
        "training_completed_epochs": completion["epoch"],
        "checkpoint_epoch": completion["best_epoch"],
        "inference_only_backup": False,
    }
    if checkpoint_hash == original_hash:
        return metadata
    receipt_path = checkpoint_path.parent / "inference-backup.json"
    if not receipt_path.is_file():
        raise ValueError("UPA checkpoint differs from the completed training artifact")
    receipt = json.loads(receipt_path.read_text())
    expected = {
        "source_best_sha256": original_hash,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "epoch": completion["best_epoch"],
        "model_parameters_preserved": True,
        "omitted_keys": ["optimizer"],
        "can_resume_training": False,
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("UPA inference backup is incomplete or its provenance does not match")
    return {**metadata, "inference_only_backup": True, "backup_receipt_sha256": file_sha256(receipt_path)}


def validate_iq(signal: torch.Tensor) -> None:
    if signal.ndim != 5 or signal.shape[1] != 2:
        raise ValueError("expected real I/Q [batch,2,time,antenna,frequency]")
    if not signal.is_floating_point() or not torch.isfinite(signal).all():
        raise ValueError("I/Q samples must be finite real floating-point values")
    if any(length <= 0 or length % PATCH_SIZE for length in signal.shape[2:]):
        raise ValueError("all channel axes must be positive multiples of four")


def make_common_mask(shape: tuple[int, ...], task: str, seed: int) -> torch.Tensor:
    if len(shape) != 5 or shape[1] != 2:
        raise ValueError("mask shape must describe batched real I/Q")
    if any(length <= 0 or length % PATCH_SIZE for length in shape[2:]):
        raise ValueError("mask dimensions must be positive multiples of four")
    time_patches, antenna_patches, frequency_patches = (
        length // PATCH_SIZE for length in shape[2:]
    )
    mask = torch.zeros(time_patches, antenna_patches, frequency_patches, dtype=torch.bool)
    generator = torch.Generator().manual_seed(seed)
    if task == "temporal":
        mask[time_patches - round(time_patches * 0.5):] = True
    elif task == "frequency":
        mask[:, :, frequency_patches - round(frequency_patches * 0.5):] = True
    elif task == "random_block":
        visible_count = int(mask.numel() * (1 - 0.85))
        masked_ids = torch.randperm(mask.numel(), generator=generator)[visible_count:]
        mask.flatten()[masked_ids] = True
    elif task == "spatial_group":
        hidden_groups = round(antenna_patches * 0.25)
        hidden_ids = torch.randperm(antenna_patches, generator=generator)[:hidden_groups]
        mask[:, hidden_ids, :] = True
    else:
        raise ValueError(f"unknown comparison task: {task}")
    if not mask.any() or mask.all():
        raise ValueError("comparison needs both visible and hidden patches")
    return mask


def physical_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim != 3 or mask.dtype != torch.bool:
        raise ValueError("expected a boolean [time,antenna,frequency] patch mask")
    for dimension in range(3):
        mask = mask.repeat_interleave(PATCH_SIZE, dim=dimension)
    return mask


def upa_token_mask(mask: torch.Tensor, batch_size: int) -> torch.Tensor:
    expanded = mask.repeat_interleave(PATCH_SIZE, dim=1).permute(0, 2, 1)
    return expanded.reshape(1, -1).expand(batch_size, -1).clone()


def add_fixed_awgn(signal: torch.Tensor, seed: int, snr_db: float = 20.0) -> torch.Tensor:
    if signal.device.type != "cpu":
        raise ValueError("generate the shared noise fixture on CPU")
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(signal.shape, generator=generator, dtype=signal.dtype)
    power = signal.square().mean() * 10 ** (-snr_db / 10)
    return signal + noise * power.sqrt()


def pack_iq(signal: torch.Tensor, packing: str) -> torch.Tensor:
    validate_iq(signal)
    batch_size, _, time_steps, antennas, frequencies = signal.shape
    time_patches, antenna_patches, frequency_patches = (
        length // PATCH_SIZE for length in signal.shape[2:]
    )
    patches = signal.reshape(
        batch_size, 2, time_patches, PATCH_SIZE, antenna_patches,
        PATCH_SIZE, frequency_patches, PATCH_SIZE,
    )
    if packing == "interleaved":
        patches = patches.permute(0, 2, 4, 6, 3, 5, 7, 1)
    elif packing == "channel_first":
        patches = patches.permute(0, 2, 4, 6, 1, 3, 5, 7)
    else:
        raise ValueError(f"unknown I/Q packing: {packing}")
    return patches.reshape(batch_size, -1, 2 * PATCH_SIZE ** 3)


def unpack_iq(prediction: torch.Tensor, shape: tuple[int, ...], packing: str) -> torch.Tensor:
    batch_size, channels, time_steps, antennas, frequencies = shape
    time_patches, antenna_patches, frequency_patches = (
        length // PATCH_SIZE for length in shape[2:]
    )
    expected = (batch_size, time_patches * antenna_patches * frequency_patches, 128)
    if channels != 2 or tuple(prediction.shape) != expected:
        raise ValueError(f"prediction shape {tuple(prediction.shape)} != {expected}")
    if packing == "interleaved":
        values = prediction.reshape(
            batch_size, time_patches, antenna_patches, frequency_patches,
            PATCH_SIZE, PATCH_SIZE, PATCH_SIZE, 2,
        ).permute(0, 7, 1, 4, 2, 5, 3, 6)
    elif packing == "channel_first":
        values = prediction.reshape(
            batch_size, time_patches, antenna_patches, frequency_patches,
            2, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE,
        ).permute(0, 4, 1, 5, 2, 6, 3, 7)
    else:
        raise ValueError(f"unknown I/Q packing: {packing}")
    return values.reshape(batch_size, 2, time_steps, antennas, frequencies)


def sample_nmse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if prediction.shape != target.shape or tuple(mask.shape) != tuple(target.shape[2:]):
        raise ValueError("prediction, target and physical mask shapes differ")
    if not mask.any() or not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("non-finite prediction/target or empty physical mask")
    selected = mask.to(target.device)[None, None]
    numerator = ((prediction - target).square() * selected).flatten(1).sum(1)
    denominator = (target.square() * selected).flatten(1).sum(1)
    if (denominator <= 0).any():
        raise ValueError("cannot evaluate a zero-power masked target")
    return numerator / denominator


def forced_random_mask(tokens: torch.Tensor, mask: torch.Tensor):
    batch_size, token_count, width = tokens.shape
    flat_mask = mask.flatten().to(tokens.device)
    if flat_mask.numel() != token_count:
        raise ValueError("official embedding and shared mask token counts differ")
    visible_ids = (~flat_mask).nonzero(as_tuple=True)[0]
    hidden_ids = flat_mask.nonzero(as_tuple=True)[0]
    shuffled_ids = torch.cat((visible_ids, hidden_ids))
    restored_ids = torch.argsort(shuffled_ids).expand(batch_size, -1)
    kept_ids = visible_ids.expand(batch_size, -1)
    return (
        tokens[:, visible_ids],
        flat_mask.to(tokens.dtype).expand(batch_size, -1),
        restored_ids,
        kept_ids,
    )


def import_vendor(source_dir: Path, model_name: str):
    module_dir = source_dir / "src" if model_name == "wifo" else source_dir
    module_name = f"_official_comparison_{model_name}"
    previous_modules = {name: sys.modules.pop(name, None) for name in ("Embed", "mask_strategy")}
    sys.path.insert(0, str(module_dir))
    try:
        specification = importlib.util.spec_from_file_location(module_name, module_dir / "model.py")
        module = importlib.util.module_from_spec(specification)
        sys.modules[module_name] = module
        specification.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)
        for name, previous in previous_modules.items():
            sys.modules.pop(name, None)
            if previous is not None:
                sys.modules[name] = previous


def extract_state_dict(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a tensor state dictionary")
    for key in ("state_dict", "model"):
        if key in payload and isinstance(payload[key], dict):
            payload = payload[key]
            break
    if not payload or not all(isinstance(value, torch.Tensor) for value in payload.values()):
        raise ValueError("checkpoint is not a plain tensor state dictionary")
    if all(name.startswith("module.") for name in payload):
        return {name.removeprefix("module."): value for name, value in payload.items()}
    return payload


def load_official_state_dict(model: torch.nn.Module, state: dict, model_name: str) -> dict:
    unexpected_keys = set(state) - set(model.state_dict())
    unused_wifo_shapes = {
        "decoder_pred_dual.0.weight": (128, 512),
        "decoder_pred_dual.0.bias": (128,),
        "decoder_pred_dual.2.weight": (128, 128),
        "decoder_pred_dual.2.bias": (128,),
    }
    ignored = {}
    if unexpected_keys:
        if model_name != "wifo" or unexpected_keys != set(unused_wifo_shapes):
            raise ValueError("unexpected checkpoint tensors outside the audited WiFo auxiliary head")
        for name, shape in unused_wifo_shapes.items():
            if tuple(state[name].shape) != shape:
                raise ValueError(f"unexpected shape for unused WiFo checkpoint tensor: {name}")
            ignored[name] = list(shape)
    active_state = {name: tensor for name, tensor in state.items() if name not in ignored}
    model.load_state_dict(active_state, strict=True)
    return {
        "ignored_unused_checkpoint_tensors": ignored,
        "ignored_unused_checkpoint_elements": sum(state[name].numel() for name in ignored),
        "checkpoint_tensor_elements": sum(tensor.numel() for tensor in state.values()),
        "strict_load_scope": "every tensor required by the published model; unused release-only head explicitly audited",
    }


@dataclass
class InferenceAdapter:
    name: str
    model: torch.nn.Module
    metadata: dict
    vendor_module: object = None

    def official_strategy(self, task: str) -> str:
        return {"temporal": "temporal", "frequency": "fre"}.get(task, "random")

    def masking_context(self, mask: torch.Tensor, strategy: str):
        if strategy == "random":
            return patch.object(
                self.vendor_module, "random_masking",
                side_effect=lambda tokens, ratio: forced_random_mask(tokens, mask),
            )
        return nullcontext()

    @torch.inference_mode()
    def predict(self, noisy_iq: torch.Tensor, mask: torch.Tensor, task: str = "random_block") -> torch.Tensor:
        if task not in TASKS:
            raise ValueError(f"unsupported comparison task: {task}")
        if self.name == "upa":
            batch_size, _, time_steps, antennas, frequencies = noisy_iq.shape
            if antennas != 32:
                raise ValueError("the frozen D4 UPA checkpoint requires 4x8 antennas")
            complex_signal = torch.complex(noisy_iq[:, 0], noisy_iq[:, 1])
            upa_signal = complex_signal.permute(0, 1, 3, 2).reshape(
                batch_size, time_steps, frequencies, 4, 8
            )
            token_mask = upa_token_mask(mask, batch_size)
            with patch.object(upa_module, "make_mask", return_value=token_mask):
                prediction = self.model(upa_signal, mask_type="random")["prediction"]
            prediction = prediction.reshape(batch_size, time_steps, frequencies, antennas).permute(0, 1, 3, 2)
            return torch.stack((prediction.real, prediction.imag), dim=1).float().cpu()
        return self.predict_official(noisy_iq, mask, native_strategy=self.official_strategy(task))

    @torch.inference_mode()
    def predict_native_forward(self, noisy_iq: torch.Tensor, mask: torch.Tensor, task: str) -> torch.Tensor:
        if self.name == "upa" or task not in TASKS:
            raise ValueError("native forward check requires an official model and supported task")
        strategy = self.official_strategy(task)
        context = self.masking_context(mask, strategy)
        native_input = list(noisy_iq) if self.name == "wifo" else noisy_iq
        with context, patch.object(torch, "randn_like", return_value=torch.zeros_like(noisy_iq)):
            output = self.model(
                native_input, mask_ratio=float(mask.float().mean()), mask_strategy=strategy, data="D4"
            )
        native_prediction, native_target, native_mask = output[2:5]
        if self.name == "wifo":
            prediction = torch.cat((native_prediction.real, native_prediction.imag), dim=-1)
            target = torch.cat((native_target.real, native_target.imag), dim=-1)
            packing = "interleaved"
        else:
            prediction = native_prediction.flatten(2)
            target = native_target.flatten(2)
            packing = "channel_first"
        torch.testing.assert_close(pack_iq(noisy_iq, packing), target, rtol=0, atol=0)
        expected_mask = mask.flatten().to(native_mask.device).expand(noisy_iq.shape[0], -1)
        if not torch.equal(native_mask.reshape_as(expected_mask).bool(), expected_mask):
            raise ValueError("official forward used a different physical mask")
        return unpack_iq(prediction, tuple(noisy_iq.shape), packing).float().cpu()

    @torch.inference_mode()
    def predict_official(
        self, noisy_iq: torch.Tensor, mask: torch.Tensor, native_strategy: str | None = None
    ) -> torch.Tensor:
        strategy = native_strategy or "random"
        context = self.masking_context(mask, strategy)
        with context:
            encoded = self.model.forward_encoder(
                noisy_iq, mask_ratio=float(mask.float().mean()), mask_strategy=strategy,
                data="D4", scale=[1, 1, 1],
            )
        latent, actual_mask, restored_ids, input_size = encoded[:4]
        expected_mask = mask.flatten().to(actual_mask.device).expand(noisy_iq.shape[0], -1)
        if not torch.equal(actual_mask.reshape_as(expected_mask).bool(), expected_mask):
            raise ValueError("official encoder used a different physical mask")
        decoded = self.model.forward_decoder(
            latent, restored_ids, strategy, input_size=input_size, data="D4", scale=[1, 1, 1]
        )
        if self.name == "wifo2":
            decoded = decoded[0]
        prediction = self.model.decoder_pred(decoded)
        packing = "interleaved" if self.name == "wifo" else "channel_first"
        return unpack_iq(prediction, tuple(noisy_iq.shape), packing).float().cpu()


def load_adapter(
    model_name: str, assets_dir: Path, specifications: dict,
    upa_checkpoint: Path, device: torch.device,
) -> InferenceAdapter:
    if model_name == "upa":
        checkpoint_path = upa_checkpoint
        provenance = verify_upa_checkpoint(checkpoint_path)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if payload.get("noise_snr_db") != 20.0:
            raise ValueError("UPA checkpoint must match the frozen 20 dB experiment")
        if payload.get("epoch") != provenance["checkpoint_epoch"]:
            raise ValueError("UPA checkpoint epoch differs from its completion receipt")
        configuration = ModelConfig.from_dict(payload["extra"]["config"])
        configuration.noise_snr_db = None
        model = UPAMAE(configuration)
        model.load_state_dict(payload["model"], strict=True)
        module = None
        metadata = {**provenance, "native_target": "noisy", "antenna_patch": 1}
    else:
        specification = specifications[model_name]
        source_dir = assets_dir / "vendor" / specification["source_directory"]
        commit = subprocess.check_output(["git", "-C", str(source_dir), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(source_dir), "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()
        if commit != specification["source_commit"] or dirty:
            raise ValueError("official source revision differs from the pinned clean revision")
        checkpoint_path = assets_dir / "weights" / specification["weight_filename"]
        if checkpoint_path.stat().st_size != specification["weight_bytes"]:
            raise ValueError("official checkpoint download is incomplete")
        if file_sha256(checkpoint_path) != specification["weight_sha256"]:
            raise ValueError("official checkpoint SHA256 mismatch")
        module = import_vendor(source_dir, model_name)
        args = SimpleNamespace(
            size=specification["size_argument"], t_patch_size=4, patch_size=4,
            pos_emb="SinCos_3D", no_qkv_bias=False, MoE=False, device_id=0, his_len=16,
        )
        factory = module.WiFo_model if model_name == "wifo" else module.WiFo2_model
        model = factory(args)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        load_metadata = load_official_state_dict(model, extract_state_dict(payload), model_name)
        metadata = {
            **load_metadata,
            "source_commit": commit, "hub_revision": specification["hub_revision"],
            "native_target": "noisy" if model_name == "wifo" else "clean",
            "antenna_patch": 4,
            "published_native_tasks": list(getattr(model, "task_to_id", {"random": 0, "temporal": 1, "fre": 2})),
            "spatial_group_is_native_published_task": False,
        }
    metadata.update(
        checkpoint=str(checkpoint_path.resolve()), checkpoint_sha256=file_sha256(checkpoint_path),
        strict_load=True, total_parameters=sum(parameter.numel() for parameter in model.parameters()),
        trainable_parameters=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    )
    model.eval().to(device)
    return InferenceAdapter(model_name, model, metadata, module)
