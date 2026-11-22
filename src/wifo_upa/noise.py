"""Batch-power AWGN and checkpoint noise-protocol checks."""

from __future__ import annotations

from typing import Any, Mapping

import torch


def add_batch_awgn(
    signal: torch.Tensor, snr_db: float | None
) -> torch.Tensor:
    """Add real-valued I/Q noise using the entire batch's mean power."""
    if snr_db is None:
        return signal
    if not signal.is_floating_point() or signal.numel() == 0:
        raise ValueError("AWGN requires a nonempty real floating-point tensor")

    with torch.autocast(device_type=signal.device.type, enabled=False):
        working = signal if signal.dtype == torch.float64 else signal.float()
        noise_power = working.square().mean() * 10 ** (-snr_db / 10)
        noisy = working + torch.randn_like(working) * noise_power.sqrt()
    return noisy.to(signal.dtype)


def check_checkpoint_noise(
    snr_db: float | None, checkpoint: Mapping[str, Any]
) -> None:
    """Reject silent changes to the SNR when loading saved experiments."""
    saved_snr_db = checkpoint.get("noise_snr_db")
    if snr_db != saved_snr_db:
        raise ValueError(
            f"noise_snr_db mismatch: config={snr_db}, "
            f"checkpoint={saved_snr_db}. "
            "Legacy checkpoints without this field used no runtime noise; "
            "set noise_snr_db: null to reproduce them. "
            "Use a matching config, or start a new run to change the noise protocol."
        )
