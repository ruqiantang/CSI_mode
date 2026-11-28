"""V2 HeterCSI Decoder-feature extraction using the pinned V1 teacher."""

from __future__ import annotations

import pdb
from unittest.mock import patch

import torch

from .feature_distillation import capture_layer_output
from .hetercsi_teacher import (
    complex_to_hetercsi_iq,
    hetercsi_iq_to_complex,
    student_mask_to_hetercsi,
)
from .official_comparison import validate_iq
from .public_candidates import pack_candidate, unpack_candidate


@torch.no_grad()
def predict_frequency_with_decoder_features(
    teacher,
    noisy_H: torch.Tensor,
    student_token_mask: torch.Tensor,
    pt: int = 4,
    pf: int = 4,
) -> dict[str, torch.Tensor]:
    """Return V1-equivalent prediction plus final ``decoder_norm`` features.

    The official forward restores masked tokens before ``decoder_blocks`` and
    calls ``decoder_norm`` immediately before ``decoder_pred``. Thus the hook
    covers target positions while receiving only visible encoder context and
    learned mask tokens, never hidden target patches from the input.
    """
    teacher.model.eval()
    teacher.assert_frozen()
    teacher_mask = student_mask_to_hetercsi(student_token_mask, tuple(noisy_H.shape), pt, pf)
    iq = complex_to_hetercsi_iq(noisy_H)
    validate_iq(iq)
    tokens = pack_candidate(iq).to(teacher.device)
    token_mask = teacher_mask.to(teacher.device)
    B = tokens.shape[0]
    lengths = torch.full((B,), 256, dtype=torch.long, device=teacher.device)
    sizes = torch.tensor([16, 32, 32], device=teacher.device).unsqueeze(1).expand(3, B)
    with capture_layer_output(teacher.model.decoder_norm) as captured:
        with patch.object(pdb, "set_trace", lambda: None):
            _, prediction, returned = teacher.model(
                tokens, lengths, sizes, mask_ratio=0.5, mask_strategy="freq"
            )
    if "features" not in captured:
        raise RuntimeError("HeterCSI decoder_norm did not produce features")
    if not torch.equal(returned.bool(), token_mask.flatten(1)):
        raise ValueError("HeterCSI used a different physical frequency mask")
    output_iq = unpack_candidate(prediction, tuple(iq.shape)).float()
    output = hetercsi_iq_to_complex(output_iq, tuple(noisy_H.shape))
    features = captured["features"]
    if features.ndim != 3 or tuple(features.shape[:2]) != (B, 256):
        raise ValueError("HeterCSI decoder_norm features must cover 256 D4 tokens")
    if not torch.isfinite(features).all() or output.shape != noisy_H.shape or not torch.isfinite(output).all():
        raise ValueError("non-finite or misaligned HeterCSI Decoder output")
    return {
        "prediction": output.detach(),
        "decoder_features": features.detach(),
        "token_mask": token_mask.flatten(1).detach(),
    }
