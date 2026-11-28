"""Pure-Mock feature bridge, checkpoint and RNG tests; no training operations."""

import random

import numpy as np
import pytest
import torch
from torch import nn

from wifo_upa.ca_ks import CAKSConfig
from wifo_upa.config import ModelConfig
from wifo_upa.feature_distillation import (
    capture_layer_output,
    cosine_feature_distance,
    frequency_feature_masks,
    student_to_teacher_patch_indices,
)
from wifo_upa.frequency_distillation_v2 import (
    STUDENT_CHECKPOINT_KIND,
    STUDENT_PARAMETERS,
    predict_features_with_isolated_rng,
    validate_student_checkpoint_payload,
)
from wifo_upa.hetercsi_feature_teacher import predict_frequency_with_decoder_features
from wifo_upa.masks import frequency_mask
from wifo_upa.runtime import isolated_rng


def test_d4_feature_masks_and_patch_ownership_preserve_physical_positions():
    shape = (2, 16, 32, 4, 8)
    student_token_mask = frequency_mask((2, 4, 8, 4, 8), 0.5)
    student, teacher = frequency_feature_masks(student_token_mask, shape)
    assert student.shape == (2, 1024) and teacher.shape == (2, 256)
    assert student.sum(dim=1).tolist() == [512, 512]
    assert teacher.sum(dim=1).tolist() == [128, 128]
    token_grid = student_token_mask.reshape(2, 4, 8, 4, 8)
    assert not token_grid[:, :, :4].any()
    assert token_grid[:, :, 4:].all()

    ownership = student_to_teacher_patch_indices(shape)
    assert ownership.shape == (1024,) and ownership.max().item() == 255
    torch.testing.assert_close(
        student, teacher.gather(1, ownership.unsqueeze(0).expand(2, -1)), rtol=0, atol=0
    )


def test_cosine_distance_is_scale_invariant_and_retains_student_graph():
    student = torch.tensor([[[1.0, -2.0, 3.0], [2.0, 1.0, -1.0]]], requires_grad=True)
    selected = torch.tensor([[[2.0, -4.0, 6.0], [-1.0, 2.0, 1.0]]], requires_grad=True)
    baseline = cosine_feature_distance(student, selected)
    scaled = cosine_feature_distance(student * 7.0, selected * 0.25)
    torch.testing.assert_close(baseline, scaled, rtol=1e-6, atol=1e-7)
    assert baseline.grad_fn is not None and student.grad is None and selected.grad is None
    assert 0 <= baseline.item() <= 2


def test_forward_hook_captures_exact_output_without_detaching():
    layer = nn.Linear(3, 4)
    inputs = torch.randn(2, 5, 3, requires_grad=True)
    with capture_layer_output(layer) as captured:
        output = layer(inputs)
    assert captured["features"] is output
    assert captured["features"].requires_grad and captured["features"].grad_fn is not None
    layer(inputs)
    assert list(captured) == ["features"]


class MockHeterCSIModel(nn.Module):
    """Small official-interface stand-in that masks before every computation."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(128, 512, bias=False)
        self.decoder_norm = nn.LayerNorm(512)
        self.requires_grad_(False).eval()

    @staticmethod
    def token_mask(batch: int, device: torch.device) -> torch.Tensor:
        frequency = (torch.arange(8, device=device) >= 4).reshape(1, 1, 8, 1)
        return frequency.expand(batch, 4, 8, 8).reshape(batch, 256)

    def forward(self, tokens, lengths, sizes, mask_ratio, mask_strategy):
        assert mask_ratio == 0.5 and mask_strategy == "freq"
        assert tuple(tokens.shape[1:]) == (256, 128)
        assert tuple(lengths.shape) == (tokens.shape[0],)
        assert tuple(sizes.shape) == (3, tokens.shape[0])
        returned = self.token_mask(tokens.shape[0], tokens.device)
        visible = tokens.masked_fill(returned.unsqueeze(-1), 0)
        features = self.decoder_norm(self.projection(visible))
        return None, visible, returned


class MockTeacher:
    def __init__(self):
        self.model = MockHeterCSIModel()
        self.device = torch.device("cpu")

    def assert_frozen(self):
        assert not self.model.training
        assert all(not parameter.requires_grad for parameter in self.model.parameters())


def test_mock_teacher_decoder_features_cover_target_grid_without_hidden_input_dependency():
    teacher = MockTeacher()
    H = torch.complex(torch.ones(1, 16, 32, 4, 8), torch.full((1, 16, 32, 4, 8), 0.5))
    token_mask = frequency_mask((1, 4, 8, 4, 8), 0.5)
    first = predict_frequency_with_decoder_features(teacher, H, token_mask)
    assert first["prediction"].shape == H.shape
    assert first["decoder_features"].shape == (1, 256, 512)
    assert first["token_mask"].shape == (1, 256)
    assert not first["decoder_features"].requires_grad

    physical = token_mask.reshape(1, 4, 8, 4, 8)
    physical = physical.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)
    changed = torch.where(physical, H * 0 + 1000, H)
    second = predict_frequency_with_decoder_features(teacher, changed, token_mask)
    torch.testing.assert_close(first["prediction"], second["prediction"], rtol=0, atol=0)
    torch.testing.assert_close(
        first["decoder_features"], second["decoder_features"], rtol=0, atol=0
    )


def test_v2_teacher_rng_isolation_restores_python_numpy_and_torch(monkeypatch):
    def random_consuming_adapter(teacher, H, mask, pt, pf):
        random.random()
        np.random.random()
        torch.rand(4)
        return {"prediction": H, "decoder_features": H, "token_mask": mask}

    monkeypatch.setattr(
        "wifo_upa.frequency_distillation_v2.predict_frequency_with_decoder_features",
        random_consuming_adapter,
    )
    H = torch.zeros(1, dtype=torch.complex64)
    mask = torch.zeros(1, dtype=torch.bool)
    with isolated_rng(312):
        expected = (random.random(), np.random.random(), torch.rand(4))
    with isolated_rng(312):
        predict_features_with_isolated_rng(object(), H, mask)
        actual = (random.random(), np.random.random(), torch.rand(4))
    assert actual[:2] == expected[:2]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)


def valid_student_payload() -> dict:
    ca_ks = CAKSConfig(
        student_feature_dim=512, teacher_feature_dim=512, projection_dim=256,
        num_heads=8, lambda_kd=0.5, lambda_caks=0.1, eps=1e-8,
    ).to_dict()
    return {
        "checkpoint_kind": STUDENT_CHECKPOINT_KIND,
        "model": {},
        "epoch": 5,
        "noise_snr_db": 20.0,
        "student_parameter_count": STUDENT_PARAMETERS,
        "extra": {
            "protocol": "hetercsi-frequency-output-ca-ks-v2",
            "student_parameter_count": STUDENT_PARAMETERS,
            "config": ModelConfig().to_dict(),
            "ca_ks": ca_ks,
        },
    }


def test_student_checkpoint_contract_accepts_only_deployment_export():
    payload = valid_student_payload()
    config, ca_ks = validate_student_checkpoint_payload(payload)
    assert config.noise_snr_db == 20.0
    assert ca_ks.lambda_kd == 0.5 and ca_ks.lambda_caks == 0.1

    training = valid_student_payload()
    training["checkpoint_kind"] = "full_upa_ca_ks_training"
    training["ca_ks"] = {}
    training["optimizer"] = {}
    with pytest.raises(ValueError):
        validate_student_checkpoint_payload(training)

    teacher = valid_student_payload()
    teacher["teacher"] = {}
    with pytest.raises(ValueError):
        validate_student_checkpoint_payload(teacher)

    wrong_parameters = valid_student_payload()
    wrong_parameters["student_parameter_count"] += 1
    with pytest.raises(ValueError, match="unchanged Full UPA"):
        validate_student_checkpoint_payload(wrong_parameters)
