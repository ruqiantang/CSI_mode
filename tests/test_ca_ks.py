"""Pure-Mock CA-KS tensor contracts; no backward or optimizer execution."""

from pathlib import Path

import pytest
import torch

from wifo_upa.ca_ks import CAKSConfig, CrossAttentionKnowledgeSelection
from wifo_upa.feature_distillation import cosine_feature_distance


ROOT = Path(__file__).resolve().parents[1]


def tiny_config(**changes) -> CAKSConfig:
    values = {
        "student_feature_dim": 12,
        "teacher_feature_dim": 8,
        "projection_dim": 8,
        "num_heads": 2,
        "lambda_kd": 0.5,
        "lambda_caks": 0.1,
        "eps": 1e-8,
    }
    values.update(changes)
    return CAKSConfig(**values)


def test_cross_attention_uses_target_queries_and_normalizes_over_teacher_keys():
    torch.manual_seed(5)
    module = CrossAttentionKnowledgeSelection(tiny_config()).eval()
    student = torch.randn(2, 6, 12, requires_grad=True)
    teacher = torch.randn(2, 4, 8)
    student_mask = torch.tensor([
        [False, True, False, True, False, True],
        [True, False, True, False, True, False],
    ])
    teacher_mask = torch.tensor([
        [False, True, False, True],
        [True, False, True, False],
    ])
    result = module(student, teacher, student_mask, teacher_mask, return_attention=True)

    assert result["student"].shape == (2, 3, 12)
    assert result["selected_teacher"].shape == (2, 3, 12)
    assert result["attention"].shape == (2, 2, 3, 2)
    torch.testing.assert_close(
        result["attention"].sum(dim=-1), torch.ones(2, 2, 3), rtol=0, atol=1e-6
    )
    torch.testing.assert_close(result["student"], student[student_mask].reshape(2, 3, 12))
    assert result["student"].requires_grad and result["student"].grad_fn is not None
    assert result["selected_teacher"].requires_grad
    assert result["selected_teacher"].grad_fn is not None
    assert not teacher.requires_grad and teacher.grad is None
    assert result["attention_stats"]["query_tokens"].item() == 3
    assert result["attention_stats"]["key_value_tokens"].item() == 2

    loss = cosine_feature_distance(result["student"], result["selected_teacher"])
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.grad_fn is not None
    # Graph inspection only: deliberately do not call backward or autograd.grad.
    assert student.grad is None


def test_visible_student_tokens_do_not_enter_ca_ks():
    torch.manual_seed(8)
    module = CrossAttentionKnowledgeSelection(tiny_config()).eval()
    student = torch.randn(1, 6, 12, requires_grad=True)
    teacher = torch.randn(1, 4, 8)
    student_mask = torch.tensor([[False, False, False, True, True, True]])
    teacher_mask = torch.tensor([[False, False, True, True]])
    first = module(student, teacher, student_mask, teacher_mask)
    changed = student.detach().clone()
    changed[:, :3] = 1000
    changed.requires_grad_(True)
    second = module(changed, teacher, student_mask, teacher_mask)
    torch.testing.assert_close(first["student"], second["student"], rtol=0, atol=0)
    torch.testing.assert_close(
        first["selected_teacher"], second["selected_teacher"], rtol=0, atol=0
    )


def test_ca_ks_rejects_teacher_gradient_and_feature_width_mismatch():
    module = CrossAttentionKnowledgeSelection(tiny_config())
    student = torch.randn(1, 2, 12)
    teacher = torch.randn(1, 2, 8)
    mask = torch.ones(1, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match="detached"):
        module(student, teacher.requires_grad_(True), mask, mask)
    with pytest.raises(ValueError, match="never truncation or repetition"):
        module(student, torch.randn(1, 2, 7), mask, mask)


def test_fixed_v2_configuration_and_auxiliary_parameter_count():
    config = CAKSConfig.from_yaml(ROOT / "configs/hetercsi_frequency_kd_v2.yaml")
    assert config.lambda_kd == 0.5 and config.lambda_caks == 0.1
    assert config.projection_dim == 256 and config.num_heads == 8
    module = CrossAttentionKnowledgeSelection(config)
    assert sum(parameter.numel() for parameter in module.parameters()) == 525_568
    with pytest.raises(ValueError, match="fixes"):
        tiny_config(lambda_caks=0.2)
