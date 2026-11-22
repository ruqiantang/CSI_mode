import pytest
import torch

from wifo_upa.config import ModelConfig
from wifo_upa.evaluate import (
    estimate_baseline_flops,
    estimate_model_flops,
    nmse_full,
    parameter_count,
    masked_nmse,
)
from wifo_upa.baseline import baseline_masked_nmse
from wifo_upa.model import UPAMAE


def tiny_config() -> ModelConfig:
    return ModelConfig.from_dict(
        {
            "embed_dim": 16,
            "decoder_embed_dim": 16,
            "depth": 1,
            "decoder_depth": 1,
            "num_heads": 2,
            "decoder_num_heads": 2,
            "mlp_ratio": 1.0,
        }
    )


def test_nmse_full_matches_error_power_ratio() -> None:
    torch.manual_seed(13)
    H = torch.complex(
        torch.randn(2, 4, 4, 1, 2), torch.randn(2, 4, 4, 1, 2)
    )
    prediction = H.clone()
    assert nmse_full(H, prediction) == pytest.approx(0.0)

    prediction = torch.zeros_like(H)
    assert nmse_full(H, prediction) == pytest.approx(1.0)


def test_parameter_count_counts_trainable_tensors() -> None:
    model = UPAMAE(tiny_config())
    count = parameter_count(model)
    assert count > 0
    assert count == sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_estimate_model_flops_is_positive_and_validated() -> None:
    flops = estimate_model_flops(
        tiny_config(), T=8, K=8, Nh=2, Nv=2, visible_ratio=0.5
    )
    assert flops > 0
    with pytest.raises(ValueError):
        estimate_model_flops(tiny_config(), T=8, K=8, Nh=2, Nv=2, visible_ratio=0)


def test_baseline_flops_use_flattened_antenna_token_count() -> None:
    config = tiny_config()
    baseline = estimate_baseline_flops(
        config, T=8, K=8, Nh=2, Nv=2, visible_ratio=0.5
    )
    upa = estimate_model_flops(
        config, T=8, K=8, Nh=2, Nv=2, visible_ratio=0.5
    )
    assert baseline > 0
    assert baseline < upa
    with pytest.raises(ValueError):
        estimate_baseline_flops(
            config, T=8, K=8, Nh=1, Nv=2, visible_ratio=0.5
        )


@pytest.mark.parametrize("metric", [nmse_full, masked_nmse, baseline_masked_nmse])
def test_nmse_averages_samples_not_batch_power(metric):
    target = torch.ones(2, 4, 4, 1, 4, dtype=torch.complex128)
    target[1] *= 10
    prediction = target.clone()
    prediction[0] = 0
    if metric is nmse_full:
        actual = metric(target, prediction)
    else:
        tokens = 1 if metric is baseline_masked_nmse else 4
        actual = metric(target, prediction, torch.ones(2, tokens, dtype=torch.bool), 4, 4)
    assert actual == pytest.approx(0.5)


@pytest.mark.parametrize("metric", [nmse_full, masked_nmse, baseline_masked_nmse])
def test_nmse_rejects_an_individual_zero_power_sample(metric):
    target = torch.ones(2, 4, 4, 1, 4, dtype=torch.complex128)
    target[1] = 0
    with pytest.raises(ValueError, match="all-zero"):
        if metric is nmse_full:
            metric(target, target)
        else:
            tokens = 1 if metric is baseline_masked_nmse else 4
            metric(target, target, torch.ones(2, tokens, dtype=torch.bool), 4, 4)


def test_evaluation_weights_partial_last_batch_by_sample_count():
    from wifo_upa.train import Trainer

    trainer = Trainer(UPAMAE(tiny_config()), device="cpu")
    target = torch.ones(3, 4, 4, 1, 4, dtype=torch.complex128)
    target[2] *= 10

    def fixed_output(channel, task, training):
        prediction = channel.clone()
        prediction[channel.real[:, 0, 0, 0, 0] == 10] = 0
        return {
            "prediction": prediction, "target": channel,
            "mask": torch.ones(channel.shape[0], 4, dtype=torch.bool),
            "num_tokens": 4, "num_visible_tokens": 2,
        }

    trainer._run_one = fixed_output
    for batch_size in (1, 2, 3):
        for result in (trainer.evaluate_task(torch.split(target, batch_size), "random"),
                       trainer.evaluate(torch.split(target, batch_size))):
            assert result["samples"] == 3
            assert result["nmse"] == pytest.approx(1 / 3)
            assert result["nmse_full"] == pytest.approx(1 / 3)
