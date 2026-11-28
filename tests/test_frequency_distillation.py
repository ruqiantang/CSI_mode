import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from wifo_upa.config import ModelConfig
from wifo_upa.data import TensorCSIDataset
from wifo_upa.evaluate import masked_nmse
from wifo_upa.frequency_distillation import (
    FrequencyDistillationTrainer, frequency_preflight,
    predict_frequency_with_isolated_rng,
)
from wifo_upa.hetercsi_teacher import (
    complex_to_hetercsi_iq, hetercsi_iq_to_complex, student_mask_to_hetercsi,
)
from wifo_upa.kd_loss import frequency_output_kd_loss, masked_complex_nmse
from wifo_upa.masks import frequency_mask
from wifo_upa.runtime import isolated_rng


def tiny_model():
    return __import__("wifo_upa.model", fromlist=["UPAMAE"]).UPAMAE(ModelConfig.from_dict({
        "embed_dim": 16, "decoder_embed_dim": 16, "depth": 1, "decoder_depth": 1,
        "num_heads": 2, "decoder_num_heads": 2, "mlp_ratio": 1.0,
        "use_upa_bias": True, "allow_spatial_mask": True, "dropout": 0.0,
        "noise_snr_db": 20.0,
    }))


def sample(batch=2):
    return torch.complex(
        torch.randn(batch, 16, 32, 4, 8), torch.randn(batch, 16, 32, 4, 8)
    )


def test_kd_loss_uses_only_masked_tokens():
    torch.manual_seed(3)
    target = sample(1)
    student = target.clone()
    teacher = (target * 0.5).detach()
    mask = frequency_mask((1, 4, 8, 4, 8), 0.5)
    losses = frequency_output_kd_loss(student, teacher, target, mask, 0.1)
    assert torch.isclose(losses["gt"], torch.zeros(()), atol=1e-7)
    assert losses["kd"] > 0
    assert torch.isclose(losses["total"], losses["gt"] + 0.1 * losses["kd"])
    physical = mask.reshape(1, 4, 8, 4, 8)
    physical = physical.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)
    visible_perturbed = torch.where(~physical, student.detach() + 100, student.detach())
    hidden_perturbed = torch.where(physical, student.detach() + 100, student.detach())
    assert torch.isclose(
        masked_complex_nmse(visible_perturbed, target, mask), torch.zeros(()), atol=1e-7,
    )
    assert masked_complex_nmse(hidden_perturbed, target, mask) > 0


@pytest.mark.training_integration
def test_kd_loss_backpropagates_only_to_student():
    target = sample(1)
    student = target.clone().requires_grad_(True)
    teacher = (target * 0.5).detach()
    mask = frequency_mask((1, 4, 8, 4, 8), 0.5)
    losses = frequency_output_kd_loss(student, teacher, target, mask, 0.1)
    losses["total"].backward()
    assert student.grad is not None and teacher.grad is None


def test_mask_bridge_and_iq_roundtrip_preserve_d4_positions():
    H = sample(2)
    mask = frequency_mask((2, 4, 8, 4, 8), 0.5)
    teacher_mask = student_mask_to_hetercsi(mask, tuple(H.shape))
    assert teacher_mask.shape == (2, 4, 8, 8)
    assert not teacher_mask[:, :, :4].any()
    assert teacher_mask[:, :, 4:].all()
    iq = complex_to_hetercsi_iq(H)
    assert iq.shape == (2, 2, 16, 32, 32)
    restored = hetercsi_iq_to_complex(iq, tuple(H.shape))
    torch.testing.assert_close(restored, H.to(torch.complex64))


class FakeTeacher:
    def __init__(self):
        self.model = nn.Identity().eval()
        self.calls = []

    def assert_frozen(self):
        assert not self.model.training

    @torch.no_grad()
    def predict_frequency(self, H, mask, pt=4, pf=4):
        self.calls.append((H.clone(), mask.clone()))
        B, T, K, Nh, Nv = H.shape
        physical = mask.reshape(B, T // pt, K // pf, Nh, Nv)
        physical = physical.repeat_interleave(pt, 1).repeat_interleave(pf, 2)
        return torch.where(physical, torch.zeros_like(H), H).detach()


class RandomConsumingTeacher:
    def __init__(self):
        self.calls = []

    def predict_frequency(self, H, mask, pt=4, pf=4):
        self.calls.append((H, mask, pt, pf))
        random.random()
        np.random.random()
        torch.rand(4)
        return H


def test_teacher_rng_isolation_preserves_student_random_stream():
    teacher = RandomConsumingTeacher()
    H = torch.zeros(1, dtype=torch.complex64)
    mask = torch.zeros(1, dtype=torch.bool)
    with isolated_rng(991):
        expected = (random.random(), np.random.random(), torch.rand(4))
    with isolated_rng(991):
        prediction = predict_frequency_with_isolated_rng(teacher, H, mask)
        actual = (random.random(), np.random.random(), torch.rand(4))
    assert prediction is H
    assert len(teacher.calls) == 1
    call = teacher.calls[0]
    assert call[0] is H and call[1] is mask and call[2:] == (4, 4)
    assert actual[:2] == expected[:2]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)


@pytest.mark.training_integration
def test_single_batch_backward_epoch_and_checkpoint(tmp_path):
    torch.manual_seed(7)
    teacher = FakeTeacher()
    trainer = FrequencyDistillationTrainer(
        tiny_model(), teacher=teacher, lambda_kd=0.1, lr=1e-4,
        device="cpu", precision="fp32",
    )
    H = sample(2)
    report = frequency_preflight(trainer, H)
    assert report["supervision_target"] == "clean_csi"
    assert report["single_batch_forward_backward"]
    assert report["teacher_gradients_empty"]
    assert report["hidden_target_perturbation_max_difference"] == 0
    loader = DataLoader(TensorCSIDataset(list(H)), batch_size=2)
    metrics = trainer.train_epoch(loader)
    assert metrics["samples"] == 2 and metrics["gt_loss"] > 0 and metrics["kd_loss"] > 0
    path = tmp_path / "last.pt"
    trainer.save_checkpoint(path, 1, {"history": [], "best_score": 1.0, "best_epoch": 1})
    assert path.is_file()


def test_noisy_teacher_input_has_clean_ground_truth_loss_and_validation():
    trainer = FrequencyDistillationTrainer(
        tiny_model(), teacher=FakeTeacher(), lambda_kd=0.1,
        device="cpu", precision="fp32",
    )
    H = sample(2)
    with isolated_rng(71):
        result = trainer.forward_frequency(H)
    output = result["student"]
    expected = masked_complex_nmse(output["prediction"], H, output["mask"])
    noisy = masked_complex_nmse(output["prediction"], output["target"], output["mask"])
    torch.testing.assert_close(result["losses"]["gt"], expected)
    assert not torch.isclose(result["losses"]["gt"], noisy)
    teacher_input = trainer.teacher.calls[-1][0]
    torch.testing.assert_close(teacher_input, output["target"])
    assert not torch.equal(teacher_input, H)

    loader = DataLoader(TensorCSIDataset(list(H)), batch_size=2)
    with isolated_rng(91):
        metrics = trainer.evaluate_task(loader, "frequency")
    with isolated_rng(91):
        evaluation_batch = next(iter(loader))
        evaluation = trainer._run_one(evaluation_batch, "frequency", False)
    expected = masked_nmse(H, evaluation["prediction"], evaluation["mask"], 4, 4)
    noisy = masked_nmse(
        evaluation["target"], evaluation["prediction"], evaluation["mask"], 4, 4,
    )
    assert metrics["nmse"] == expected
    assert metrics["nmse"] != noisy


def test_gt_only_control_logs_zero_kd():
    trainer = FrequencyDistillationTrainer(
        tiny_model(), lambda_kd=0.0, device="cpu", precision="fp32"
    )
    result = trainer.forward_frequency(sample(1))
    assert result["losses"]["kd"] == 0
    assert torch.equal(result["losses"]["total"], result["losses"]["gt"])


@pytest.mark.training_integration
def test_frequency_checkpoint_resume_matches_continuous_training(tmp_path):
    torch.manual_seed(17)
    continuous = FrequencyDistillationTrainer(
        tiny_model(), teacher=FakeTeacher(), lambda_kd=0.1, lr=1e-4,
        device="cpu", precision="fp32",
    )
    continuous.make_scheduler(total_steps=2)
    H = sample(4)

    def run_epoch(trainer, epoch):
        generator = torch.Generator().manual_seed(17 + epoch)
        loader = DataLoader(
            TensorCSIDataset(list(H)), batch_size=2, shuffle=True, generator=generator,
        )
        return trainer.train_epoch(loader, epoch)

    run_epoch(continuous, 0)
    checkpoint = tmp_path / "last.pt"
    continuous.save_checkpoint(checkpoint, 1, {"protocol": "test-clean-kd"})
    run_epoch(continuous, 1)

    resumed = FrequencyDistillationTrainer(
        tiny_model(), teacher=FakeTeacher(), lambda_kd=0.1, lr=1e-4,
        device="cpu", precision="fp32",
    )
    resumed.make_scheduler(total_steps=2)
    assert resumed.load_checkpoint(
        checkpoint, expected_extra={"protocol": "test-clean-kd"},
        require_reproducible=True,
    ) == 1
    run_epoch(resumed, 1)
    assert resumed.optimizer_updates == continuous.optimizer_updates == 4
    for name, parameter in resumed.model.state_dict().items():
        torch.testing.assert_close(
            parameter, continuous.model.state_dict()[name], rtol=0, atol=0,
        )
