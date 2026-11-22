from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import pytest
import torch
from torch import nn

from wifo_upa.config import ModelConfig
from wifo_upa.model import UPAMAE
from wifo_upa.runtime import capture_rng_state, isolated_rng, restore_rng_state, seed_all
from wifo_upa.train import Trainer


def small_config():
    return ModelConfig.from_dict({
        "embed_dim": 16, "decoder_embed_dim": 16, "depth": 1, "decoder_depth": 1,
        "num_heads": 2, "decoder_num_heads": 2, "mlp_ratio": 1.0,
        "spatial_types": ("antenna",),
    })


class DeterministicModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = small_config()
        self.config.noise_snr_db = None
        self.scale = nn.Parameter(torch.tensor(0.3, dtype=torch.float64))
        self.offset = nn.Parameter(torch.tensor(-0.2, dtype=torch.float64))

    def forward(self, channel, mask_type, ratio, spatial_type=None):
        prediction = channel * self.scale + self.offset
        loss = (prediction.real - channel.real.square() * (1 + ratio)).square().mean()
        return {
            "loss": loss, "prediction": prediction, "target": channel,
            "mask": torch.ones(channel.shape[0], 4, dtype=torch.bool),
            "num_tokens": 4, "num_visible_tokens": 2,
        }


def deterministic_samples(count):
    real = torch.linspace(0.1, 1.0, count, dtype=torch.float64)
    real = real.reshape(-1, 1, 1, 1, 1).expand(-1, 4, 4, 1, 4).clone()
    return torch.complex(real, torch.zeros_like(real))


@pytest.mark.parametrize("sizes,accumulation", [([2, 2, 2, 2, 1], 2), ([3, 3, 1, 2], 3)])
def test_accumulation_matches_large_batches_including_unequal_tail(sizes, accumulation):
    samples = deterministic_samples(sum(sizes))
    micro_batches = list(torch.split(samples, sizes))
    full_batches = [
        torch.cat(micro_batches[start:start + accumulation])
        for start in range(0, len(micro_batches), accumulation)
    ]
    accumulated = Trainer(DeterministicModel(), task_schedule="sequential", grad_accum_steps=accumulation,
                          grad_clip=None, precision="fp32", device="cpu")
    large = Trainer(DeterministicModel(), task_schedule="sequential", grad_clip=None,
                    precision="fp32", device="cpu")
    for trainer in (accumulated, large):
        trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
        trainer.make_scheduler(total_steps=4, warmup_steps=1)
    actual = accumulated.train_epoch(micro_batches)
    expected = large.train_epoch(full_batches)
    for name, parameter in accumulated.model.state_dict().items():
        torch.testing.assert_close(parameter, large.model.state_dict()[name], rtol=1e-12, atol=1e-12)
    assert actual["loss"] == pytest.approx(expected["loss"], rel=1e-12)
    assert actual["samples"] == sum(sizes)
    assert actual["optimizer_steps"] == len(full_batches)
    assert actual["last_update_samples"] == full_batches[-1].shape[0]
    assert accumulated.scheduler.last_epoch == len(full_batches)


def test_d4_accumulation_keeps_all_9000_samples_and_final_40():
    trainer = Trainer(DeterministicModel(), task_schedule="sequential", grad_accum_steps=8, device="cpu")
    trainer.make_scheduler(total_steps=14200, warmup_steps=355)
    metrics = trainer.train_epoch(torch.split(deterministic_samples(9000), 16))
    assert metrics["batches"] == 563
    assert metrics["samples"] == 9000
    assert metrics["optimizer_steps"] == 71
    assert metrics["last_update_samples"] == 40
    assert metrics["skipped_optimizer_steps"] == 0
    assert trainer.scheduler.last_epoch == 71
    assert all(counts["batches"] == 563 for counts in metrics["task_token_counts"].values())


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_accumulation_is_rejected(value):
    with pytest.raises(ValueError, match="grad_accum_steps"):
        Trainer(DeterministicModel(), grad_accum_steps=value, device="cpu")


def test_nonfinite_loss_does_not_update_parameters():
    trainer = Trainer(DeterministicModel(), device="cpu")
    original = deepcopy(trainer.model.state_dict())
    batch = deterministic_samples(1) * float("nan")
    with pytest.raises(RuntimeError, match="non-finite loss"):
        trainer.train_epoch([batch])
    assert trainer.optimizer_updates == 0
    for name, parameter in trainer.model.state_dict().items():
        torch.testing.assert_close(parameter, original[name])


class OverflowOnceScaler:
    def __init__(self):
        self.current_scale = 2.0
        self.calls = 0
        self.unscales = 0

    def is_enabled(self):
        return True

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        self.unscales += 1

    def get_scale(self):
        return self.current_scale

    def step(self, optimizer):
        if self.calls:
            optimizer.step()

    def update(self):
        if not self.calls:
            self.current_scale /= 2
        self.calls += 1


def test_amp_overflow_does_not_advance_scheduler():
    trainer = Trainer(DeterministicModel(), grad_accum_steps=2, device="cpu")
    trainer.scaler = OverflowOnceScaler()
    trainer.make_scheduler(total_steps=2)
    metrics = trainer.train_epoch(torch.split(deterministic_samples(4), 1))
    assert metrics["optimizer_steps"] == 1
    assert metrics["skipped_optimizer_steps"] == 1
    assert trainer.optimizer_updates == 1
    assert trainer.scheduler.last_epoch == 1
    assert trainer.scaler.unscales == 2


def random_values():
    return random.random(), float(np.random.normal()), torch.randn(5).tolist()


def test_checkpoint_restores_python_numpy_and_torch_rng(tmp_path):
    seed_all(9)
    np.random.normal()
    trainer = Trainer(UPAMAE(small_config()), device="cpu", grad_accum_steps=2)
    checkpoint = tmp_path / "model.pt"
    trainer.save_checkpoint(checkpoint, epoch=2)
    expected = random_values()
    seed_all(456)
    restored = Trainer(UPAMAE(small_config()), device="cpu", grad_accum_steps=2)
    assert restored.load_checkpoint(checkpoint, require_reproducible=True) == 2
    assert random_values() == expected
    payload = torch.load(checkpoint, weights_only=True)
    assert payload["grad_accum_steps"] == 2
    assert payload["scaler"] == {}


def test_isolated_validation_rng_restores_even_on_failure():
    seed_all(10)
    state = capture_rng_state()
    expected = random_values()
    restore_rng_state(state)
    with pytest.raises(RuntimeError):
        with isolated_rng(23):
            random_values()
            raise RuntimeError("validation failed")
    assert random_values() == expected


def test_resume_matches_uninterrupted_noisy_masked_training(tmp_path):
    seed_all(14)
    real = torch.randn(4, 8, 8, 2, 2)
    samples = torch.complex(real, torch.randn_like(real))
    batches = list(torch.split(samples, 2))

    def make_trainer():
        trainer = Trainer(UPAMAE(small_config()), task_schedule="sequential", grad_accum_steps=2,
                          device="cpu", precision="fp32")
        trainer.make_scheduler(total_steps=4, warmup_steps=1)
        return trainer

    continuous = make_trainer()
    for epoch in range(2):
        continuous.train_epoch(batches, epoch)
    path = tmp_path / "last.pt"
    continuous.save_checkpoint(path, epoch=2)
    expected_losses = [continuous.train_epoch(batches, epoch)["loss"] for epoch in range(2, 4)]
    resumed = make_trainer()
    assert resumed.load_checkpoint(path, require_reproducible=True) == 2
    actual_losses = [resumed.train_epoch(batches, epoch)["loss"] for epoch in range(2, 4)]
    assert actual_losses == expected_losses
    assert resumed.optimizer_updates == continuous.optimizer_updates == 4
    assert resumed.scheduler.state_dict() == continuous.scheduler.state_dict()
    for name, parameter in resumed.model.state_dict().items():
        torch.testing.assert_close(parameter, continuous.model.state_dict()[name], rtol=0, atol=0)


def test_resume_rejects_changed_accumulation_and_scheduler(tmp_path):
    trainer = Trainer(DeterministicModel(), grad_accum_steps=2, device="cpu")
    trainer.make_scheduler(total_steps=8)
    path = tmp_path / "model.pt"
    trainer.save_checkpoint(path, epoch=1)
    with pytest.raises(ValueError, match="grad_accum_steps"):
        Trainer(DeterministicModel(), device="cpu").load_checkpoint(path)
    changed = Trainer(DeterministicModel(), grad_accum_steps=2, device="cpu")
    changed.make_scheduler(total_steps=9)
    with pytest.raises(ValueError, match="scheduler_settings"):
        changed.load_checkpoint(path)


def test_failed_checkpoint_write_preserves_previous_file(tmp_path, monkeypatch):
    trainer = Trainer(DeterministicModel(), device="cpu")
    path = tmp_path / "last.pt"
    trainer.save_checkpoint(path, epoch=1)
    previous = path.read_bytes()

    def fail_save(payload, temporary):
        Path(temporary).write_bytes(b"incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="disk full"):
        trainer.save_checkpoint(path, epoch=2)
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]
