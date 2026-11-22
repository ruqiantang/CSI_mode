import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml

from wifo_upa.baseline import WiFoLikeBaseline, _patchify_wifo
from wifo_upa.config import ModelConfig
from wifo_upa.data import DATASET_SHAPES
from wifo_upa.geometry import flatten_token_patches, patchify_tf
from wifo_upa.model import UPAMAE
from wifo_upa.noise import add_batch_awgn
from wifo_upa.train import Trainer


def make_model(model_type="upa", snr_db=20.0):
    config = ModelConfig.from_dict(
        {
            "embed_dim": 16,
            "decoder_embed_dim": 16,
            "depth": 1,
            "decoder_depth": 1,
            "num_heads": 2,
            "decoder_num_heads": 2,
            "mlp_ratio": 1.0,
            "pe_mode": "control" if model_type == "baseline" else "4d",
            "use_upa_bias": model_type == "upa",
            "allow_spatial_mask": model_type == "upa",
            "spatial_types": ("antenna",),
            "noise_snr_db": snr_db,
        }
    )
    return WiFoLikeBaseline(config) if model_type == "baseline" else UPAMAE(config)


def make_batch():
    generator = torch.Generator().manual_seed(29)
    real = torch.randn(2, 8, 8, 2, 2, generator=generator)
    imag = torch.randn(2, 8, 8, 2, 2, generator=generator)
    return torch.complex(real, imag)


def test_awgn_matches_official_batch_power_formula():
    signal = torch.arange(48, dtype=torch.float64).reshape(2, 2, 3, 4)
    original = signal.clone()
    torch.manual_seed(19)
    expected = signal + torch.randn_like(signal) * (
        signal.square().mean() * 10 ** (-20 / 10)
    ).sqrt()
    torch.manual_seed(19)
    actual = add_batch_awgn(signal, 20.0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(signal, original, rtol=0, atol=0)
    assert actual.dtype == signal.dtype
    assert actual.device == signal.device


def test_awgn_has_20_db_snr_with_one_power_level_for_the_whole_batch():
    signal = torch.ones(2, 2, 128, 128)
    signal[1] *= 10
    torch.manual_seed(17)
    noise = add_batch_awgn(signal, 20.0) - signal
    signal_power = signal.square().mean()
    noise_power = noise.square().mean()
    observed_snr = 10 * torch.log10(signal_power / noise_power)
    assert observed_snr.item() == pytest.approx(20.0, abs=0.1)
    sample_noise_power = noise.square().mean(dim=(1, 2, 3))
    torch.testing.assert_close(
        sample_noise_power,
        (signal_power * 0.01).expand_as(sample_noise_power),
        rtol=0.025,
        atol=0,
    )


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_awgn_keeps_dtype_and_avoids_half_precision_power_overflow(dtype):
    signal = torch.full((2, 2, 128), 1000.0, dtype=dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        noisy = add_batch_awgn(signal, 20.0)
    assert noisy.dtype == dtype
    assert torch.isfinite(noisy).all()
    assert not torch.equal(signal, noisy)


def test_awgn_disabled_does_not_consume_rng_and_zero_signal_stays_zero():
    signal = torch.zeros(2, 2, 16)
    state = torch.random.get_rng_state()
    assert add_batch_awgn(signal, None) is signal
    assert torch.equal(torch.random.get_rng_state(), state)
    torch.testing.assert_close(add_batch_awgn(signal, 20.0), signal)


@pytest.mark.parametrize(
    "signal",
    [
        torch.ones(2, dtype=torch.int64),
        torch.ones(2, dtype=torch.complex64),
        torch.empty(0),
    ],
)
def test_awgn_rejects_non_real_or_empty_inputs(signal):
    with pytest.raises(ValueError, match="real floating-point"):
        add_batch_awgn(signal, 20.0)


@pytest.mark.parametrize(
    "snr_db", [float("nan"), float("inf"), -float("inf"), "20", True]
)
def test_noise_config_rejects_invalid_snr(snr_db):
    with pytest.raises(ValueError, match="noise_snr_db"):
        ModelConfig.from_dict({"noise_snr_db": snr_db})


@pytest.mark.parametrize("snr_db", [20.0, 0.0, -5.0, None])
def test_noise_config_roundtrip(snr_db):
    config = ModelConfig.from_dict({"noise_snr_db": snr_db})
    assert ModelConfig.from_dict(config.to_dict()).noise_snr_db == snr_db


@pytest.mark.parametrize(
    "model_type,task",
    [("baseline", task) for task in ("random", "temporal", "frequency")]
    + [("upa", task) for task in ("random", "temporal", "frequency", "spatial")],
)
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_models_noise_input_and_target_once_in_every_task(
    model_type, task, training, dtype
):
    model = make_model(model_type)
    model.train(training)
    batch = make_batch().to(dtype)
    original = batch.clone()
    components = torch.stack((batch.real, batch.imag), dim=1).float()
    torch.manual_seed(23)
    expected = add_batch_awgn(components, 20.0)
    received = []

    def capture_input(module, inputs):
        received.append(inputs[0].detach().clone())

    handle = model.embed.register_forward_pre_hook(capture_input)
    torch.manual_seed(23)
    with torch.set_grad_enabled(training):
        output = model(
            batch,
            mask_type=task,
            ratio=0.25 if task == "spatial" else 0.5,
        )
    handle.remove()
    assert len(received) == 1
    torch.testing.assert_close(received[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(
        output["target"], torch.complex(expected[:, 0], expected[:, 1])
    )
    torch.testing.assert_close(batch, original, rtol=0, atol=0)
    prediction = output["prediction"]
    prediction_components = torch.stack((prediction.real, prediction.imag), dim=1)
    if model_type == "baseline":
        target_patches = _patchify_wifo(expected, 4, 4)
        prediction_patches = _patchify_wifo(prediction_components, 4, 4)
    else:
        target_patches = flatten_token_patches(patchify_tf(expected, 4, 4))
        prediction_patches = flatten_token_patches(
            patchify_tf(prediction_components, 4, 4)
        )
    mask = output["mask"][0]
    expected_loss = (
        prediction_patches[:, mask] - target_patches[:, mask]
    ).square().mean()
    torch.testing.assert_close(output["loss"], expected_loss)
    if training:
        output["loss"].backward()
        assert torch.isfinite(model.embed.proj.weight.grad).all()


@pytest.mark.parametrize("model_type", ["baseline", "upa"])
def test_models_can_explicitly_disable_noise_for_legacy_runs(model_type):
    model = make_model(model_type, snr_db=None)
    batch = make_batch().to(torch.complex128)
    output = model(batch, mask_type="temporal", ratio=0.5)
    torch.testing.assert_close(output["target"], batch, rtol=0, atol=0)


@pytest.mark.parametrize("model_type", ["baseline", "upa"])
@pytest.mark.parametrize("evaluation", ["evaluate", "evaluate_task"])
def test_evaluation_uses_the_same_noisy_target_as_the_model(
    monkeypatch, model_type, evaluation
):
    model = make_model(model_type)
    original_forward = model.forward

    def reconstruct_target(*args, **kwargs):
        output = original_forward(*args, **kwargs)
        output["prediction"] = output["target"]
        return output

    monkeypatch.setattr(model, "forward", reconstruct_target)
    trainer = Trainer(model, device="cpu")
    if evaluation == "evaluate":
        metrics = trainer.evaluate([make_batch()])
    else:
        metrics = trainer.evaluate_task([make_batch()], "temporal")
    assert metrics["nmse"] == pytest.approx(0.0)
    assert metrics["nmse_full"] == pytest.approx(0.0)


@pytest.mark.parametrize("snr_db", [20.0, None])
def test_checkpoint_records_noise_and_rejects_protocol_switches(tmp_path, snr_db):
    trainer = Trainer(make_model(snr_db=snr_db), device="cpu")
    checkpoint = tmp_path / "model.pt"
    trainer.save_checkpoint(checkpoint, epoch=2)
    payload = torch.load(checkpoint, map_location="cpu")
    assert payload["noise_snr_db"] == snr_db
    restored = Trainer(make_model(snr_db=snr_db), device="cpu")
    assert restored.load_checkpoint(checkpoint) == 2
    mismatched_snr = None if snr_db is not None else 20.0
    mismatched = Trainer(make_model(snr_db=mismatched_snr), device="cpu")
    with pytest.raises(ValueError, match="noise_snr_db mismatch"):
        mismatched.load_checkpoint(checkpoint)


def test_legacy_checkpoint_requires_an_explicit_noise_free_config(tmp_path):
    trainer = Trainer(make_model(snr_db=None), device="cpu")
    checkpoint = tmp_path / "legacy.pt"
    trainer.save_checkpoint(checkpoint, epoch=1)
    payload = torch.load(checkpoint, map_location="cpu")
    del payload["noise_snr_db"]
    torch.save(payload, checkpoint)
    assert trainer.load_checkpoint(checkpoint) == 1
    noisy = Trainer(make_model(), device="cpu")
    with pytest.raises(ValueError, match="Legacy checkpoints"):
        noisy.load_checkpoint(checkpoint)


@pytest.fixture
def evaluation_script():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "evaluate_checkpoint.py"
    )
    spec = importlib.util.spec_from_file_location("evaluate_checkpoint", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("model_type", ["baseline", "upa"])
def test_checkpoint_evaluation_records_snr_and_replays_seed(
    tmp_path, monkeypatch, capsys, evaluation_script, model_type
):
    model = make_model(model_type)
    checkpoint = tmp_path / "model.pt"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(model.config.to_dict()), encoding="utf-8")
    Trainer(model, device="cpu").save_checkpoint(
        checkpoint, epoch=1, extra={"model_type": model_type}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_checkpoint.py",
            "--config", str(config_path),
            "--checkpoint", str(checkpoint),
            "--source", "synthetic",
            "--dataset", "D5",
            "--samples", "2",
            "--batch-size", "1",
            "--device", "cpu",
            "--seed", "23",
        ],
    )
    evaluation_script.main()
    first = json.loads(capsys.readouterr().out)
    evaluation_script.main()
    second = json.loads(capsys.readouterr().out)
    assert first["noise_snr_db"] == 20.0
    assert first["samples"] == 2
    assert first["batch_size"] == 1
    assert first["seed"] == 23
    for task in first["tasks"]:
        assert first["tasks"][task]["nmse"] == second["tasks"][task]["nmse"]
        assert first["tasks"][task]["nmse_full"] == second["tasks"][task]["nmse_full"]

    mismatched = model.config.to_dict()
    mismatched["noise_snr_db"] = None
    config_path.write_text(yaml.safe_dump(mismatched), encoding="utf-8")
    with pytest.raises(ValueError, match="noise_snr_db mismatch"):
        evaluation_script.main()


@pytest.mark.parametrize("model_type", ["baseline", "upa"])
def test_pretraining_checkpoint_keeps_20_db_protocol(
    tmp_path, monkeypatch, model_type
):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "pretrain.py"
    spec = importlib.util.spec_from_file_location("pretrain", script_path)
    assert spec is not None and spec.loader is not None
    pretrain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pretrain)
    config = make_model(model_type).config
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")
    shape = DATASET_SHAPES["D5"]
    storage = np.empty(
        (shape.K, shape.Nh * shape.Nv, shape.T, 2),
        dtype=[("real", "<f8"), ("imag", "<f8")],
    )
    storage["real"] = 1.0
    storage["imag"] = 0.25
    data_path = tmp_path / "X_train.mat"
    with h5py.File(data_path, "w") as handle:
        handle.create_dataset("X_train", data=storage)
    checkpoint = tmp_path / "model.pt"
    arguments = [
        "pretrain.py",
        "--config", str(config_path),
        "--model-type", model_type,
        "--data", f"D5={data_path}",
        "--epochs", "1",
        "--warmup-epochs", "0",
        "--batch-size", "1",
        "--device", "cpu",
        "--checkpoint", str(checkpoint),
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    pretrain.main()
    payload = torch.load(checkpoint, map_location="cpu")
    assert payload["epoch"] == 1
    assert payload["noise_snr_db"] == 20.0
    assert payload["extra"]["config"]["noise_snr_db"] == 20.0
    assert payload["extra"]["samples_per_dataset"] is None
    assert payload["optimizer"]["state"]
    assert payload["scheduler"]["last_epoch"] == 2
    config.noise_snr_db = None
    config_path.write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", arguments + ["--resume"])
    with pytest.raises(ValueError, match="noise_snr_db mismatch"):
        pretrain.main()
