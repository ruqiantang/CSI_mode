import importlib.util
import json
from pathlib import Path
import sys
import tarfile

import h5py
import numpy as np
import pytest
from scipy.io import savemat
import torch
import yaml

from wifo_upa.config import ModelConfig
from wifo_upa.data import DATASET_SHAPES, load_mat_csi
from wifo_upa.train import Trainer


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    modules = {}
    for name in ("prepare_d4", "d4_full_run", "pretrain", "evaluate_checkpoint"):
        spec = importlib.util.spec_from_file_location("readiness_" + name, ROOT / "scripts" / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
    return modules


def write_d4(path, samples=2, storage="v5", variable="X_val"):
    values = np.arange(samples * 16 * 32 * 32, dtype=np.float32).reshape(samples, 16, 32, 32)
    values = (values + 1j * (values + 1)).astype(np.complex64)
    path.parent.mkdir(parents=True, exist_ok=True)
    if storage == "v5":
        savemat(path, {variable: values}, do_compression=True)
    else:
        transposed = values.transpose(2, 3, 1, 0)
        if storage == "compound":
            compound = np.empty(transposed.shape, dtype=[("real", "<f8"), ("imag", "<f8")])
            compound["real"], compound["imag"] = transposed.real, transposed.imag
            transposed = compound
            values = values.astype(np.complex128)
        with h5py.File(path, "w") as handle:
            handle.create_dataset(variable, data=transposed)
    return values


@pytest.mark.parametrize("storage", ["v5", "hdf5", "compound"])
def test_d4_preparation_is_lossless_and_repeatable(tmp_path, scripts, storage):
    preparation = scripts["prepare_d4"]
    source, destination = tmp_path / "raw.mat", tmp_path / "prepared.mat"
    values = write_d4(source, storage=storage)
    original_bytes = source.read_bytes()
    record = preparation.prepare_split(source, destination, expected_samples=2)
    actual = load_mat_csi(destination, (4, 8))
    torch.testing.assert_close(actual, torch.from_numpy(values.reshape(2, 16, 32, 4, 8)), rtol=0, atol=0)
    assert record["raw"]["checked_samples"] == 2
    assert record["prepared"]["checked_samples"] == 2
    assert len(record["prepared"]["sha256"]) == 64
    previous_modified = destination.stat().st_mtime_ns
    assert preparation.prepare_split(source, destination, 2) == record
    assert destination.stat().st_mtime_ns == previous_modified
    assert source.read_bytes() == original_bytes


def test_preparation_rejects_partial_data_and_preserves_raw(tmp_path, scripts):
    preparation = scripts["prepare_d4"]
    source, destination = tmp_path / "raw.mat", tmp_path / "prepared.mat"
    write_d4(source)
    with pytest.raises(ValueError, match="expected 9000"):
        preparation.prepare_split(source, destination, 9000)
    assert not destination.exists()
    with pytest.raises(ValueError, match="preserve the raw"):
        preparation.prepare_split(source, source, 2)


def test_preparation_refuses_mismatching_existing_output(tmp_path, scripts):
    preparation = scripts["prepare_d4"]
    source, destination = tmp_path / "raw.mat", tmp_path / "prepared.mat"
    write_d4(source)
    preparation.prepare_split(source, destination, 2)
    with h5py.File(destination, "r+") as handle:
        handle["CSI"][0, 0, 0, 0] = 123j
    tampered = destination.read_bytes()
    with pytest.raises(ValueError, match="differs from raw sample"):
        preparation.prepare_split(source, destination, 2)
    assert destination.read_bytes() == tampered


def test_preparation_does_not_publish_zero_power_data(tmp_path, scripts):
    source, destination = tmp_path / "raw.mat", tmp_path / "prepared.mat"
    savemat(source, {"X_train": np.zeros((1, 16, 32, 32), dtype=np.complex64)})
    with pytest.raises(ValueError, match="all-zero"):
        scripts["prepare_d4"].prepare_split(source, destination, 1)
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == [source]


def test_manifest_split_roles_and_checksum_guard(tmp_path, scripts, monkeypatch):
    preparation, launcher = scripts["prepare_d4"], scripts["d4_full_run"]
    splits = {"X_train.mat": ("training", 3), "X_test.mat": ("validation", 2), "X_val.mat": ("inference", 4)}
    monkeypatch.setattr(preparation, "FORMAL_SPLITS", splits)
    monkeypatch.setattr(launcher, "FORMAL_SPLITS", splits)
    for filename, (_, count) in splits.items():
        write_d4(tmp_path / "raw" / "D4" / filename, samples=count)
    manifest = preparation.prepare_d4(tmp_path / "raw", tmp_path / "prepared")
    args = launcher.parse_args(["--data-root", str(tmp_path)])
    paths = launcher.verify_manifest(args)
    assert paths["validation"].name == "X_test.mat"
    assert paths["inference"].name == "X_val.mat"
    assert manifest["splits"]["training"]["prepared"]["samples"] == 3
    with h5py.File(paths["validation"], "r+") as handle:
        handle["CSI"][0, 0, 0, 0] = 17j
    with pytest.raises(ValueError, match="data changed"):
        launcher.verify_manifest(args)


def test_d4_default_only_prints_a_full_protocol_plan(tmp_path, scripts, capsys):
    launcher = scripts["d4_full_run"]
    data_root, run_dir = tmp_path / "data", tmp_path / "run"
    launcher.main(["--data-root", str(data_root), "--run-dir", str(run_dir)])
    plan = json.loads(capsys.readouterr().out)
    assert plan["stage"] == "plan_only_no_download_no_training"
    assert plan["protocol"]["epochs"] == 200
    assert plan["protocol"]["samples"] == {"training": 9000, "validation": 1000, "inference": 2000}
    assert plan["protocol"]["noise_snr_db"] == 20
    assert plan["micro_batch"] == 128
    assert plan["grad_accum_steps"] == 1
    assert plan["updates_per_epoch"] == 71
    assert plan["last_update_samples"] == 40
    command = plan["training_command_after_successful_benchmark"]
    assert "full_base_geometry.yaml" in command
    assert "--grad-accum-steps 1" in command
    assert "--samples-per-dataset" not in command
    assert "--val-data D4=" + str(data_root / "prepared" / "D4" / "X_test.mat") in command
    assert "X_val.mat" not in command
    assert "--samples " not in plan["evaluation_command_after_epoch_200"]
    assert not data_root.exists() and not run_dir.exists()


def test_smaller_batch_accumulation_is_an_explicit_fallback(scripts):
    args = scripts["d4_full_run"].parse_args(["--micro-batch", "16"])
    assert args.micro_batch == 16
    assert args.grad_accum_steps == 8


@pytest.mark.parametrize("arguments", [["--micro-batch", "3"], ["--micro-batch", "0"], ["--eval-batch-size", "129"]])
def test_d4_rejects_invalid_batches(scripts, arguments):
    with pytest.raises(SystemExit):
        scripts["d4_full_run"].parse_args(arguments)


def test_d4_rejects_cpu_production_and_small_model(scripts, monkeypatch):
    launcher = scripts["d4_full_run"]
    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        launcher.main(["--stage", "benchmark", "--device", "cpu"])
    monkeypatch.setattr(launcher, "MODEL_CONFIG", ROOT / "configs" / "full.yaml")
    with pytest.raises(ValueError, match="Full Base config changed"):
        launcher.full_config()


def test_d4_requires_a_matching_successful_preflight(tmp_path, scripts):
    launcher = scripts["d4_full_run"]
    args = launcher.parse_args(["--run-dir", str(tmp_path)])
    contract = {"micro_batch": 16}
    receipt = tmp_path / "preflight.json"
    receipt.write_text(json.dumps({"ok": True, "contract": contract}))
    assert launcher.require_preflight(args, contract)["ok"]
    with pytest.raises(ValueError, match="matching CUDA benchmark"):
        launcher.require_preflight(args, {"micro_batch": 32})
    receipt.write_text(json.dumps({"ok": False, "contract": contract}))
    with pytest.raises(ValueError):
        launcher.require_preflight(args, contract)


def test_final_inference_requires_200_full_epochs_and_validation_selected_best(tmp_path, scripts):
    launcher = scripts["d4_full_run"]
    args = launcher.parse_args(["--run-dir", str(tmp_path)])
    contract = {"protocol": "test"}
    last = {"epoch": 20, "extra": {"run_metadata": contract, "history": []}}
    torch.save(last, tmp_path / "last.pt")
    with pytest.raises(ValueError, match="all 200"):
        launcher.require_complete_training(args, contract)
    last["epoch"] = 200
    last["extra"].update({"best_epoch": 143, "best_score": 0.4})
    last["extra"]["history"] = [
        {"epoch": epoch, "train": {"samples": 9000, "optimizer_steps": 71},
         "validation": {"D4": {task: {"samples": 1000} for task in launcher.DEFAULT_RATIOS}}}
        for epoch in range(1, 201)
    ]
    torch.save(last, tmp_path / "last.pt")
    torch.save({"epoch": 143, "extra": {"run_metadata": contract, "best_score": 0.4}}, tmp_path / "best.pt")
    assert launcher.require_complete_training(args, contract) == {"epoch": 200, "best_epoch": 143}
    last["extra"]["history"][57]["train"]["samples"] = 8960
    torch.save(last, tmp_path / "last.pt")
    with pytest.raises(ValueError, match="epoch 58"):
        launcher.require_complete_training(args, contract)


def test_source_snapshot_does_not_include_secrets(tmp_path, scripts, monkeypatch):
    launcher = scripts["d4_full_run"]
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "model.py").write_text("model = 1\n")
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    (tmp_path / "requirements.txt").write_text("torch\n")
    (tmp_path / ".env").write_text("PASSWORD=private\n")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    args = launcher.parse_args(["--run-dir", str(tmp_path / "run")])
    launcher.snapshot_source(args)
    with tarfile.open(args.run_dir / "source.tar.gz") as archive:
        assert set(archive.getnames()) == {"src/model.py", "pyproject.toml", "requirements.txt"}


def write_tiny_training_data(path, samples):
    shape = DATASET_SHAPES["D5"]
    generator = np.random.default_rng(4)
    sizes = (shape.K, shape.Nh * shape.Nv, shape.T, samples)
    values = (generator.normal(size=sizes) + 1j * generator.normal(size=sizes)).astype(np.complex64)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("CSI", data=values)


def write_tiny_config(path):
    config = ModelConfig.from_dict({
        "embed_dim": 8, "decoder_embed_dim": 8, "depth": 1, "decoder_depth": 1,
        "num_heads": 2, "decoder_num_heads": 2, "mlp_ratio": 1.0, "spatial_types": ("antenna",),
    })
    path.write_text(yaml.safe_dump(config.to_dict()))


def test_full_pipeline_cpu_validation_best_and_exact_epoch_resume(tmp_path, scripts, monkeypatch):
    pretrain = scripts["pretrain"]
    config, training, validation = tmp_path / "config.yaml", tmp_path / "train.mat", tmp_path / "val.mat"
    write_tiny_config(config)
    write_tiny_training_data(training, 5)
    write_tiny_training_data(validation, 3)
    arguments = [
        "pretrain.py", "--config", str(config), "--data", f"D5={training}", "--val-data", f"D5={validation}",
        "--epochs", "3", "--warmup-epochs", "1", "--batch-size", "2", "--grad-accum-steps", "2",
        "--eval-batch-size", "2", "--device", "cpu", "--precision", "fp32",
    ]
    continuous = tmp_path / "continuous.pt"
    monkeypatch.setattr(sys, "argv", arguments + ["--checkpoint", str(continuous)])
    pretrain.main()
    interrupted = tmp_path / "interrupted.pt"
    train_epoch = Trainer.train_epoch

    def interrupt_epoch(self, loader, epoch=0):
        if epoch == 1:
            raise RuntimeError("simulated disconnect")
        return train_epoch(self, loader, epoch)

    monkeypatch.setattr(Trainer, "train_epoch", interrupt_epoch)
    monkeypatch.setattr(sys, "argv", arguments + ["--checkpoint", str(interrupted)])
    with pytest.raises(RuntimeError, match="simulated disconnect"):
        pretrain.main()
    assert torch.load(interrupted, weights_only=True)["epoch"] == 1
    interrupted.with_suffix(".history.json").write_text("invalid interrupted history")
    monkeypatch.setattr(Trainer, "train_epoch", train_epoch)
    monkeypatch.setattr(sys, "argv", arguments + ["--checkpoint", str(interrupted), "--resume"])
    pretrain.main()
    expected = torch.load(continuous, weights_only=True)
    actual = torch.load(interrupted, weights_only=True)
    assert actual["optimizer_updates"] == expected["optimizer_updates"] == 6
    assert actual["scheduler"]["last_epoch"] == 6
    assert actual["scheduler_settings"] == {"total_steps": 6, "warmup_steps": 2}
    assert actual["extra"]["best_epoch"] == expected["extra"]["best_epoch"]
    assert actual["extra"]["best_score"] == expected["extra"]["best_score"]
    assert len(actual["extra"]["history"]) == 3
    for record in actual["extra"]["history"]:
        assert record["train"]["samples"] == 5
        assert all(result["samples"] == 3 for result in record["validation"]["D5"].values())
    for name, parameter in actual["model"].items():
        torch.testing.assert_close(parameter, expected["model"][name], rtol=0, atol=0)
    assert interrupted.with_name("interrupted.best.pt").is_file()
    assert len(json.loads(interrupted.with_suffix(".history.json").read_text())) == 3
    changed = ["4" if value == "3" else value for value in arguments]
    monkeypatch.setattr(sys, "argv", changed + ["--checkpoint", str(interrupted), "--resume"])
    with pytest.raises(ValueError, match="scheduler_settings"):
        pretrain.main()


def test_train_and_validation_must_not_share_a_file(tmp_path, scripts):
    with pytest.raises(ValueError, match="disjoint"):
        scripts["pretrain"].validate_data_specs([("D4", tmp_path / "same.mat")], [("D4", tmp_path / "same.mat")])


def test_mat_evaluation_defaults_to_all_samples_not_eight(tmp_path, scripts, monkeypatch, capsys):
    pretrain, evaluate = scripts["pretrain"], scripts["evaluate_checkpoint"]
    config, data, checkpoint = tmp_path / "config.yaml", tmp_path / "data.mat", tmp_path / "last.pt"
    write_tiny_config(config)
    write_tiny_training_data(data, 9)
    monkeypatch.setattr(sys, "argv", [
        "pretrain.py", "--config", str(config), "--data", f"D5={data}", "--epochs", "1",
        "--warmup-epochs", "0", "--batch-size", "2", "--samples-per-dataset", "1",
        "--device", "cpu", "--checkpoint", str(checkpoint),
    ])
    pretrain.main()
    capsys.readouterr()
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_checkpoint.py", "--config", str(config), "--checkpoint", str(checkpoint),
        "--dataset", "D5", "--mat-path", str(data), "--batch-size", "2", "--device", "cpu", "--output", str(output),
    ])
    evaluate.main()
    result = json.loads(capsys.readouterr().out)
    assert result["samples"] == 9
    assert all(metrics["samples"] == 9 and metrics["batches"] == 5 for metrics in result["tasks"].values())
    assert json.loads(output.read_text()) == result
