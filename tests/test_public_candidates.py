"""Guard the experiment's data identity and ambiguous antenna/frequency axes."""
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from wifo_upa.data import LazyMatCSIDataset
from wifo_upa.public_candidates import checked_file, pack_candidate, unpack_candidate
from wifo_upa.official_comparison import file_sha256

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("candidate_eval", ROOT / "scripts/evaluate_d4_public_candidate.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_matlab_batch_preserves_distinct_antenna_and_frequency_axes(tmp_path):
    # Both axes have length 32; give each a distinct signature to catch a silent transpose.
    time = np.arange(16)[None, :, None, None]
    antenna = np.arange(32)[None, None, :, None]
    frequency = np.arange(32)[None, None, None, :]
    sample = np.arange(2)[:, None, None, None]
    channel = (sample * 10000 + time * 100 + antenna + 1j * frequency).astype(np.complex64)
    path = tmp_path / "D4.mat"
    with h5py.File(path, "w") as f:
        f.create_dataset("H", data=channel.transpose(3, 2, 1, 0))
    dataset = LazyMatCSIDataset([path], [(4, 8)])
    actual = runner.read_batch(dataset, 0, 2)
    expected = torch.from_numpy(np.stack((channel.real, channel.imag), axis=1))
    assert torch.equal(actual, expected)
    assert torch.equal(unpack_candidate(pack_candidate(actual), tuple(actual.shape)), expected)


def test_validation_fixture_cannot_be_used_as_full_test():
    cfg = json.loads((ROOT / "configs/d4_public_candidates.json").read_text())
    with pytest.raises(ValueError, match="mismatched pinned file"):
        runner.open_dataset(ROOT / "data/d4-comparison/validation-smoke.npz", "full", cfg)


def test_corrupted_asset_is_rejected(tmp_path):
    asset = tmp_path / "checkpoint.pth"
    asset.write_bytes(b"original-asset")
    expected = file_sha256(asset)
    asset.write_bytes(b"corrupted-asset")
    with pytest.raises(ValueError, match="mismatched pinned file"):
        checked_file(asset, expected)


def test_frozen_smoke_fixture_preserves_audited_inputs_and_rejects_wrong_samples():
    cfg = json.loads((ROOT / "configs/d4_public_candidates.json").read_text())
    directory = ROOT / "data/d4-comparison"
    clean = runner.open_dataset(directory / "validation-smoke.npz", "smoke", cfg)
    fixture = runner.open_smoke_fixtures(directory / cfg["validation_fixture_filename"], cfg, clean)
    assert fixture["clean"].shape == (8, 2, 16, 32, 32)
    with pytest.raises(ValueError, match="does not match the clean samples"):
        runner.open_smoke_fixtures(directory / cfg["validation_fixture_filename"], cfg, clean.flip(0))
