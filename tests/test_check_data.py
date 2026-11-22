import hashlib
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.io import savemat


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check_data.py"
SCRIPT_SPEC = importlib.util.spec_from_file_location("check_data", SCRIPT_PATH)
assert SCRIPT_SPEC is not None and SCRIPT_SPEC.loader is not None
check_data = importlib.util.module_from_spec(SCRIPT_SPEC)
SCRIPT_SPEC.loader.exec_module(check_data)


def write_mat(
    path: Path,
    samples: int = 3,
    variable: str = "X_train",
    axes: tuple = (64, 4, 24),
    dtype: str = "complex128",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            variable,
            shape=(*axes, samples),
            chunks=(*axes, 1),
            dtype=dtype,
        )
    return path


def test_inspect_mat_reports_metadata_and_hash(tmp_path: Path) -> None:
    path = write_mat(tmp_path / "X_train.mat")
    record = check_data.inspect_mat(path, "D5", expected_samples=3, sha256=True)
    assert record["storage_shape"] == [64, 4, 24, 3]
    assert record["samples"] == 3
    assert record["checked_samples"] == 2
    assert record["estimated_preload_bytes"] == 64 * 4 * 24 * 3 * 16
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_inspect_mat_accepts_matlab_compound_complex(tmp_path: Path) -> None:
    path = tmp_path / "X_train.mat"
    compound_dtype = np.dtype([("real", "<f8"), ("imag", "<f8")])
    write_mat(path, dtype=compound_dtype)
    assert check_data.inspect_mat(path, "D5")["samples"] == 3


def test_inspect_mat_rejects_swapped_split_counts(tmp_path: Path) -> None:
    path = write_mat(tmp_path / "X_val.mat", samples=1000, variable="X_val")
    with pytest.raises(ValueError, match="expected 2000 samples, found 1000"):
        check_data.inspect_mat(path, "D5", expected_samples=2000)


@pytest.mark.parametrize("axes", [(32, 4, 24), (64, 8, 24), (64, 4, 16)])
def test_inspect_mat_rejects_wrong_axes(tmp_path: Path, axes: tuple) -> None:
    path = write_mat(tmp_path / "X_train.mat", axes=axes)
    with pytest.raises(ValueError, match="expected \\[K,N,T\\]"):
        check_data.inspect_mat(path, "D5")


def test_inspect_mat_rejects_real_data(tmp_path: Path) -> None:
    path = write_mat(tmp_path / "X_train.mat", dtype="float64")
    with pytest.raises(ValueError, match="expected complex CSI"):
        check_data.inspect_mat(path, "D5")


def test_inspect_mat_rejects_ambiguous_variables(tmp_path: Path) -> None:
    path = write_mat(tmp_path / "X_train.mat")
    with h5py.File(path, "a") as handle:
        handle.create_dataset("another", data=[1])
    with pytest.raises(ValueError, match="expected one data variable"):
        check_data.inspect_mat(path, "D5")


def test_scan_all_detects_nonfinite_middle_sample(tmp_path: Path) -> None:
    path = write_mat(tmp_path / "X_train.mat")
    with h5py.File(path, "a") as handle:
        handle["X_train"][0, 0, 0, 1] = complex(float("nan"), 0)
    assert check_data.inspect_mat(path, "D5")["checked_samples"] == 2
    with pytest.raises(ValueError, match="sample 1 contains invalid"):
        check_data.inspect_mat(path, "D5", scan_all=True)


def test_formal_manifest_counts_train_plus_validation(tmp_path: Path) -> None:
    for filename, variable, samples in (
        ("X_train.mat", "X_train", 9000),
        ("X_test.mat", "X_val", 1000),
        ("X_val.mat", "X_test", 2000),
    ):
        write_mat(tmp_path / "D5" / filename, samples=samples, variable=variable)
    output = tmp_path / "manifest.json"
    status = check_data.main([
        "--data-root", str(tmp_path), "--datasets", "D5", "--output", str(output)
    ])
    report = json.loads(output.read_text())
    assert status == 0
    assert report["ok"] is True
    assert report["pretraining_samples"] == 10000
    assert report["estimated_pretraining_ram_bytes"] == 64 * 4 * 24 * 10000 * 16
    assert [record["role"] for record in report["files"]] == [
        "training", "validation", "inference"
    ]


def test_missing_files_return_failure_and_report(tmp_path: Path) -> None:
    output = tmp_path / "manifest.json"
    status = check_data.main([
        "--data-root", str(tmp_path), "--datasets", "D5", "--output", str(output)
    ])
    report = json.loads(output.read_text())
    assert status == 1
    assert report["ok"] is False
    assert len(report["errors"]) == 3


def test_pretraining_rejects_held_out_dataset(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        check_data.parse_args(["--data-root", str(tmp_path), "--datasets", "D17"])


def test_public_layout_does_not_assume_paper_sample_count(tmp_path: Path) -> None:
    write_mat(tmp_path / "D5" / "X_test.mat", samples=1000, variable="X_val")
    args = ["--data-root", str(tmp_path), "--layout", "public-test", "--datasets", "D5"]
    assert check_data.main(args) == 0
    assert check_data.main(args + ["--expected-public-samples", "2000"]) == 1


def test_default_dataset_sets_are_separated(tmp_path: Path) -> None:
    args = ["--data-root", str(tmp_path)]
    assert check_data.parse_args(args).datasets == [f"D{index}" for index in range(1, 17)]
    assert check_data.parse_args(args + ["--layout", "public-test"]).datasets == ["D17", "D18"]


def test_public_matlab_v5_file_is_supported(tmp_path: Path) -> None:
    path = tmp_path / "D17" / "X_test.mat"
    path.parent.mkdir()
    values = np.ones((3, 16, 32, 32), dtype=np.complex128) * (1 + 2j)
    savemat(path, {"X_test": values}, do_compression=True)
    record = check_data.inspect_mat(path, "D17", expected_samples=3, scan_all=True)
    assert record["format"] == "matlab-v5"
    assert record["storage_axes"] == ["B", "T", "K", "N"]
    assert record["storage_shape"] == [3, 16, 32, 32]
    assert record["checked_samples"] == 3
    assert check_data.main([
        "--data-root", str(tmp_path), "--layout", "public-test", "--datasets", "D17"
    ]) == 0


def test_pretraining_rejects_matlab_v5_even_with_valid_shape(tmp_path: Path) -> None:
    path = tmp_path / "X_train.mat"
    values = np.ones((3, 24, 64, 4), dtype=np.complex128)
    savemat(path, {"X_train": values})
    with pytest.raises(ValueError, match="pretraining loader requires"):
        check_data.inspect_mat(path, "D5", require_hdf5=True)


def test_matlab_v5_rejects_wrong_shape_and_real_values(tmp_path: Path) -> None:
    path = tmp_path / "X_test.mat"
    savemat(path, {"X_test": np.ones((3, 16, 32, 32), dtype=np.complex128)})
    with pytest.raises(ValueError, match="expected \\[B,T,K,N\\]"):
        check_data.inspect_mat(path, "D5")
    savemat(path, {"X_test": np.ones((3, 16, 32, 32))})
    with pytest.raises(ValueError, match="expected complex CSI"):
        check_data.inspect_mat(path, "D17")


def test_error_page_returns_failure_instead_of_a_traceback(tmp_path: Path) -> None:
    path = tmp_path / "D17" / "X_test.mat"
    path.parent.mkdir()
    path.write_bytes(b"<html>expired download link</html>")
    assert check_data.main([
        "--data-root", str(tmp_path), "--layout", "public-test", "--datasets", "D17"
    ]) == 1


def test_truncated_compressed_matlab_v5_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "X_test.mat"
    values = np.ones((3, 16, 32, 32), dtype=np.complex128)
    savemat(path, {"X_test": values}, do_compression=True)
    path.write_bytes(path.read_bytes()[:150])
    with pytest.raises((ValueError, OSError)):
        check_data.inspect_mat(path, "D17")
