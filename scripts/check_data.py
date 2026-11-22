"""Validate WiFo MATLAB files one file at a time without using a GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zlib

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError

from wifo_upa.data import DATASET_SHAPES, _normalise_complex_array


PRETRAIN_DATASETS = tuple(f"D{index}" for index in range(1, 17))
FORMAL_SPLITS = {
    "X_train.mat": ("training", 9000),
    "X_test.mat": ("validation", 1000),
    "X_val.mat": ("inference", 2000),
}


def inspect_hdf5(
    path: Path,
    dataset_name: str,
    expected_samples: int | None = None,
    scan_all: bool = False,
) -> dict:
    shape = DATASET_SHAPES[dataset_name]
    expected_axes = (shape.K, shape.Nh * shape.Nv, shape.T)
    with h5py.File(path, "r") as handle:
        variables = list(handle.keys())
        if len(variables) != 1:
            raise ValueError(f"expected one data variable, found {variables}")
        values = handle[variables[0]]
        if not isinstance(values, h5py.Dataset) or values.ndim != 4:
            raise ValueError("expected an HDF5 dataset with axes [K,N,T,B]")
        if values.shape[:3] != expected_axes:
            raise ValueError(
                f"expected [K,N,T]={expected_axes}, got {values.shape[:3]}"
            )
        samples = int(values.shape[3])
        if samples <= 0:
            raise ValueError("dataset contains no samples")
        if expected_samples is not None and samples != expected_samples:
            raise ValueError(f"expected {expected_samples} samples, found {samples}")
        if values.dtype.kind != "c" and values.dtype.names != ("real", "imag"):
            raise ValueError(f"expected complex CSI, found dtype {values.dtype}")
        indices = range(samples) if scan_all else sorted({0, samples - 1})
        for sample_index in indices:
            sample = _normalise_complex_array(np.asarray(values[..., sample_index]))
            if not np.iscomplexobj(sample) or not np.isfinite(sample).all():
                raise ValueError(f"sample {sample_index} contains invalid complex CSI")
        element_bytes = 16 if values.dtype.names else values.dtype.itemsize
        result = {
            "path": str(path.resolve()),
            "dataset": dataset_name,
            "format": "matlab-v7.3",
            "variable": variables[0],
            "storage_shape": list(values.shape),
            "storage_axes": ["K", "N", "T", "B"],
            "dtype": str(values.dtype),
            "samples": samples,
            "checked_samples": len(indices),
            "file_bytes": path.stat().st_size,
            "estimated_preload_bytes": int(values.size * element_bytes),
        }
    return result


def inspect_v5(
    path: Path,
    dataset_name: str,
    expected_samples: int | None = None,
    scan_all: bool = False,
) -> dict:
    with path.open("rb") as stream:
        if not stream.read(128).startswith(b"MATLAB 5.0 MAT-file"):
            raise ValueError("expected a MATLAB v5 or v7.3 file, not an error page or partial file")
    try:
        raw = loadmat(path)
    except (MatReadError, zlib.error, IndexError) as exc:
        raise ValueError("invalid or truncated MATLAB v5 file") from exc
    variables = [name for name in raw if not name.startswith("__")]
    if len(variables) != 1:
        raise ValueError(f"expected one data variable, found {variables}")
    values = np.asarray(raw[variables[0]])
    shape = DATASET_SHAPES[dataset_name]
    expected_axes = (shape.T, shape.K, shape.Nh * shape.Nv)
    if values.ndim != 4 or values.shape[1:] != expected_axes:
        raise ValueError(f"expected [B,T,K,N] with [T,K,N]={expected_axes}, got {values.shape}")
    samples = int(values.shape[0])
    if samples <= 0:
        raise ValueError("dataset contains no samples")
    if expected_samples is not None and samples != expected_samples:
        raise ValueError(f"expected {expected_samples} samples, found {samples}")
    if not np.iscomplexobj(values):
        raise ValueError(f"expected complex CSI, found dtype {values.dtype}")
    indices = range(samples) if scan_all else sorted({0, samples - 1})
    for sample_index in indices:
        if not np.isfinite(values[sample_index]).all():
            raise ValueError(f"sample {sample_index} contains invalid complex CSI")
    return {
        "path": str(path.resolve()),
        "dataset": dataset_name,
        "format": "matlab-v5",
        "variable": variables[0],
        "storage_shape": list(values.shape),
        "storage_axes": ["B", "T", "K", "N"],
        "dtype": str(values.dtype),
        "samples": samples,
        "checked_samples": len(indices),
        "file_bytes": path.stat().st_size,
        "estimated_preload_bytes": int(values.nbytes),
    }


def inspect_mat(
    path: Path,
    dataset_name: str,
    expected_samples: int | None = None,
    scan_all: bool = False,
    sha256: bool = False,
    require_hdf5: bool = False,
) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    is_hdf5 = h5py.is_hdf5(path)
    if require_hdf5 and not is_hdf5:
        raise ValueError("the pretraining loader requires MATLAB v7.3/HDF5 files")
    inspector = inspect_hdf5 if is_hdf5 else inspect_v5
    result = inspector(path, dataset_name, expected_samples, scan_all)
    if sha256:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result["sha256"] = digest.hexdigest()
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--layout", choices=("pretraining", "public-test"), default="pretraining"
    )
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASET_SHAPES))
    parser.add_argument("--expected-public-samples", type=int, default=None)
    parser.add_argument("--scan-all", action="store_true")
    parser.add_argument("--sha256", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.datasets is None:
        args.datasets = list(PRETRAIN_DATASETS) if args.layout == "pretraining" else ["D17", "D18"]
    args.datasets = list(dict.fromkeys(args.datasets))
    if args.layout == "pretraining" and any(
        name not in PRETRAIN_DATASETS for name in args.datasets
    ):
        parser.error("pretraining layout only permits D1-D16; keep D17/D18 held out")
    if args.expected_public_samples is not None:
        if args.layout != "public-test" or args.expected_public_samples <= 0:
            parser.error("--expected-public-samples requires public-test and a positive count")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    splits = FORMAL_SPLITS if args.layout == "pretraining" else {
        "X_test.mat": ("public-test", args.expected_public_samples)
    }
    files = []
    errors = []
    for dataset_name in args.datasets:
        for filename, (role, expected_samples) in splits.items():
            path = args.data_root / dataset_name / filename
            try:
                record = inspect_mat(
                    path,
                    dataset_name,
                    expected_samples=expected_samples,
                    scan_all=args.scan_all,
                    sha256=args.sha256,
                    require_hdf5=args.layout == "pretraining",
                )
                record["role"] = role
                files.append(record)
                print(
                    f"OK {dataset_name}/{filename}: role={role} "
                    f"format={record['format']} variable={record['variable']} "
                    f"samples={record['samples']} "
                    f"checked={record['checked_samples']}"
                )
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                errors.append({"path": str(path), "error": str(exc)})
                print(f"ERROR {dataset_name}/{filename}: {exc}")
    report = {
        "ok": not errors,
        "layout": args.layout,
        "scan_all": args.scan_all,
        "files": files,
        "errors": errors,
        "pretraining_samples": sum(
            record["samples"] for record in files
            if record["role"] in ("training", "validation")
        ),
        "estimated_pretraining_ram_bytes": sum(
            record["estimated_preload_bytes"] for record in files
            if record["role"] in ("training", "validation")
        ),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Checked {len(files)} files; {len(errors)} errors.")
    if not args.scan_all:
        print("Only first/last samples were checked; use --scan-all for a full finite-value scan.")
    if args.layout == "public-test":
        print("File checks do not certify the paper's inference split or sample-count protocol.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
