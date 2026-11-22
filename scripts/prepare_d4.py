"""Validate all D4 splits and stage lossless HDF5 files for the lazy loader."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import shutil

import h5py
import numpy as np
from scipy.io import loadmat

from check_data import FORMAL_SPLITS, inspect_mat
from wifo_upa.data import DATASET_SHAPES, _normalise_complex_array
from wifo_upa.runtime import atomic_path, save_json


def prepare_split(source: Path, destination: Path, expected_samples: int) -> dict:
    if source.resolve() == destination.resolve():
        raise ValueError("raw and prepared paths must be different; preserve the raw files")
    source_report = inspect_mat(source, "D4", expected_samples, scan_all=True, sha256=True)
    source_is_hdf5 = h5py.is_hdf5(source)
    values = None if source_is_hdf5 else loadmat(
        source, variable_names=[source_report["variable"]]
    )[source_report["variable"]]
    existed = destination.exists()
    context = nullcontext(destination) if existed else atomic_path(destination)
    with context as staged:
        if not existed:
            if source_is_hdf5:
                shutil.copyfile(source, staged)
            else:
                shape = DATASET_SHAPES["D4"]
                storage_shape = (shape.K, shape.Nh * shape.Nv, shape.T, expected_samples)
                with h5py.File(staged, "w") as handle:
                    dataset = handle.create_dataset(
                        "CSI", shape=storage_shape, dtype=values.dtype,
                        chunks=storage_shape[:3] + (1,),
                    )
                    for sample_index in range(expected_samples):
                        dataset[..., sample_index] = values[sample_index].transpose(1, 2, 0)
        prepared_report = inspect_mat(
            staged, "D4", expected_samples, scan_all=True, sha256=True, require_hdf5=True
        )
        if prepared_report["dtype"] != source_report["dtype"]:
            raise ValueError("prepared file dtype differs from raw data")
        raw_context = h5py.File(source, "r") if source_is_hdf5 else nullcontext(None)
        with h5py.File(staged, "r") as prepared, raw_context as raw:
            for sample_index in range(expected_samples):
                original = (
                    np.asarray(raw[source_report["variable"]][..., sample_index])
                    if source_is_hdf5 else values[sample_index].transpose(1, 2, 0)
                )
                original = _normalise_complex_array(original)
                actual = _normalise_complex_array(
                    np.asarray(prepared[prepared_report["variable"]][..., sample_index])
                )
                if not np.any(original):
                    raise ValueError(f"all-zero target at sample {sample_index}")
                if not np.array_equal(original, actual):
                    raise ValueError(
                        f"prepared file differs from raw sample {sample_index}; use a new output directory"
                    )
    prepared_report["path"] = str(destination.resolve())
    return {"raw": source_report, "prepared": prepared_report}


def prepare_d4(raw_root: Path, output_root: Path) -> dict:
    splits = {}
    for filename, (role, expected_samples) in FORMAL_SPLITS.items():
        print(f"Checking D4/{filename}: {role}, {expected_samples} samples", flush=True)
        splits[role] = prepare_split(
            raw_root / "D4" / filename, output_root / "D4" / filename, expected_samples
        )
    manifest = {
        "version": 1,
        "dataset": "D4",
        "sample_shape": [16, 32, 4, 8],
        "transform": "lossless_axis_reorder_only; no normalization or noise",
        "splits": splits,
    }
    save_json(output_root / "d4-manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    prepare_d4(args.raw_root, args.output_root)
    print(f"Ready: {args.output_root / 'd4-manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
