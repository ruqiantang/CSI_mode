"""Fetch pinned public baseline sources and checksum-verified model weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]


def file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_weight(file_path: Path, specification: dict) -> None:
    if file_path.stat().st_size != specification["weight_bytes"]:
        raise ValueError(f"checkpoint size mismatch: {file_path}")
    if file_sha256(file_path) != specification["weight_sha256"]:
        raise ValueError(f"checkpoint SHA256 mismatch: {file_path}")


def prepare_source(assets_dir: Path, specification: dict) -> Path:
    source_dir = assets_dir / "vendor" / specification["source_directory"]
    source_dir.parent.mkdir(parents=True, exist_ok=True)
    if not source_dir.exists():
        subprocess.run(
            ["git", "clone", specification["repository"], str(source_dir)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source_dir), "checkout", "--detach", specification["source_commit"]],
            check=True,
        )
    commit = subprocess.check_output(
        ["git", "-C", str(source_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source_dir), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if commit != specification["source_commit"] or dirty:
        raise ValueError(f"vendor source is not the clean pinned revision: {source_dir}")
    return source_dir


def prepare_weight(assets_dir: Path, specification: dict) -> Path:
    weight_path = assets_dir / "weights" / specification["weight_filename"]
    weight_path.parent.mkdir(parents=True, exist_ok=True)
    if weight_path.exists():
        verify_weight(weight_path, specification)
        return weight_path
    temporary = weight_path.with_suffix(weight_path.suffix + ".part")
    address = (
        "https://huggingface.co/"
        f"{specification['hub_repository']}/resolve/{specification['hub_revision']}/"
        f"{quote(specification['hub_filename'], safe='/')}?download=true"
    )
    subprocess.run(
        [
            "curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "20",
            "--max-time", "1800", "--continue-at", "-", "--output", str(temporary), address,
        ],
        check=True,
    )
    verify_weight(temporary, specification)
    temporary.replace(weight_path)
    return weight_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "runs/baseline-assets")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/official_baselines.json")
    args = parser.parse_args()
    specifications = json.loads(args.manifest.read_text())["models"]
    prepared = {}
    for model_name, specification in specifications.items():
        source_dir = prepare_source(args.assets_dir, specification)
        weight_path = prepare_weight(args.assets_dir, specification)
        prepared[model_name] = {
            **specification,
            "source_path": str(source_dir.resolve()),
            "weight_path": str(weight_path.resolve()),
            "weight_verified": True,
        }
        print(f"VERIFIED {model_name}: {weight_path}", flush=True)
    receipt_path = args.assets_dir / "prepared.json"
    temporary = receipt_path.with_suffix(".json.part")
    temporary.write_text(json.dumps(prepared, indent=2) + "\n")
    temporary.replace(receipt_path)


if __name__ == "__main__":
    main()
