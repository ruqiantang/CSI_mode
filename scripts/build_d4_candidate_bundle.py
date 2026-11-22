"""Build a relocatable Linux inference bundle from audited local public assets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / "runs/baseline-discovery/20261111")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/d4-public-candidates-deploy")
    args = parser.parse_args()
    archive = args.output.with_suffix(".tar.gz")
    if args.output.exists() or archive.exists():
        raise ValueError("Choose a new deployment directory; existing builds are preserved")
    cfg_path = ROOT / "configs/d4_public_candidates.json"
    cfg = json.loads(cfg_path.read_text())
    args.output.mkdir(parents=True)

    def copy(source, relative, expected=None):
        if expected and sha(source) != expected:
            raise ValueError(f"Pinned input changed: {source}")
        destination = args.output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    copy(cfg_path, "configs/d4_public_candidates.json")
    copy(ROOT / "requirements-public-candidates.txt", "requirements.txt")
    copy(ROOT / "docs/d4-public-candidates-runbook.md", "README.md")
    for filename in ["evaluate_d4_public_candidate.py", "summarize_d4_public_candidates.py",
                     "launch_d4_public_candidates.sh"]:
        copy(ROOT / "scripts" / filename, "scripts/" + filename)
    for path in sorted((ROOT / "src/wifo_upa").glob("*.py")):
        copy(path, "src/wifo_upa/" + path.name)
    copy(ROOT / "data/d4-comparison/validation-smoke.npz", "data/validation-smoke.npz",
         cfg["validation_input_sha256"])
    copy(ROOT / "data/d4-comparison" / cfg["validation_fixture_filename"],
         "data/" + cfg["validation_fixture_filename"], cfg["validation_fixture_sha256"])
    copy(ROOT / "runs/baseline-comparison" / cfg["reference_report_filename"],
         "references/" + cfg["reference_report_filename"], cfg["reference_report_sha256"])
    for key, spec in cfg["models"].items():
        vendor = args.assets / "vendor" / spec["source_directory"]
        commit = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
        if commit != spec["source_commit"]:
            raise ValueError("Vendor commit differs from audited revision")
        for filename, expected in spec["source_files"].items():
            copy(vendor / filename, "assets/vendor/" + spec["source_directory"] + "/" + filename, expected)
        copy(args.assets / "weights" / spec["weight_filename"],
             "assets/weights/" + spec["weight_filename"], spec["weight_sha256"])
        receipt = key + "_inference.receipt.json"
        copy(args.assets / "weights" / receipt, "assets/weights/" + receipt, spec["receipt_sha256"])
        copy(args.assets / spec["smoke_reference_filename"],
             "references/" + spec["smoke_reference_filename"], spec["smoke_reference_sha256"])
    inventory = {str(p.relative_to(args.output)): sha(p)
                 for p in sorted(args.output.rglob("*")) if p.is_file()}
    (args.output / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in inventory.items()))
    with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
        tar.add(args.output, arcname=args.output.name)
    archive_hash = sha(archive)
    archive.with_suffix(archive.suffix + ".sha256").write_text(f"{archive_hash}  {archive.name}\n")
    receipt = {"bundle": str(archive), "sha256": archive_hash, "bytes": archive.stat().st_size,
               "files": len(inventory), "includes_all_model_parameters": True,
               "includes_optimizer": False, "includes_final_test_data": False,
               "local_validation_samples": 8, "linux_cuda_runtime_verified": False,
               "config_sha256": sha(cfg_path)}
    archive.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
