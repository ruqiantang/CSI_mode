"""Lightweight admission report tests; no datasets, checkpoints or models are loaded."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "train_frequency_kd_admission_test", ROOT / "scripts/train_frequency_kd.py"
)
training = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training)

VALIDATION_SHA = "1" * 64
STUDENT_SHA = "2" * 64
TEACHER_SHA = "3" * 64
FULL_NMSE = 0.08087479794141836
TEACHER_NMSE = 0.03736436080274871


def original_report():
    return {
        "protocol": "d4-validation-frequency-common-v1",
        "task": "frequency",
        "split": "validation",
        "samples": 1000,
        "noise_snr_db": 20.0,
        "mask": "last 16 of 32 subcarriers",
        "teacher_admitted": True,
        "input_sha256": VALIDATION_SHA,
        "student_checkpoint_sha256": STUDENT_SHA,
        "teacher_checkpoint": {"inference_checkpoint_sha256": TEACHER_SHA},
        "models": {
            "full_upa": {"clean_target": {"nmse": FULL_NMSE}},
            "hetercsi": {"clean_target": {"nmse": TEACHER_NMSE}},
        },
    }


def summary_report():
    return {
        "protocol": "d4-validation-frequency-common-v1",
        "scope": "teacher admission only; not a knowledge-distillation result",
        "source_report": "runs/nonexistent/original-report.json",
        "task": "frequency",
        "split": "validation",
        "samples": 1000,
        "noise_snr_db": 20.0,
        "supervision_target": "clean CSI",
        "frequency_mask": "last 16 of 32 subcarriers",
        "teacher_admitted": True,
        "sha256": {
            "validation_data": VALIDATION_SHA,
            "student_checkpoint": STUDENT_SHA,
            "teacher_checkpoint": TEACHER_SHA,
        },
        "models": {
            "full_upa": {"frequency_nmse": FULL_NMSE},
            "hetercsi": {"frequency_nmse": TEACHER_NMSE},
        },
    }


def expected_normalized():
    return {
        "protocol": "d4-validation-frequency-common-v1",
        "split": "validation",
        "task": "frequency",
        "samples": 1000,
        "noise_snr_db": 20.0,
        "supervision_target": "clean CSI",
        "frequency_mask": "last 16 of 32 subcarriers",
        "validation_data_sha256": VALIDATION_SHA,
        "student_checkpoint_sha256": STUDENT_SHA,
        "teacher_checkpoint_sha256": TEACHER_SHA,
        "full_frequency_nmse": FULL_NMSE,
        "teacher_frequency_nmse": TEACHER_NMSE,
        "teacher_admitted": True,
    }


def test_normalize_original_full_report():
    assert training.normalize_admission_report(original_report()) == expected_normalized()


def test_normalize_git_tracked_summary():
    assert training.normalize_admission_report(summary_report()) == expected_normalized()


def test_report_formats_have_identical_internal_representation():
    assert training.normalize_admission_report(original_report()) == (
        training.normalize_admission_report(summary_report())
    )


def deployment_args(tmp_path, report):
    admission_path = tmp_path / "admission.json"
    admission_path.write_text(json.dumps(report))
    candidate_path = tmp_path / "candidates.json"
    candidate_path.write_text(json.dumps({
        "models": {"heter": {"weight_filename": "teacher.pth", "weight_sha256": TEACHER_SHA}}
    }))
    args = SimpleNamespace(
        lambda_kd=0.1,
        smoke_test=False,
        admission_report=admission_path,
        candidate_config=candidate_path,
        val_data=tmp_path / "validation.mat",
        student_init=tmp_path / "student.pt",
        teacher_checkpoint=None,
        teacher_assets=tmp_path / "assets",
    )
    teacher_path = args.teacher_assets / "weights" / "teacher.pth"
    hashes = {args.val_data: VALIDATION_SHA, teacher_path: TEACHER_SHA}
    return args, teacher_path, hashes


def test_tracked_summary_passes_mocked_hash_verification_without_source_report(tmp_path):
    args, _, hashes = deployment_args(tmp_path, summary_report())
    assert not (ROOT / summary_report()["source_report"]).exists()
    with patch.object(training, "file_sha256", side_effect=lambda path: hashes[path]):
        training.verify_admission(args, STUDENT_SHA)


@pytest.mark.parametrize("mismatch", ["validation", "student", "teacher"])
def test_sha256_mismatch_is_rejected(tmp_path, mismatch):
    report = summary_report()
    if mismatch == "validation":
        report["sha256"]["validation_data"] = "f" * 64
    elif mismatch == "student":
        report["sha256"]["student_checkpoint"] = "f" * 64
    args, teacher_path, hashes = deployment_args(tmp_path, report)
    if mismatch == "teacher":
        hashes[teacher_path] = "f" * 64
    with patch.object(training, "file_sha256", side_effect=lambda path: hashes[path]):
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            training.verify_admission(args, STUDENT_SHA)


def test_explicit_teacher_checkpoint_is_hashed(tmp_path):
    args, _, hashes = deployment_args(tmp_path, summary_report())
    args.teacher_checkpoint = tmp_path / "explicit-teacher.pth"
    hashes[args.teacher_checkpoint] = TEACHER_SHA
    with patch.object(training, "file_sha256", side_effect=lambda path: hashes[path]) as mocked:
        training.verify_admission(args, STUDENT_SHA)
    assert any(call.args == (args.teacher_checkpoint,) for call in mocked.call_args_list)


def test_teacher_nmse_must_be_lower():
    report = summary_report()
    report["models"]["hetercsi"]["frequency_nmse"] = FULL_NMSE
    with pytest.raises(ValueError, match="NMSE"):
        training.normalize_admission_report(report)


def test_non_validation_split_is_rejected():
    report = summary_report()
    report["split"] = "test"
    with pytest.raises(ValueError, match="split"):
        training.normalize_admission_report(report)


def test_wrong_frequency_mask_is_rejected():
    report = original_report()
    report["mask"] = "random frequency mask"
    with pytest.raises(ValueError, match="frequency_mask"):
        training.normalize_admission_report(report)


def test_missing_required_field_is_rejected():
    report = summary_report()
    del report["sha256"]["student_checkpoint"]
    with pytest.raises(ValueError, match="student_checkpoint"):
        training.normalize_admission_report(report)


def test_validate_only_checks_summary_structure_without_hashing_or_source_report(tmp_path):
    args, teacher_path, _ = deployment_args(tmp_path, summary_report())
    args.config = tmp_path / "config.yaml"
    args.config.write_text("{}")
    args.student_init.touch()
    args.val_data.touch()
    args.train_data = tmp_path / "train.mat"
    args.train_data.touch()
    args.teacher_assets.mkdir()
    teacher_path.parent.mkdir()
    teacher_path.touch()
    args.output_dir = tmp_path / "new-output"
    args.resume = False
    args.device = None
    with patch.object(training.ModelConfig, "from_yaml", return_value=object()), patch.object(
        training, "file_sha256", side_effect=AssertionError("validate-only must not hash files")
    ):
        result = training.validate_configuration(args)
    assert result["validated"] is True
    assert not args.output_dir.exists()
