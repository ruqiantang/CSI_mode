import importlib.util
import json
from pathlib import Path
import sys

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts/monitor_d4_progress.py"
SPEC = importlib.util.spec_from_file_location("monitor_d4_progress", MODULE_PATH)
progress = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(progress)


def make_history(count=30):
    return [
        {
            "epoch": epoch,
            "selection_nmse": 1 / epoch,
            "validation": {"D4": {task: {"nmse": 1 / epoch} for task in progress.TASKS}},
        }
        for epoch in range(1, count + 1)
    ]


def test_records_current_individual_best_and_selected_checkpoint_separately():
    history = make_history()
    history[-1]["validation"]["D4"]["spatial"]["nmse"] = 0.5
    result = progress.summarize(history)
    assert result["selected_best_epoch"] == 30
    assert result["tasks"]["spatial"]["best_epoch"] == 29
    assert result["tasks"]["spatial"]["current"] == 0.5
    assert result["tasks"]["spatial"]["selected_best_value"] == 0.5


def test_uses_disjoint_equal_ten_epoch_windows():
    result = progress.summarize(make_history())
    assert result["window_epochs"] == [[11, 20], [21, 30]]
    metrics = result["tasks"]["frequency"]
    earlier = sum(1 / epoch for epoch in range(11, 21)) / 10
    recent = sum(1 / epoch for epoch in range(21, 31)) / 10
    assert metrics["previous_window_mean"] == pytest.approx(earlier)
    assert metrics["recent_window_mean"] == pytest.approx(recent)
    assert metrics["window_drop_percent"] == pytest.approx(100 * (earlier - recent) / earlier)


def test_first_and_unchanged_checks_have_no_fabricated_improvement():
    history = make_history()
    first = progress.summarize(history)
    assert first["new_epochs_since_check"] is None
    assert first["tasks"]["frequency"]["since_check_drop_percent"] is None
    repeated = progress.summarize(history, first)
    assert repeated["new_epochs_since_check"] == 0
    assert repeated["tasks"]["frequency"]["since_check_drop_percent"] is None


def test_measures_change_since_last_check_not_last_epoch():
    previous = progress.summarize(make_history(25))
    current = progress.summarize(make_history(30), previous)
    assert current["new_epochs_since_check"] == 5
    assert current["tasks"]["frequency"]["since_check_drop_percent"] == pytest.approx(100 * (1 / 25 - 1 / 30) / (1 / 25))


def test_reports_rebounds_as_negative_reduction():
    history = make_history()
    previous = progress.summarize(history)
    history = make_history(31)
    history[-1]["validation"]["D4"]["frequency"]["nmse"] = 0.2
    assert progress.summarize(history, previous)["tasks"]["frequency"]["since_check_drop_percent"] < 0


def test_short_history_has_no_twenty_epoch_comparison():
    result = progress.summarize(make_history(19))
    assert result["window_epochs"] is None
    assert all(metrics["window_drop_percent"] is None for metrics in result["tasks"].values())


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -0.1, "bad"])
def test_rejects_invalid_metrics(invalid):
    history = make_history()
    history[-1]["validation"]["D4"]["frequency"]["nmse"] = invalid
    with pytest.raises(ValueError, match="invalid NMSE"):
        progress.summarize(history)


def test_rejects_missing_or_duplicate_epochs():
    with pytest.raises(ValueError, match="consecutive"):
        progress.summarize(make_history()[1:])
    history = make_history()
    history[-1]["epoch"] = 29
    with pytest.raises(ValueError, match="consecutive"):
        progress.summarize(history)


def test_empty_history_and_zero_denominator_are_explicit():
    with pytest.raises(ValueError, match="empty"):
        progress.summarize([])
    assert progress.drop_percent(0, 0.1) is None
    assert progress.drop_percent(None, 0.1) is None


def test_atomic_report_replaces_previous_contents(tmp_path):
    destination = tmp_path / "latest.json"
    destination.write_text("old")
    progress.atomic_write(destination, "new")
    assert destination.read_text() == "new"
    assert not (tmp_path / "latest.json.tmp").exists()


def test_final_artifacts_are_required_before_reporting_completion(tmp_path, monkeypatch):
    run_dir = tmp_path / "workspace/runs/d4"
    run_dir.mkdir(parents=True)
    output = tmp_path / "reports"
    output.mkdir()
    template = tmp_path / "chart.html"
    template.write_text("<div>__D4_PROGRESS_DATA__</div>")
    (run_dir / "history.json").write_text(json.dumps(make_history(200)))
    monkeypatch.setattr(progress, "plot_history", lambda *args, **kwargs: None)
    initial = progress.check_once(run_dir, tmp_path / "missing-monitor.json", output, 300, template)
    assert initial["complete"] is False
    assert initial["next_check_beijing"] is not None
    (run_dir / "completion.json").write_text('{"stage": "complete"}')
    (run_dir / "test-best.json").write_text('{"nmse": 0.1}')
    complete = progress.check_once(run_dir, tmp_path / "missing-monitor.json", output, 300, template)
    assert complete["complete"] is True
    assert complete["stage"] == "complete"
    assert complete["next_check_beijing"] is None
    assert complete["final_evaluation"] == {"nmse": 0.1}
    assert len((output / "checks.jsonl").read_text().splitlines()) == 2
    assert read_health(output)["ok"] is True


def read_health(output):
    return json.loads((output / "health.json").read_text())


def test_five_minute_cadence_accounts_for_work_and_stops_on_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["monitor", "--run-dir", str(tmp_path / "run"), "--monitor-status", str(tmp_path / "monitor.json"), "--output-dir", str(tmp_path / "output")])
    checks = []
    sleeps = []
    clock = iter([0.0, 1.25, 300.0])

    def check(*args):
        checks.append(args)
        return {"complete": len(checks) == 2}

    monkeypatch.setattr(progress, "check_once", check)
    monkeypatch.setattr(progress.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(progress.time, "sleep", sleeps.append)
    progress.main()
    assert len(checks) == 2
    assert sleeps == [298.75]
    assert checks[0][3] == 300
