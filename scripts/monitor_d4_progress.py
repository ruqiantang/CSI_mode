import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
from pathlib import Path
from statistics import mean
import time
from zoneinfo import ZoneInfo


TASKS = ("temporal", "frequency", "spatial", "random")
TITLES = ("Temporal", "Frequency", "Spatial / antenna", "Random")
PAPER_REFERENCE = {"temporal": 0.048, "frequency": 0.073}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def drop_percent(previous, current):
    if previous is None or previous <= 0:
        return None
    return 100 * (previous - current) / previous


def summarize(history, previous=None):
    if not history:
        raise ValueError("Training history is empty")
    epochs = [record["epoch"] for record in history]
    if epochs != list(range(1, len(history) + 1)):
        raise ValueError("Training epochs must be consecutive, starting at 1")
    for record in history:
        values = [record["selection_nmse"]]
        values.extend(record["validation"]["D4"][task]["nmse"] for task in TASKS)
        if any(not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("History contains invalid NMSE values")
    previous = previous or {}
    latest = history[-1]
    selected = min(history, key=lambda record: record["selection_nmse"])
    previous_epoch = previous.get("completed_epochs")
    comparable = isinstance(previous_epoch, int) and previous_epoch < latest["epoch"]
    result = {
        "completed_epochs": latest["epoch"],
        "selected_best_epoch": selected["epoch"],
        "selection_nmse": latest["selection_nmse"],
        "best_selection_nmse": selected["selection_nmse"],
        "new_epochs_since_check": latest["epoch"] - previous_epoch if isinstance(previous_epoch, int) else None,
        "tasks": {},
        "window_epochs": None,
    }
    if len(history) >= 20:
        result["window_epochs"] = [[history[-20]["epoch"], history[-11]["epoch"]], [history[-10]["epoch"], latest["epoch"]]]
    for task in TASKS:
        current = latest["validation"]["D4"][task]["nmse"]
        task_best = min(history, key=lambda record: record["validation"]["D4"][task]["nmse"])
        previous_value = previous.get("tasks", {}).get(task, {}).get("current")
        metrics = {
            "current": current,
            "best": task_best["validation"]["D4"][task]["nmse"],
            "best_epoch": task_best["epoch"],
            "selected_best_value": selected["validation"]["D4"][task]["nmse"],
            "previous_check_value": previous_value if comparable else None,
            "since_check_drop_percent": drop_percent(previous_value, current) if comparable else None,
            "window_drop_percent": None,
        }
        if len(history) >= 20:
            earlier = mean(record["validation"]["D4"][task]["nmse"] for record in history[-20:-10])
            recent = mean(record["validation"]["D4"][task]["nmse"] for record in history[-10:])
            metrics.update(previous_window_mean=earlier, recent_window_mean=recent, window_drop_percent=drop_percent(earlier, recent))
        result["tasks"][task] = metrics
    return result


def format_report(report):
    lines = [
        f"北京时间：{report['checked_at_beijing']}",
        f"阶段：{report['stage']}；完成 {report['completed_epochs']}/{report['total_epochs']} 轮",
        f"检查间隔：{report['interval_seconds']}秒；下次：{report.get('next_check_beijing') or '已完成'}",
        f"三任务选模分数最佳轮次：{report['selected_best_epoch']}（不含spatial）",
    ]
    for task in TASKS:
        metrics = report["tasks"][task]
        change = metrics["since_check_drop_percent"]
        trend = metrics["window_drop_percent"]
        change_text = "首次检查/没有新完成轮次" if change is None else f"{change:+.2f}%"
        trend_text = "不足20轮" if trend is None else f"{trend:+.2f}%"
        lines.append(f"{task}: 当前 {metrics['current']:.6f}；最低 {metrics['best']:.6f}（第{metrics['best_epoch']}轮）；较上次检查降低 {change_text}；近10轮均值较前10轮降低 {trend_text}")
    if report.get("estimated_training_finish_beijing"):
        lines.append(f"预计训练结束：{report['estimated_training_finish_beijing']}（最终测试另计）")
    lines.append("告警：" + ("；".join(report["alerts"]) or "无监控告警"))
    lines.append("正降幅表示改善，负降幅表示回升。四项为1000样本验证；论文虚线为测试参考，不是同口径胜负判断。")
    lines.append("服务器自动保存报告和曲线；不自动发送聊天消息，不修改/重启训练，不关机。")
    if report.get("complete"):
        lines.append("200轮训练与最终评估已完成。")
    return "\n".join(lines) + "\n"


def plot_history(history, report, output, recent):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#2563eb", "#d97706", "#0f766e", "#9333ea")
    epochs = [record["epoch"] for record in history]
    start_index = max(0, len(history) - 60) if recent else 0
    figure, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    for axis, task, title, color in zip(axes.flat, TASKS, TITLES, colors):
        values = [record["validation"]["D4"][task]["nmse"] for record in history]
        rolling = [mean(values[max(0, index - 9):index + 1]) if index >= 9 else math.nan for index in range(len(values))]
        axis.plot(epochs[start_index:], values[start_index:], color=color, alpha=0.35, linewidth=1.2, label="Per epoch")
        axis.plot(epochs[start_index:], rolling[start_index:], color=color, linewidth=2.3, label="10-epoch mean")
        metrics = report["tasks"][task]
        if metrics["best_epoch"] >= epochs[start_index]:
            axis.scatter([metrics["best_epoch"]], [metrics["best"]], marker="*", s=100, color=color, zorder=5, label="Best validation")
        if task in PAPER_REFERENCE:
            axis.axhline(PAPER_REFERENCE[task], color="#475569", linestyle="--", linewidth=1.1, label=f"Paper TEST: {PAPER_REFERENCE[task]:.3f}")
        trend = metrics["window_drop_percent"]
        trend_text = "n/a" if trend is None else f"{trend:+.2f}%"
        axis.set_title(f"{title}   latest {metrics['current']:.5f} / best {metrics['best']:.5f}\n10-epoch mean reduction vs previous 10: {trend_text}", fontsize=11, loc="left")
        axis.set_xlabel("Completed epoch")
        axis.set_ylabel("Validation NMSE (linear)")
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.grid(alpha=0.15)
        axis.legend(fontsize=8, loc="upper right")
        axis.margins(x=0.02, y=0.12)
    scope = "Last 60 epochs" if recent else "All completed epochs"
    figure.suptitle(f"D4 / 4x8 UPA / 20 dB   |   {report['completed_epochs']}/{report['total_epochs']} epochs\n{scope}   |   Beijing {report['checked_at_beijing']}", fontsize=14)
    figure.supxlabel("Validation: 1,000 samples. Paper lines are TEST references, not a matched comparison.\nCheckpoint selection averages temporal, frequency and random; spatial is excluded.", fontsize=9)
    destination = output / ("latest.png" if recent else "full-history.png")
    temporary = destination.with_name(destination.stem + ".tmp.png")
    try:
        figure.savefig(temporary, dpi=145)
        temporary.replace(destination)
    finally:
        plt.close(figure)


def check_once(run_dir, monitor_status, output, interval, template):
    history = read_json(run_dir / "history.json")
    now = datetime.now(timezone.utc)
    previous_path = output / "latest.json"
    previous = read_json(previous_path) if previous_path.exists() else None
    report = summarize(history, previous)
    controller_path = run_dir.parent.parent / "logs/server-training-status.json"
    controller = read_json(controller_path) if controller_path.exists() else {}
    monitor = read_json(monitor_status) if monitor_status.exists() else {}
    final_path = run_dir / "test-best.json"
    completion_path = run_dir / "completion.json"
    total_epochs = int(controller.get("epochs", 200))
    complete = completion_path.exists() and final_path.exists() and report["completed_epochs"] == total_epochs
    if complete:
        final = read_json(final_path)
        completion = read_json(completion_path)
        json.dumps([final, completion], allow_nan=False)
        report.update(final_evaluation=final, completion_record=completion)
    alerts = list(monitor.get("alerts", []))
    if not monitor:
        alerts.append("基础监控状态不可用")
    elif not complete:
        monitor_checked = datetime.fromisoformat(monitor["checked_at_utc"])
        if (now - monitor_checked).total_seconds() > 180:
            alerts.append("基础监控心跳超过3分钟未更新")
    report.update(
        checked_at_utc=now.isoformat(timespec="seconds"),
        checked_at_beijing=now.astimezone(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        next_check_beijing=None if complete else (now + timedelta(seconds=interval)).astimezone(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        interval_seconds=interval,
        total_epochs=total_epochs,
        stage="complete" if complete else controller.get("stage", monitor.get("stage", "unknown")),
        complete=complete,
        alerts=alerts,
        estimated_training_finish_beijing=monitor.get("estimated_training_finish_beijing"),
        paper_reference=PAPER_REFERENCE,
        window_size=10,
    )
    compact_history = [{"epoch": record["epoch"], **{task: record["validation"]["D4"][task]["nmse"] for task in TASKS}} for record in history]
    plot_history(history, report, output, recent=True)
    plot_history(history, report, output, recent=False)
    payload = json.dumps({"report": report, "history": compact_history}, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    atomic_write(output / "latest.html", template.read_text(encoding="utf-8").replace("__D4_PROGRESS_DATA__", payload))
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic_write(output / "history-snapshot.json", json.dumps(history, ensure_ascii=False, allow_nan=False) + "\n")
    atomic_write(output / "latest.json", text)
    atomic_write(output / "latest.txt", format_report(report))
    atomic_write(output / "health.json", json.dumps({"ok": True, "checked_at_utc": report["checked_at_utc"]}) + "\n")
    with (output / "checks.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
    print(format_report(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="Read-only D4 progress reports and charts; no training changes.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--monitor-status", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--template", type=Path, default=Path(__file__).with_name("d4_progress_chart.html"))
    args = parser.parse_args()
    if args.interval < 30:
        parser.error("interval must be at least 30 seconds")
    if args.output_dir.resolve() == args.run_dir.resolve() or args.run_dir.resolve() in args.output_dir.resolve().parents:
        parser.error("reports must be outside the frozen training run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "A progress watcher is already running for this output directory.\n")
        while True:
            started = time.monotonic()
            try:
                report = check_once(args.run_dir, args.monitor_status, args.output_dir, args.interval, args.template)
                if args.once or report["complete"]:
                    return
            except Exception as error:
                failure = {"ok": False, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "error": f"{type(error).__name__}: {error}"}
                atomic_write(args.output_dir / "health.json", json.dumps(failure, ensure_ascii=False) + "\n")
                print(json.dumps(failure, ensure_ascii=False), flush=True)
                if args.once:
                    raise
            time.sleep(max(0, args.interval - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
