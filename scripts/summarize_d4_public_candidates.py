"""Merge verified new full-test results with the immutable old three-model run."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "references")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/d4_public_candidates.json")
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    cfg = json.loads(config_bytes)
    source = args.reference_dir / cfg["reference_report_filename"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != cfg["reference_report_sha256"]:
        raise ValueError("Historical result hash mismatch")
    old = json.loads(source.read_text())
    models = {name: old["models"][key] for name, key in
              [("Full", "upa"), ("WiFo", "wifo"), ("WiFo-2", "wifo2")]}
    for key in ("rope", "heter"):
        report = json.loads((args.results_dir / f"{key}-full.json").read_text())
        if (not report["complete"] or report["mode"] != "full" or report["split"] != "test" or
                report["model"] != key or report["samples"] != 2000 or
                report["config_sha256"] != hashlib.sha256(config_bytes).hexdigest() or
                report["input_sha256"] != cfg["test_input_sha256"] or
                report["fixture_sha256"] != cfg["test_fixture_sha256"] or
                report["checkpoint"]["inference_checkpoint_sha256"] != cfg["models"][key]["weight_sha256"]):
            raise ValueError(f"Cannot merge an incomplete or incompatible result: {key}")
        models[cfg["models"][key]["name"]] = report
    for model in models.values():
        for task in cfg["tasks"]:
            metrics = model["tasks"][task]
            for target in ("noisy_target", "clean_target"):
                scores = metrics["per_sample_nmse_" + target]
                if len(scores) != 2000 or any(not math.isfinite(x) or x < 0 for x in scores):
                    raise ValueError("Expected 2000 finite nonnegative per-sample NMSE values")
                if not math.isclose(sum(scores) / 2000, metrics["nmse_" + target], rel_tol=1e-10):
                    raise ValueError("Reported mean differs from per-sample scores")
    output = args.results_dir / "five-model-summary.md"
    if output.exists():
        raise ValueError("Refusing to overwrite an existing summary")
    labels = {"temporal": "时间预测 50%", "frequency": "频率外推 50%",
              "random_block": "随机块重建 85.15625%", "spatial_group": "天线维重建 25%"}
    lines = ["# D4 五模型完整测试", "", "同一份 2000 样本、20 dB 加噪输入；每格为 NMSE（dB）。",
             "Full 使用 D4 训练权重；其余使用公开权重冻结推理。预训练来源不同，D4 完全未见性未证实。",
             "天线任务为随机遮挡两个四天线组的额外统一评估。", ""]
    for target, title in [("noisy_target", "带噪目标"), ("clean_target", "干净目标")]:
        lines += [f"## {title}", "", "| 任务 | " + " | ".join(models) + " |",
                  "|---|" + "---:|" * len(models)]
        for task in cfg["tasks"]:
            cells = []
            for model in models.values():
                mean = model["tasks"][task]["nmse_" + target]
                cells.append(f"{mean:.8f} ({10 * math.log10(mean):.3f})")
            lines.append("| " + labels[task] + " | " + " | ".join(cells) + " |")
        lines.append("")
    output.write_text("\n".join(lines))
    print(output.read_text())


if __name__ == "__main__":
    main()
