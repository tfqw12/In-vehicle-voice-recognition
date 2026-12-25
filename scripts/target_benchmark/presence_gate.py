"""Apply a simple target-presence gate to cached WeSep-Verify ASR outputs."""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import edit_counts
from scripts.target_benchmark.analyze import metrics
from scripts.target_benchmark.protocol import canonical, choose_threshold, dump_json, load_json


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def activity_seconds(intervals):
    return float(sum(max(0.0, float(end) - float(start)) for start, end in intervals))


def threshold_rows(tasks):
    rows = []
    for task in tasks:
        if task["method"] != "target_vad" or task["registration"] != "same_session" or task["split"] != "development":
            continue
        if task["kind"] not in ("conversation", "target_absent", "synthetic_silence"):
            continue
        rows.append({
            "split": task["split"],
            "label": task["kind"] == "conversation",
            "score": activity_seconds(task.get("retained_intervals", [])),
            "kind": task["kind"],
            "source_id": task["source_id"],
        })
    return rows


def build_scored_rows(config, threshold):
    out = ROOT / config["results_dir"]
    tasks = load_json(out / "tasks.json")
    predictions = load_json(out / "predictions.json")
    target_vad_by_key = {(x["source_id"], x["registration"]): x for x in tasks if x["method"] == "target_vad"}
    prediction_by_id = {x["id"]: x for x in predictions}
    rows = []
    for task in tasks:
        if task["method"] != "wesep_verify":
            continue
        prediction = prediction_by_id[task["id"]]
        vad_task = target_vad_by_key.get((task["source_id"], task["registration"]))
        if vad_task is None:
            raise ValueError(f"Missing target_vad task for {task['id']}")
        score = activity_seconds(vad_task.get("retained_intervals", []))
        accepted = score >= threshold
        hypothesis = prediction["prediction"] if accepted else ""
        counts = edit_counts(canonical(task["reference"]), canonical(hypothesis))
        reference_units = counts["reference_units"]
        rows.append({
            "task_id": task["id"],
            "source_id": task["source_id"],
            "split": task["split"],
            "session": task["session"],
            "speaker": task["speaker"],
            "kind": task["kind"],
            "registration": task["registration"],
            "duration": float(task["duration"]),
            "target_activity_seconds": score,
            "threshold_seconds": float(threshold),
            "gate_accept": accepted,
            "output_suppressed": not accepted,
            "reference_units": reference_units,
            "hypothesis_units": len(canonical(hypothesis)),
            "errors": counts["errors"],
            "substitutions": counts["substitutions"],
            "deletions": counts["deletions"],
            "insertions": counts["insertions"],
            "token_cap_hit": bool(prediction.get("token_cap_hit", False)),
            "target_present_label": task["kind"] == "conversation",
        })
    return rows



def build_baseline_rows(config):
    out = ROOT / config["results_dir"]
    tasks = load_json(out / "tasks.json")
    predictions = {x["id"]: x for x in load_json(out / "predictions.json")}
    rows = []
    for task in tasks:
        if task["method"] != "wesep_verify":
            continue
        prediction = predictions[task["id"]]
        counts = edit_counts(canonical(task["reference"]), canonical(prediction["prediction"]))
        rows.append({
            "split": task["split"], "kind": task["kind"], "registration": task["registration"],
            "session": task["session"], "speaker": task["speaker"], "duration": float(task["duration"]),
            "reference_units": counts["reference_units"], "hypothesis_units": len(canonical(prediction["prediction"])),
            "errors": counts["errors"], "substitutions": counts["substitutions"],
            "deletions": counts["deletions"], "insertions": counts["insertions"],
            "token_cap_hit": bool(prediction.get("token_cap_hit", False)),
        })
    return rows


def grouped_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["kind"], row["registration"])].append(row)
    result = {}
    for key, values in sorted(grouped.items()):
        result[key] = metrics(values)
    return result

def write_report(public, report, summary_rows):
    def pct(value):
        return "NA" if value is None else f"{100.0 * value:.2f}%"
    lines = [
        "# 目标存在性门控实验", "",
        "## 规则与阈值", "",
        "门控分数是对应 `target_vad` 任务的目标活动保留时长，单位为秒。开发集只使用同会话注册的完整对话、目标缺席和合成静音任务选择阈值，选择指标为目标存在窗口 F1。评测集直接冻结该阈值。",
        f"选定阈值为 **{report['selected_threshold_seconds']:.2f} 秒**。门控通过时保留已有 `wesep_verify` 文本，门控拒绝时输出空文本。整个实验复用了已有 ASR 缓存，没有重新运行 GPU 推理。",
        "", "## 评测汇总", "", "| split | kind | registration | CER | S / D / I | 非空输出率 | 字符/分钟 | 门控通过率 |", "|---|---|---|---:|---|---:|---:|---:|"]
    for row in summary_rows:
        chars_per_minute = "NA" if row["empty_ref_characters_per_minute"] is None else f"{row['empty_ref_characters_per_minute']:.2f}"
        lines.append(f"| {row['split']} | {row['kind']} | {row['registration']} | {pct(row['cer'])} | {row['substitutions']} / {row['deletions']} / {row['insertions']} | {pct(row['empty_ref_nonempty_output_rate'])} | {chars_per_minute} | {pct(row['gate_accept_rate'])} |")
    lines += ["", "## 目标存在与目标缺席行为", "", f"开发集目标存在召回率为 {pct(report['development']['target_present_recall'])}，精确率为 {pct(report['development']['target_present_precision'])}，F1 为 {pct(report['development']['target_present_f1'])}。评测集目标存在召回率为 {pct(report['evaluation']['target_present_recall'])}，误接受目标缺席窗口数为 {report['evaluation']['false_accept_absent_windows']}，目标存在误拒绝窗口数为 {report['evaluation']['false_reject_present_windows']}。", "", "## 门控前后关键条件", "", "| split | 条件 | WeSep Verify CER | 门控后 CER | 门控前非空率 | 门控后非空率 | 门控前字符/分钟 | 门控后字符/分钟 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in report["key_comparisons"]:
        before_rate = pct(row["baseline_empty_ref_nonempty_output_rate"])
        after_rate = pct(row["gated_empty_ref_nonempty_output_rate"])
        before_cpm = "NA" if row["baseline_empty_ref_characters_per_minute"] is None else f"{row['baseline_empty_ref_characters_per_minute']:.2f}"
        after_cpm = "NA" if row["gated_empty_ref_characters_per_minute"] is None else f"{row['gated_empty_ref_characters_per_minute']:.2f}"
        lines.append(f"| {row['split']} | {row['kind']} | {pct(row['baseline_cer'])} | {pct(row['gated_cer'])} | {before_rate} | {after_rate} | {before_cpm} | {after_cpm} |")
    lines += ["", "## 已知限制", "", "目标活动分数来自现有简单 VAD 保留区间。真实目标缺席窗口仍可能有活动误通过，目标存在窗口也可能因低能量、短话语或边界条件被误拒绝。该实验用于验证规则门控的基础收益，概率校准和学习式存在性模型留待后续。"]
    (public / "presence_gate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(config):
    out = ROOT / config["results_dir"]
    public = ROOT / config["public_dir"]
    tasks = load_json(out / "tasks.json")
    candidates = [0.0] + [round(x / 100, 2) for x in range(5, 101, 5)]
    selected = choose_threshold(threshold_rows(tasks), candidates)
    threshold = float(selected["selected"])
    rows = build_scored_rows(config, threshold)
    for row in rows:
        row["gate_accept"] = str(bool(row["gate_accept"]))
        row["output_suppressed"] = str(bool(row["output_suppressed"]))
        row["target_present_label"] = str(bool(row["target_present_label"]))
    write_csv(public / "presence_gate_per_task.csv", rows)
    parsed_rows = []
    for row in rows:
        item = dict(row)
        for key in ("gate_accept", "output_suppressed", "target_present_label"):
            item[key] = item[key].lower() == "true"
        parsed_rows.append(item)
    grouped = defaultdict(list)
    for row in parsed_rows:
        grouped[(row["split"], row["kind"], row["registration"])].append(row)
    summary_rows = []
    for key, values in sorted(grouped.items()):
        value = {"split": key[0], "kind": key[1], "registration": key[2], **metrics(values)}
        value["gate_accept_rate"] = sum(x["gate_accept"] for x in values) / len(values) if values else None
        value["suppression_rate"] = sum(x["output_suppressed"] for x in values) / len(values) if values else None
        summary_rows.append(value)
    write_csv(public / "presence_gate_summary.csv", summary_rows)
    baseline_rows = build_baseline_rows(config)
    baseline_summary = grouped_summary(baseline_rows)
    gated_summary = {(x["split"], x["kind"], x["registration"]): x for x in summary_rows}
    key_comparisons = []
    for split in ("development", "evaluation"):
        for kind in ("conversation", "target_absent", "synthetic_silence"):
            key = (split, kind, "same_session")
            before = baseline_summary[key]
            after = gated_summary[key]
            key_comparisons.append({
                "split": split, "kind": kind,
                "baseline_cer": before["cer"], "gated_cer": after["cer"],
                "baseline_empty_ref_nonempty_output_rate": before["empty_ref_nonempty_output_rate"],
                "gated_empty_ref_nonempty_output_rate": after["empty_ref_nonempty_output_rate"],
                "baseline_empty_ref_characters_per_minute": before["empty_ref_characters_per_minute"],
                "gated_empty_ref_characters_per_minute": after["empty_ref_characters_per_minute"],
            })
    def classification(split):
        values = [x for x in parsed_rows if x["split"] == split and x["registration"] == "same_session" and x["kind"] in ("conversation", "target_absent", "synthetic_silence")]
        tp = sum(x["target_present_label"] and x["gate_accept"] for x in values)
        fp = sum((not x["target_present_label"]) and x["gate_accept"] for x in values)
        fn = sum(x["target_present_label"] and (not x["gate_accept"]) for x in values)
        tn = sum((not x["target_present_label"]) and (not x["gate_accept"]) for x in values)
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
        return {"windows": len(values), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "target_present_precision": precision, "target_present_recall": recall, "target_present_f1": f1,
                "false_accept_absent_windows": fp, "false_reject_present_windows": fn}
    dev_cls = classification("development")
    eval_cls = classification("evaluation")
    report = {
        "scope": "all cached wesep_verify tasks, with threshold selection restricted to same-session development controls",
        "selected_threshold_seconds": threshold,
        "selection": selected,
        "candidate_thresholds_seconds": candidates,
        "development": dev_cls,
        "evaluation": eval_cls,
        "rows": len(rows),
        "summary": summary_rows,
        "baseline_summary": [{"split": key[0], "kind": key[1], "registration": key[2], **value} for key, value in sorted(baseline_summary.items())],
        "key_comparisons": key_comparisons,
        "gpu_rerun": False,
        "prediction_source": "existing local wesep_verify predictions.json and target_vad retained_intervals",
        "rule": "accept wesep_verify output when target_vad retained activity duration is at least the frozen threshold",
        "known_limitations": [
            "Target activity is estimated by the simple target VAD retained intervals.",
            "The gate suppresses complete task outputs and does not repair partial target speech.",
            "True target-absent windows can still pass the gate, while low-energy target windows can be rejected.",
        ],
    }
    dump_json(public / "presence_gate_report.json", report)
    write_report(public, report, summary_rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/target_speaker_v1.json")
    args = parser.parse_args()
    report = analyze(load_json(args.config))
    print("PRESENCE GATE COMPLETE", report["rows"], "threshold", report["selected_threshold_seconds"])


if __name__ == "__main__":
    main()
