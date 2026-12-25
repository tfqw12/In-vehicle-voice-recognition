"""Analyze target-speaker retention damage for WeSep and post-extraction verification."""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.target_benchmark.protocol import dump_json, intersection_seconds, load_json


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    for row in rows[1:]:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def retained_seconds(intervals, start, end):
    return float(intersection_seconds(intervals, start, end))


def retention_bucket(ratio):
    if ratio <= 0.0:
        return "zero"
    if ratio <= 0.5:
        return "gt0_le50"
    if ratio <= 0.9:
        return "gt50_le90"
    return "gt90"


def safe_rate(numerator, denominator):
    return float(numerator) / denominator if denominator else None


def load_utterance_metrics(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    parsed = []
    bool_fields = {"short_le_1s", "short_le_2s", "boundary_within_300ms", "competitor_transition_inside", "low_energy"}
    for row in rows:
        item = dict(row)
        for key in ("duration", "characters", "nearfield_rms_dbfs", "relative_to_enrollment_db", "overlap_fraction", "substitutions", "deletions"):
            item[key] = float(item[key]) if key in item and item[key] else 0.0
        for key in bool_fields:
            item[key] = item.get(key, "False").lower() == "true"
        parsed.append(item)
    return parsed


def build_rows(config):
    data = ROOT / config["data_dir"]
    out = ROOT / config["results_dir"]
    public = ROOT / config["public_dir"]
    examples = {x["id"]: x for x in load_json(data / "examples.json")}
    tasks = load_json(out / "tasks.json")
    metrics = load_utterance_metrics(public / "utterance_metrics.csv")
    metric_by_key = {(x["utterance_id"], x["method"]): x for x in metrics}
    task_by_key = {(x["source_id"], x["registration"], x["method"]): x for x in tasks}
    rows = []
    for source_id, example in examples.items():
        if example.get("kind") != "conversation":
            continue
        if not any(x["source_id"] == source_id and x["registration"] == "same_session" and x["method"] == "wesep_verify" for x in tasks):
            continue
        target_rows = sorted(
            [x for x in metrics if x["source_id"] == source_id and x["method"] == "wesep_verify"],
            key=lambda x: float(x["start"]),
        )
        for feature in target_rows:
            utterance_id = feature["utterance_id"]
            wesep_task = task_by_key[(source_id, "same_session", "wesep")]
            verify_task = task_by_key[(source_id, "same_session", "wesep_verify")]
            start, end = float(feature["start"]), float(feature["end"])
            wesep_seconds = retained_seconds(wesep_task.get("retained_intervals", []), start, end)
            verify_seconds = retained_seconds(verify_task.get("retained_intervals", []), start, end)
            duration = max(float(feature["duration"]), 1e-12)
            wesep_ratio = min(1.0, max(0.0, wesep_seconds / duration))
            verify_ratio = min(1.0, max(0.0, verify_seconds / duration))
            wesep_metric = metric_by_key[(utterance_id, "wesep")]
            verify_metric = metric_by_key[(utterance_id, "wesep_verify")]
            row = {
                "utterance_id": utterance_id,
                "source_id": source_id,
                "session": feature["session"],
                "speaker": feature["speaker"],
                "split": feature["split"],
                "start": start,
                "end": end,
                "duration": float(feature["duration"]),
                "characters": int(feature["characters"]),
                "nearfield_rms_dbfs": float(feature["nearfield_rms_dbfs"]),
                "relative_to_enrollment_db": float(feature["relative_to_enrollment_db"]),
                "short_le_1s": feature["short_le_1s"],
                "short_le_2s": feature["short_le_2s"],
                "overlap_fraction": float(feature["overlap_fraction"]),
                "boundary_within_300ms": feature["boundary_within_300ms"],
                "competitor_transition_inside": feature["competitor_transition_inside"],
                "low_energy": feature["low_energy"],
                "wesep_retained_seconds": wesep_seconds,
                "wesep_retention_ratio": wesep_ratio,
                "wesep_retention_bucket": retention_bucket(wesep_ratio),
                "wesep_verify_retained_seconds": verify_seconds,
                "wesep_verify_retention_ratio": verify_ratio,
                "wesep_verify_retention_bucket": retention_bucket(verify_ratio),
                "wesep_substitutions": int(wesep_metric["substitutions"]),
                "wesep_deletions": int(wesep_metric["deletions"]),
                "wesep_sd": int(wesep_metric["substitutions"] + wesep_metric["deletions"]),
                "wesep_verify_substitutions": int(verify_metric["substitutions"]),
                "wesep_verify_deletions": int(verify_metric["deletions"]),
                "wesep_verify_sd": int(verify_metric["substitutions"] + verify_metric["deletions"]),
            }
            row["delta_sd"] = row["wesep_verify_sd"] - row["wesep_sd"]
            row["delta_sd_per_100_chars"] = safe_rate(100.0 * row["delta_sd"], row["characters"])
            rows.append(row)
    return rows


def summarize(rows, group_fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in group_fields)].append(row)
    result = []
    for key, values in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
        characters = sum(x["characters"] for x in values)
        wesep_sd = sum(x["wesep_sd"] for x in values)
        verify_sd = sum(x["wesep_verify_sd"] for x in values)
        result.append({
            **dict(zip(group_fields, key)),
            "utterances": len(values),
            "reference_characters": characters,
            "wesep_substitutions": sum(x["wesep_substitutions"] for x in values),
            "wesep_deletions": sum(x["wesep_deletions"] for x in values),
            "wesep_sd": wesep_sd,
            "wesep_verify_substitutions": sum(x["wesep_verify_substitutions"] for x in values),
            "wesep_verify_deletions": sum(x["wesep_verify_deletions"] for x in values),
            "wesep_verify_sd": verify_sd,
            "delta_sd": verify_sd - wesep_sd,
            "wesep_sd_per_100_chars": safe_rate(100.0 * wesep_sd, characters),
            "wesep_verify_sd_per_100_chars": safe_rate(100.0 * verify_sd, characters),
            "delta_sd_per_100_chars": safe_rate(100.0 * (verify_sd - wesep_sd), characters),
            "mean_wesep_retention_ratio": safe_rate(sum(x["wesep_retention_ratio"] for x in values), len(values)),
            "mean_wesep_verify_retention_ratio": safe_rate(sum(x["wesep_verify_retention_ratio"] for x in values), len(values)),
            "fully_removed_wesep": sum(x["wesep_retention_ratio"] <= 0 for x in values),
            "fully_removed_wesep_verify": sum(x["wesep_verify_retention_ratio"] <= 0 for x in values),
        })
    return result


def write_report(public, report, bucket_rows, strata_rows):
    def pct(value):
        return "NA" if value is None else f"{100.0 * value:.2f}%"
    lines = [
        "# WeSep 目标语音保留损伤分析", "",
        "## 目的与复现范围", "",
        "本分析使用已生成的 WeSep 和 `wesep_verify` 任务保留区间，以及既有逐目标话语编辑统计。没有重新运行 GPU 推理。保留比例由标注目标话语时间与任务保留区间的交集计算。",
        "替换和删除沿用公开基准的完整话语级字符对齐。它们用于定位关联分层，无法提供话语内部的错误时间戳。",
        "", "## 按 `wesep_verify` 保留比例分层", "",
        "| 分层 | 话语数 | 参考字符 | WeSep S+D/百字符 | WeSep Verify S+D/百字符 | 增量/百字符 | WeSep Verify平均保留 | 完全移除 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in bucket_rows:
        lines.append(f"| {row['split']} / {row['retention_bucket']} | {row['utterances']} | {row['reference_characters']} | {row['wesep_sd_per_100_chars']:.2f} | {row['wesep_verify_sd_per_100_chars']:.2f} | {row['delta_sd_per_100_chars']:+.2f} | {pct(row['mean_wesep_verify_retention_ratio'])} | {row['fully_removed_wesep_verify']} |")
    lines += ["", "## 失败分层", "", "下表给出 `wesep_verify` 相对 WeSep 的替换加删除变化。", "", "| split | 条件 | 话语数 | 参考字符 | WeSep S+D/百字符 | Verify S+D/百字符 | 增量/百字符 | Verify平均保留 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in strata_rows:
        lines.append(f"| {row['split']} | {row['feature']}={row['feature_present']} | {row['utterances']} | {row['reference_characters']} | {row['wesep_sd_per_100_chars']:.2f} | {row['wesep_verify_sd_per_100_chars']:.2f} | {row['delta_sd_per_100_chars']:+.2f} | {pct(row['mean_wesep_verify_retention_ratio'])} |")
    lines += [
        "", "## 解释与限制", "",
        "低能量、短话语、竞争者边界和重叠分层来自标注近场目标轨道及同会话注册能量。保留比例反映掩码时间覆盖，提取器在保留时间内的波形变化由 S/D 统计体现。",
        "当前分层为描述性配对统计。会话和说话人数量有限，结果适合指导后续方法设计。精确的字级时间归因仍需要额外强制对齐或人工复核。",
    ]
    (public / "retention_damage_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(config):
    public = ROOT / config["public_dir"]
    rows = build_rows(config)
    write_csv(public / "retention_damage.csv", rows)
    bucket_rows = summarize(rows, ["split", "wesep_verify_retention_bucket"])
    for row in bucket_rows:
        row["retention_bucket"] = row.pop("wesep_verify_retention_bucket")
    bucket_rows.sort(key=lambda x: (x["split"], x["retention_bucket"]))
    features = ["low_energy", "short_le_1s", "short_le_2s", "boundary_within_300ms", "competitor_transition_inside", "any_overlap"]
    strata_rows = []
    for split in ("development", "evaluation"):
        for feature in features:
            for present in (False, True):
                selected = [x for x in rows if x["split"] == split and ((x["overlap_fraction"] > 0) if feature == "any_overlap" else x[feature]) == present]
                values = summarize(selected, ["split"]) if selected else []
                if values:
                    item = values[0]
                    item.update(feature=feature, feature_present=present)
                else:
                    item = {"split": split, "feature": feature, "feature_present": present, "utterances": 0, "reference_characters": 0,
                            "wesep_substitutions": 0, "wesep_deletions": 0, "wesep_sd": 0, "wesep_verify_substitutions": 0,
                            "wesep_verify_deletions": 0, "wesep_verify_sd": 0, "delta_sd": 0, "wesep_sd_per_100_chars": None,
                            "wesep_verify_sd_per_100_chars": None, "delta_sd_per_100_chars": None,
                            "mean_wesep_retention_ratio": None, "mean_wesep_verify_retention_ratio": None,
                            "fully_removed_wesep": 0, "fully_removed_wesep_verify": 0}
                strata_rows.append(item)
    write_csv(public / "retention_damage_summary.csv", bucket_rows + strata_rows)
    report = {
        "scope": "same_session conversation target utterances",
        "rows": len(rows),
        "methods": ["wesep", "wesep_verify"],
        "retention_definition": "intersection of task retained_intervals with annotated target utterance divided by utterance duration",
        "bucket_definition": {"zero": "ratio == 0", "gt0_le50": "0 < ratio <= 0.5", "gt50_le90": "0.5 < ratio <= 0.9", "gt90": "ratio > 0.9"},
        "bucket_summary": bucket_rows,
        "failure_strata": strata_rows,
        "gpu_rerun": False,
        "prediction_source": "existing local tasks.json, predictions.json and public utterance_metrics.csv",
        "known_limitations": [
            "Retention ratio measures time coverage and does not measure waveform fidelity within retained regions.",
            "S/D attribution is at complete target-utterance level through character edit alignment.",
            "The strata are descriptive and use a limited number of sessions and speakers.",
        ],
    }
    dump_json(public / "retention_damage_report.json", report)
    write_report(public, report, bucket_rows, strata_rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/target_speaker_v1.json")
    args = parser.parse_args()
    report = analyze(load_json(args.config))
    print("RETENTION DAMAGE COMPLETE", report["rows"])


if __name__ == "__main__":
    main()
