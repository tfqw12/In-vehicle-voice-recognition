"""Aggregate the primary and secondary ASR backends on frozen Eval2 tasks."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = "raw_all_03"
GATE = "raw_all_03_presence_gate"
FIELDS = [
    "recognizer", "registration", "target_present_tasks", "target_present_reference_units",
    "raw_target_present_cer", "gate_target_present_cer", "target_absent_tasks",
    "raw_target_absent_nonempty", "gate_target_absent_nonempty",
    "raw_target_absent_nonempty_rate", "gate_target_absent_nonempty_rate",
    "raw_target_absent_output_units", "gate_target_absent_output_units",
]


def index_summary(report):
    return {(row["method"], row["kind"], row["registration"]): row for row in report["summary"]}


def make_rows(primary, alternate):
    if primary.get("split") != "Eval2" or alternate.get("split") != "Eval2":
        raise ValueError("Both reports must describe Eval2")
    if primary.get("task_count") != 219 or alternate.get("task_count") != 219:
        raise ValueError("Both backends must score all 219 locked Eval2 tasks")
    if primary.get("task_manifest_sha256") != alternate.get("task_manifest_sha256"):
        raise ValueError("ASR reports use different Eval2 task manifests")
    reports = [
        ("Qwen3-ASR-0.6B", index_summary(primary)),
        ("Whisper large-v3-turbo", index_summary(alternate)),
    ]
    output = []
    for recognizer, rows in reports:
        for registration in ("same_session", "wrong_speaker"):
            present_raw = rows[(RAW, "conversation", registration)]
            present_gate = rows[(GATE, "conversation", registration)]
            absent_raw = rows[(RAW, "target_absent", registration)]
            absent_gate = rows[(GATE, "target_absent", registration)]
            if present_raw["tasks"] != present_gate["tasks"] or present_raw["reference_units"] != present_gate["reference_units"]:
                raise ValueError("Target-present denominators differ between methods")
            if absent_raw["tasks"] != absent_gate["tasks"] or absent_raw["tasks"] != 43:
                raise ValueError("Target-absent denominators differ between methods or reports")
            output.append({
                "recognizer": recognizer,
                "registration": registration,
                "target_present_tasks": present_raw["tasks"],
                "target_present_reference_units": present_raw["reference_units"],
                "raw_target_present_cer": present_raw["cer"],
                "gate_target_present_cer": present_gate["cer"],
                "target_absent_tasks": absent_raw["tasks"],
                "raw_target_absent_nonempty": absent_raw["nonempty_output"],
                "gate_target_absent_nonempty": absent_gate["nonempty_output"],
                "raw_target_absent_nonempty_rate": absent_raw["empty_ref_nonempty_rate"],
                "gate_target_absent_nonempty_rate": absent_gate["empty_ref_nonempty_rate"],
                "raw_target_absent_output_units": absent_raw["output_units_on_empty_ref"],
                "gate_target_absent_output_units": absent_gate["output_units_on_empty_ref"],
            })
    return output


def main():
    stage = ROOT / "results/public/target_speaker_v1/stage7"
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=Path, default=stage / "eval2_report.json")
    parser.add_argument("--alternate", type=Path, default=stage / "eval2_whisper_report.json")
    parser.add_argument("--output", type=Path, default=stage / "eval2_asr_backend_comparison.csv")
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text(encoding="utf-8"))
    alternate = json.loads(args.alternate.read_text(encoding="utf-8"))
    rows = make_rows(primary, alternate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} paired backend-registration rows to {args.output}")


if __name__ == "__main__":
    main()
