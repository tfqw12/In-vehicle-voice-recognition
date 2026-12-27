"""Create anonymous per-session Eval2 metrics from the local locked-run record."""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_METHOD = "raw_all_03"
GATE_METHOD = "raw_all_03_presence_gate"
FIELDS = [
    "session_id", "target_present_tasks", "target_present_reference_units",
    "raw_present_errors", "gate_present_errors", "raw_present_cer", "gate_present_cer",
    "target_absent_tasks", "same_registration_raw_nonempty",
    "same_registration_gate_nonempty", "wrong_registration_raw_nonempty",
    "wrong_registration_gate_nonempty",
]


def select(rows, session, kind, registration, method):
    return [row for row in rows if row["session"] == session and row["kind"] == kind
            and row["registration"] == registration and row["method"] == method]


def task_ids(rows):
    return {row["source_id"] for row in rows}


def make_rows(data):
    rows = data["rows"]
    sessions = sorted({row["session"] for row in rows})
    if data.get("split") != "Eval2" or len(sessions) != 11:
        raise ValueError("Expected the completed 11-session Eval2 locked result")
    output = []
    for index, session in enumerate(sessions, 1):
        present = {}
        absent = {}
        for method in (RAW_METHOD, GATE_METHOD):
            present[method] = select(rows, session, "conversation", "same_session", method)
            if not present[method]:
                raise ValueError(f"Missing target-present rows for session {index}")
            for registration in ("same_session", "wrong_speaker"):
                absent[(method, registration)] = select(
                    rows, session, "target_absent", registration, method
                )
                if not absent[(method, registration)]:
                    raise ValueError(f"Missing target-absent rows for session {index}")
        if task_ids(present[RAW_METHOD]) != task_ids(present[GATE_METHOD]):
            raise ValueError("Target-present task sets differ by method")
        for registration in ("same_session", "wrong_speaker"):
            if task_ids(absent[(RAW_METHOD, registration)]) != task_ids(absent[(GATE_METHOD, registration)]):
                raise ValueError("Target-absent task sets differ by method")
        refs = sum(int(row["reference_units"]) for row in present[RAW_METHOD])
        if refs <= 0 or refs != sum(int(row["reference_units"]) for row in present[GATE_METHOD]):
            raise ValueError("Target-present reference totals are missing or inconsistent")
        raw_errors = sum(int(row["errors"]) for row in present[RAW_METHOD])
        gate_errors = sum(int(row["errors"]) for row in present[GATE_METHOD])
        absent_count = len(absent[(RAW_METHOD, "same_session")])
        if any(len(items) != absent_count for (method, _), items in absent.items()):
            raise ValueError("Target-absent denominators differ within a session")
        output.append({
            "session_id": f"Eval2-{index:02d}",
            "target_present_tasks": len(present[RAW_METHOD]),
            "target_present_reference_units": refs,
            "raw_present_errors": raw_errors,
            "gate_present_errors": gate_errors,
            "raw_present_cer": raw_errors / refs,
            "gate_present_cer": gate_errors / refs,
            "target_absent_tasks": absent_count,
            "same_registration_raw_nonempty": sum(
                int(row["hypothesis_units"]) > 0 for row in absent[(RAW_METHOD, "same_session")]
            ),
            "same_registration_gate_nonempty": sum(
                int(row["hypothesis_units"]) > 0 for row in absent[(GATE_METHOD, "same_session")]
            ),
            "wrong_registration_raw_nonempty": sum(
                int(row["hypothesis_units"]) > 0 for row in absent[(RAW_METHOD, "wrong_speaker")]
            ),
            "wrong_registration_gate_nonempty": sum(
                int(row["hypothesis_units"]) > 0 for row in absent[(GATE_METHOD, "wrong_speaker")]
            ),
        })
    if sum(row["target_present_tasks"] for row in output) != 176:
        raise ValueError("Eval2 target-present total does not match the locked report")
    if sum(row["target_absent_tasks"] for row in output) != 43:
        raise ValueError("Eval2 target-absent total does not match the locked report")
    return output


def write_summary(input_path: Path, output_path: Path):
    data = json.loads(input_path.read_text(encoding="utf-8"))
    rows = make_rows(data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results/local/target_speaker_v1/stage7/eval2/results_eval2.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/public/target_speaker_v1/stage7/eval2_session_metrics.csv")
    args = parser.parse_args()
    rows = write_summary(args.input, args.output)
    print(f"Wrote {len(rows)} anonymous session rows to {args.output}")


if __name__ == "__main__":
    main()
