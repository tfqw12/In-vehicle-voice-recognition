"""Publish aggregate-only metrics from the Whisper Dev decoding screen."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "results/local/target_speaker_v1/stage7"
PUBLIC = ROOT / "results/public/target_speaker_v1/stage7"
FIELDS = [
    "split", "recognizer", "route_method", "num_beams", "chunk_seconds",
    "overlap_seconds", "tasks", "reference_units", "substitutions",
    "deletions", "insertions", "errors", "cer_percent", "exploratory_only",
    "eval2_modified", "condition",
]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def condition_row(recognizer, name, metrics, route, beams=None, chunk=None, overlap=None):
    return {
        "split": "Development",
        "recognizer": recognizer,
        "route_method": route,
        "num_beams": beams,
        "chunk_seconds": chunk,
        "overlap_seconds": overlap,
        "tasks": metrics["tasks"],
        "reference_units": metrics["reference_units"],
        "substitutions": metrics["substitutions"],
        "deletions": metrics["deletions"],
        "insertions": metrics["insertions"],
        "errors": metrics["errors"],
        "cer_percent": round(100 * metrics["cer"], 6),
        "exploratory_only": True,
        "eval2_modified": False,
        "condition": name,
    }


def make_summary(decode, sessions):
    if decode.get("split") != "Development" or decode.get("task_count") != 48:
        raise ValueError("Unexpected Dev screening inventory")
    if decode.get("transcripts_retained") is not False:
        raise ValueError("Local report must remain aggregate-only")
    if sessions.get("task_count") != 48 or sessions.get("session_count") != 3:
        raise ValueError("Unexpected session-consistency inventory")
    session_conditions = {row["name"]: row["sessions"] for row in sessions["conditions"]}
    beam1 = session_conditions["raw_all_03_beam1_19s"]
    beam3 = session_conditions["raw_all_03_beam3_19s"]
    if not all(a["cer"] > b["cer"] for a, b in zip(beam1, beam3)):
        raise ValueError("Beam-three improvement did not repeat across all Dev sessions")

    rows = [condition_row(
        "Qwen3-ASR-0.6B", "qwen_raw_all_03_existing_dev", decode["qwen_existing_dev_raw_all_03"],
        "raw_all_03",
    )]
    for condition in decode["conditions"]:
        rows.append(condition_row(
            "Whisper large-v3-turbo", condition["name"], condition["metrics"],
            condition["route_method"], condition["num_beams"],
            condition["chunk_seconds"], condition["overlap_seconds"],
        ))
    rows.append(condition_row(
        "Whisper large-v3-turbo", "raw_all_03_beam5_19s",
        next(c["metrics"] for c in sessions["conditions"] if c["name"] == "raw_all_03_beam5_19s"),
        "raw_all_03", 5, 19, 1,
    ))
    if len({r["condition"] for r in rows}) != len(rows):
        raise ValueError("Duplicate exploratory condition")
    payload = {
        "schema": "whisper_dev_decode_summary_v1",
        "split": "Development",
        "task_count": 48,
        "reference_units": 2190,
        "session_count": 3,
        "normalization": decode["normalization"],
        "source_manifest_sha256": decode["source_manifest_sha256"],
        "source_report_sha256": {
            "decode_screen": file_sha256(LOCAL / "whisper_dev_decode_exploration.json"),
            "session_screen": file_sha256(LOCAL / "whisper_dev_session_explore.json"),
        },
        "aggregate_only": True,
        "transcripts_or_task_ids_included": False,
        "eval2_modified": False,
        "beam3_lower_cer_in_each_dev_session": True,
        "conditions": rows,
    }
    return payload


def main():
    decode_path = LOCAL / "whisper_dev_decode_exploration.json"
    session_path = LOCAL / "whisper_dev_session_explore.json"
    decode = json.loads(decode_path.read_text(encoding="utf-8"))
    sessions = json.loads(session_path.read_text(encoding="utf-8"))
    payload = make_summary(decode, sessions)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    json_path = PUBLIC / "whisper_dev_decode_summary.json"
    csv_path = PUBLIC / "whisper_dev_decode_summary.csv"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(payload["conditions"])
    print(f"Wrote aggregate-only Dev decoder metrics to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
