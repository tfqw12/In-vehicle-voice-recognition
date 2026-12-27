from __future__ import annotations
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deployment.whisper_engine import WhisperEngine
from scripts.evaluate import edit_counts, normalize

LOCAL = ROOT / "results/local/target_speaker_v1"
FOLLOWUP = LOCAL / "stage5/raw_followup"
OUT = LOCAL / "stage7/whisper_dev_decode_exploration.json"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def score_texts(rows, refs, outputs):
    totals = dict(tasks=0, reference_units=0, substitutions=0, deletions=0, insertions=0)
    capped = 0
    for row, output in zip(rows, outputs):
        ref = normalize(refs[row["source_id"]]).replace(" ", "")
        hyp = normalize(output["text"]).replace(" ", "")
        counts = edit_counts(list(ref), list(hyp))
        totals["tasks"] += 1
        for key in ("reference_units", "substitutions", "deletions", "insertions"):
            totals[key] += counts[key]
        capped += bool(output["token_cap_hit"])
    totals["errors"] = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    totals["cer"] = totals["errors"] / totals["reference_units"] if totals["reference_units"] else None
    totals["token_cap_tasks"] = capped
    return totals


def atomic_write(report):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUT.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(OUT)


def main():
    task_rows = json.loads((FOLLOWUP / "tasks_development.json").read_text(encoding="utf-8"))
    master = json.loads((LOCAL / "tasks.json").read_text(encoding="utf-8"))
    qwen_rows = json.loads((FOLLOWUP / "predictions_development.json").read_text(encoding="utf-8"))

    ref_map = {}
    for row in master:
        if (row.get("split") == "development" and row.get("registration") == "same_session"
                and row.get("kind") == "conversation"):
            ref_map.setdefault(row["source_id"], row["reference"])

    by_method = {method: {} for method in ("raw_all_03", "hard_025")}
    for row in task_rows:
        if row.get("kind") == "conversation" and row.get("registration") == "same_session":
            by_method.setdefault(row["method"], {})[row["source_id"]] = row
    source_ids = sorted(by_method["raw_all_03"])
    rows = by_method["raw_all_03"]
    if len(source_ids) != 48 or set(source_ids) - set(ref_map):
        raise RuntimeError("Unexpected Dev target-present inventory or missing references")
    qwen_by_id = {
        row["source_id"]: row["prediction"] for row in qwen_rows
        if row.get("method") == "raw_all_03" and row.get("kind") == "conversation"
        and row.get("registration") == "same_session"
    }
    if set(qwen_by_id) != set(source_ids):
        raise RuntimeError("Qwen Dev baseline does not match the Whisper source set")

    qwen_outputs = [{"text": qwen_by_id[sid], "token_cap_hit": False} for sid in source_ids]
    qwen = score_texts([rows[sid] for sid in source_ids], ref_map, qwen_outputs)
    source_manifest = [
        {"source_id": sid, "route_audio_sha256": hashlib.sha256(
            (ROOT / rows[sid]["audio"]).read_bytes()).hexdigest(),
         "reference_sha256": digest(ref_map[sid])}
        for sid in source_ids
    ]
    report = {
        "split": "Development",
        "evaluation_role": "exploratory_decoder_and_signal_path_screen",
        "normalization": "nfkc-casefold-remove-unicode-punctuation-v1",
        "task_count": len(source_ids),
        "source_manifest_sha256": digest(json.dumps(source_manifest, sort_keys=True)),
        "qwen_existing_dev_raw_all_03": qwen,
        "conditions": [],
        "transcripts_retained": False,
    }
    atomic_write(report)
    print("Loading local Whisper model", flush=True)
    engine = WhisperEngine(root=ROOT, max_new_tokens=256, num_beams=1,
                           chunk_seconds=19, overlap_seconds=1)
    torch = engine.torch

    conditions = [
        ("whisper_raw_greedy_19s", "raw_all_03", 1, 19),
        ("whisper_raw_beam3_19s", "raw_all_03", 3, 19),
        ("whisper_raw_greedy_20s", "raw_all_03", 1, 20),
        ("whisper_hard025_greedy_19s", "hard_025", 1, 19),
    ]
    for name, method, beams, chunk_seconds in conditions:
        engine.num_beams = beams
        engine.chunk_seconds = chunk_seconds
        condition_rows = [by_method[method][sid] for sid in source_ids]
        outputs = []
        total_seconds = 0.0
        started_all = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for index, row in enumerate(condition_rows, 1):
            wave, sample_rate = sf.read(ROOT / row["audio"], dtype="float32")
            if sample_rate != 16000 or wave.ndim != 1:
                raise RuntimeError("Exploration expects mono 16 kHz route waveforms")
            prediction = engine.transcribe_batch([wave], ["Chinese"], [""])[0]
            outputs.append(prediction)
            total_seconds += prediction["batch_inference_seconds"]
            if index % 8 == 0 or index == len(condition_rows):
                print(f"{name}: {index}/{len(condition_rows)}", flush=True)
        metrics = score_texts(condition_rows, ref_map, outputs)
        condition = {
            "name": name,
            "route_method": method,
            "num_beams": beams,
            "chunk_seconds": chunk_seconds,
            "overlap_seconds": 1,
            "metrics": metrics,
            "inference_seconds_sum": total_seconds,
            "wall_seconds": time.perf_counter() - started_all,
            "cuda_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1048576, 1),
            "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1048576, 1),
        }
        report["conditions"].append(condition)
        atomic_write(report)
        print(json.dumps(condition, ensure_ascii=False), flush=True)

    print(f"Saved aggregate-only Dev exploration to {OUT}", flush=True)


if __name__ == "__main__":
    main()
