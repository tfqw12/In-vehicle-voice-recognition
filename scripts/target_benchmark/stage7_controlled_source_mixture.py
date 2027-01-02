"""Controlled source-attribution mixtures for the target-speaker benchmark.

The experiment uses two mapped AISHELL-5 near-field channels as independent source
proxies. Each synthetic mixture is constructed from exact target and competitor
components with known RMS gain. Frozen Stage-7 routing is then applied to the
mixture. Raw audio and source labels remain under results/local. Public output
contains only text-free measurements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import edit_counts
from scripts.prepare_aishell5_car import parse_textgrid
from scripts.target_benchmark.protocol import canonical, file_hash, load_json, dump_json
from scripts.target_benchmark.stage7_benchmark import (
    patch_silero_jit_loader_for_windows_paths,
    route_pair,
)
from scripts.target_benchmark.stage5_raw import config as raw_config

RATE = 16000
BASE_CONFIG = ROOT / "configs/target_speaker_v1.json"
HARD_CONFIG = ROOT / "configs/target_speaker_stage4.json"
LOCAL = ROOT / "results/local/target_speaker_v1/controlled_source_mixture/independent_v2"
PUBLIC = ROOT / "results/public/target_speaker_v1/stage7/controlled_source_mixture"
ROUTE_DIR = LOCAL / "routed"
MANIFEST = LOCAL / "manifest.json"
ROUTES = LOCAL / "routes.json"
PREDICTIONS = LOCAL / "predictions.json"

CONDITIONS = (
    "target_only",
    "competitor_only",
    "overlap_0db",
    "overlap_minus6db",
    "overlap_plus6db",
    "overlap_plus12db",
)
METHODS = ("raw", "oracle_target", "hard_025", "fallback")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2) + 1e-15))


def si_sdr(estimate: np.ndarray, reference: np.ndarray) -> float | None:
    estimate = np.asarray(estimate, np.float64).reshape(-1)
    reference = np.asarray(reference, np.float64).reshape(-1)
    if estimate.size != reference.size or not estimate.size:
        return None
    estimate = estimate - estimate.mean()
    reference = reference - reference.mean()
    denom = float(np.dot(reference, reference))
    if denom <= 1e-14:
        return None
    scale = float(np.dot(estimate, reference)) / denom
    target = scale * reference
    residual = estimate - target
    num = float(np.dot(target, target))
    den = float(np.dot(residual, residual))
    if num <= 1e-14:
        return None
    if den <= 1e-14:
        return None  # Perfect projection has no finite SI-SDR.
    return float(10.0 * np.log10(num / den))


def source_energy(target: np.ndarray, competitor: np.ndarray, mask: np.ndarray) -> dict:
    t = np.asarray(target, np.float64)[mask]
    c = np.asarray(competitor, np.float64)[mask]
    mix = t + c
    te = float(np.dot(t, t))
    ce = float(np.dot(c, c))
    me = float(np.dot(mix, mix))
    cross = float(2.0 * np.dot(t, c))
    total = te + ce
    return {
        "target_component_energy": te,
        "competitor_component_energy": ce,
        "mixture_energy": me,
        "cross_term_energy": cross,
        "target_power_share": te / total if total > 1e-14 else None,
        "competitor_power_share": ce / total if total > 1e-14 else None,
        "target_si_sdr_db": si_sdr(mix, t),
        "competitor_si_sdr_db": si_sdr(mix, c),
    }


def duration_bin(seconds: float) -> str:
    if seconds < 1.0:
        return "0.4-1.0s"
    if seconds < 2.0:
        return "1.0-2.0s"
    return "2.0-6.0s"


def read_slice(path: Path, start: float, end: float) -> np.ndarray:
    info = sf.info(path)
    a = max(0, int(round(start * RATE)))
    b = min(info.frames, int(round(end * RATE)))
    wave, rate = sf.read(path, start=a, frames=max(0, b - a), dtype="float32")
    if rate != RATE or wave.ndim != 1 or not len(wave):
        raise ValueError(f"Invalid source slice {path}")
    return np.asarray(wave, dtype=np.float32)


def solo_intervals(own: list[dict], others: list[dict]) -> list[dict]:
    """Use annotated solo speech with a 100 ms other-speaker guard on both sides."""
    return [
        r
        for r in own
        if r["start"] >= 90
        and 0.4 <= r["end"] - r["start"] <= 6
        and canonical(r["text"])
        and not re.search(r"[<>\[\]{}]", r["text"])
        and not any(
            o["start"] < r["end"] + 0.1 and o["end"] > r["start"] - 0.1
            for o in others
            if o["text"].strip()
        )
    ]


def source_pool(split: str) -> list[dict]:
    # Membership follows the locked task list, including its enrollment digests.
    root = ROOT / "results/local/target_speaker_v1/stage7" / split.lower()
    roster = {
        (r["session"], r["speaker"]): r["registrations"]["same_session"]
        for r in load_json(root / "tasks.json")
    }
    if len(roster) != {"Eval1": 28, "Eval2": 22}[split]:
        raise ValueError(f"Unexpected {split} enrollment roster")
    pool = []
    for (session, speaker), reg in sorted(roster.items()):
        folder = root / "audio" / session
        channels = {
            p: parse_textgrid(p.read_text(encoding="utf-8-sig"))
            for p in sorted(folder.glob("DA*.TextGrid"))
        }
        people = {r["speaker"] for labels in channels.values() for r in labels if r["text"]}
        if len(people) != 2 or speaker not in people or len(channels) != 2:
            raise ValueError("Ambiguous source mapping")
        (source,) = [
            p
            for p, labels in channels.items()
            if any(r["speaker"] == speaker and r["text"] for r in labels)
        ]
        others = [r for labels in channels.values() for r in labels if r["speaker"] != speaker]
        clean = solo_intervals([r for r in channels[source] if r["speaker"] == speaker], others)
        wav = source.with_suffix(".wav")
        digest = file_hash(wav)
        if file_hash(ROOT / reg["audio"]) != reg["sha256"] or reg["seconds"] != 1.0:
            raise ValueError("Enrollment changed")
        for r in clean:
            pool.append(
                dict(
                    session=session,
                    speaker=speaker,
                    people=people,
                    interval=[r["start"], r["end"]],
                    seconds=r["end"] - r["start"],
                    text=canonical(r["text"]),
                    enrollment=reg["audio"],
                    enrollment_sha256=reg["sha256"],
                    source=wav.relative_to(ROOT).as_posix(),
                    source_sha256=digest,
                )
            )
    return pool


def pair_sources(pool: list[dict]):
    """One target per occupied duration bin. Use a distinct recording for every donor."""
    targets = []
    for owner in sorted({(x["session"], x["speaker"]) for x in pool}):
        own = [x for x in pool if (x["session"], x["speaker"]) == owner]
        for centre in (0.7, 1.5, 3.0):
            options = [x for x in own if duration_bin(x["seconds"]) == duration_bin(centre)]
            if options:
                targets.append(min(options, key=lambda x: (abs(x["seconds"] - centre), x["interval"])))
    used = {id(x) for x in targets}
    for t in targets:
        options = [
            x
            for x in pool
            if id(x) not in used and x["session"] != t["session"] and t["people"].isdisjoint(x["people"])
        ]
        c = min(options, key=lambda x: (abs(x["seconds"] - t["seconds"]), x["source"], x["interval"]))
        used.add(id(c))
        yield t, c



def use_far_field():
    """Isolate the matched far-field replication from the original checkpoints."""
    global LOCAL, PUBLIC, ROUTE_DIR, MANIFEST, ROUTES, PREDICTIONS
    LOCAL = LOCAL.with_name("dx01_matched_v1")
    PUBLIC = PUBLIC.with_name("controlled_far_field")
    ROUTE_DIR = LOCAL / "routed"
    MANIFEST = LOCAL / "manifest.json"
    ROUTES = LOCAL / "routes.json"
    PREDICTIONS = LOCAL / "predictions.json"


def far_field_rows(rows):
    """Retain whole pairs only when BOTH far-field counterparts pass before routing."""
    @lru_cache(None)
    def inspect_file(path):
        grid = path.with_suffix(".TextGrid")
        return (parse_textgrid(grid.read_text(encoding="utf-8-sig")),
                file_hash(path), file_hash(grid), sf.info(path).duration)

    @lru_cache(None)
    def candidate(source, speaker, a, b):
        path = (ROOT / source).with_name("DX01C01.wav")
        labels, digest, grid_hash, duration = inspect_file(path)
        own = [z for z in labels if z["speaker"] == speaker and canonical(z["text"])
               and abs(z["start"] - a) < .001 and abs(z["end"] - b) < .001]
        other = any(z["speaker"] != speaker and z["text"].strip()
                    and z["start"] < b + .1 and z["end"] > a - .1 for z in labels)
        valid = b <= duration and rms(read_slice(path, a, b)) >= 1e-6
        if len(own) != 1 or other or not valid:
            return None
        near = parse_textgrid((ROOT/source).with_suffix(".TextGrid").read_text(encoding="utf-8-sig"))
        original, = [z for z in near if z["speaker"] == speaker and z["start"] == a and z["end"] == b]
        if canonical(own[0]["text"]) != canonical(original["text"]):
            return None
        return path.relative_to(ROOT).as_posix(), digest, grid_hash

    result = []
    for original in rows:
        row = original.copy()
        for role in ("target", "competitor"):
            match = candidate(row[role+"_source"], row[role+"_speaker"], *row[role+"_interval"])
            if match is None:
                break
            row[role+"_source"], row[role+"_source_sha256"], row[role+"_grid_sha256"] = match
        else:
            result.append(row)
    if not result or len(result) != len(CONDITIONS)*len({x["pair_id"] for x in result}):
        raise ValueError("Incomplete far-field cohorts")
    return result


def build_manifest() -> list[dict]:
    rows = []
    for split in ("Eval1", "Eval2"):
        for index, (t, c) in enumerate(pair_sources(source_pool(split))):
            pair_id = f"{split.lower()}_{index:03d}"
            for condition in CONDITIONS:
                absent = condition == "competitor_only"
                row = dict(
                    example_id=f"{pair_id}_{condition}",
                    pair_id=pair_id,
                    split=split,
                    session=t["session"],
                    condition=condition,
                    duration_bin=duration_bin(t["seconds"]),
                    duration_seconds=(c if absent else t)["seconds"],
                    target_reference="" if absent else t["text"],
                    enrollment=t["enrollment"],
                    enrollment_sha256=t["enrollment_sha256"],
                )
                for name, item in (("target", t), ("competitor", c)):
                    for key in ("session", "speaker", "interval", "source", "source_sha256"):
                        row[f"{name}_{key}"] = item[key]
                rows.append(row)
    far = LOCAL.name == "dx01_matched_v1"
    if far:
        rows = far_field_rows(rows)
    LOCAL.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": {
            "version": 3 if far else 2,
            "rate": RATE,
            "conditions": list(CONDITIONS),
            "base": file_hash(BASE_CONFIG),
            "hard": file_hash(HARD_CONFIG),
            "fallback": raw_config(),
        },
        "examples": rows,
    }
    if MANIFEST.exists() and load_json(MANIFEST) != manifest:
        raise RuntimeError("Protocol or sources changed. Use a fresh local experiment directory.")
    dump_json(MANIFEST, manifest)
    return rows


def make_components(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    target = read_slice(ROOT / row["target_source"], *row["target_interval"])
    competitor = read_slice(ROOT / row["competitor_source"], *row["competitor_interval"])
    if row["condition"] == "competitor_only":
        out_len = len(competitor)
    else:
        out_len = len(target)

    def fit(x: np.ndarray, n: int) -> np.ndarray:
        y = np.zeros(n, dtype=np.float32)
        y[: min(n, len(x))] = x[:n]
        return y

    t = fit(target, out_len)
    c = fit(competitor, out_len)
    t_rms, c_rms = rms(t), rms(c)
    if min(t_rms, c_rms) < 1e-6:
        raise ValueError("Silent source")
    t = t / max(t_rms, 1e-8)
    c = c / max(c_rms, 1e-8)
    if row["condition"] == "target_only":
        t_gain, c_gain = 1.0, 0.0
    elif row["condition"] == "competitor_only":
        t_gain, c_gain = 0.0, 1.0
    elif row["condition"] == "overlap_0db":
        t_gain, c_gain = 1.0, 1.0
    elif row["condition"] == "overlap_minus6db":
        t_gain, c_gain = 1.0, 10 ** (-6.0 / 20.0)
    elif row["condition"] == "overlap_plus6db":
        t_gain, c_gain = 1.0, 10 ** (6.0 / 20.0)
    elif row["condition"] == "overlap_plus12db":
        t_gain, c_gain = 1.0, 10 ** (12.0 / 20.0)
    else:
        raise ValueError(row["condition"])
    t = t * t_gain
    c = c * c_gain
    mix = t + c
    peak = float(np.max(np.abs(mix), initial=0.0))
    common = 0.9 / peak if peak > 1e-8 else 1.0
    t = (t * common).astype(np.float32)
    c = (c * common).astype(np.float32)
    mix = (t + c).astype(np.float32)
    return (
        mix,
        t,
        c,
        {
            "target_gain_before_peak_norm": t_gain,
            "competitor_gain_before_peak_norm": c_gain,
            "target_rms_after_norm": rms(t),
            "competitor_rms_after_norm": rms(c),
            "peak_normalization": common,
        },
    )


def write_wave(path: Path, wave: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(wave, dtype=np.float32), RATE, subtype="FLOAT")


def run_routes(rows: list[dict], max_examples: int = 0) -> dict:
    patch_silero_jit_loader_for_windows_paths()
    base = load_json(BASE_CONFIG)
    hardc = load_json(HARD_CONFIG)
    rawc = raw_config()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Controlled source route phase requires CUDA")
    torch.set_num_threads(4)
    front = __import__("scripts.target_benchmark.frontends", fromlist=["LocalFrontends"]).LocalFrontends(
        base
    )
    saved = (
        load_json(ROUTES) if ROUTES.exists() else {"records": [], "manifest_sha256": file_hash(MANIFEST)}
    )
    if saved["manifest_sha256"] != file_hash(MANIFEST):
        raise RuntimeError("Stale routes")
    done = {r["example_id"] for r in saved.get("records", [])}
    pending = [r for r in rows if r["example_id"] not in done]
    if not pending and saved.get("complete"):
        return saved
    if max_examples:
        pending = pending[:max_examples]
    started = time.perf_counter()
    for idx, row in enumerate(pending, 1):
        mix, t, c, source_meta = make_components(row)
        route_started = time.perf_counter()
        hard, fallback, activity = route_pair(front, mix, ROOT / row["enrollment"], rawc, hardc)
        route_elapsed = time.perf_counter() - route_started
        if hard.shape != mix.shape or fallback.shape != mix.shape:
            raise ValueError("Routing changed waveform length")
        added_mask = (hard == 0) & (fallback != 0)
        if not np.array_equal(hard[~added_mask], fallback[~added_mask]):
            raise ValueError("Fallback changed samples outside the added region")
        e = source_energy(t, c, added_mask)
        added = fallback[added_mask].astype(np.float64)
        raw = mix[added_mask].astype(np.float64)
        gain = float(added @ raw / (raw @ raw)) if added.size else 0.0
        if not np.allclose(added, gain * raw, atol=1e-7, rtol=1e-5):
            raise ValueError("Unexpected signal in added region")
        if added.size and row["condition"].startswith("overlap"):
            for name, component in (("add_target", t), ("add_competitor", c)):
                isolated = hard.copy()
                isolated[added_mask] = component[added_mask] * gain
                write_wave(ROUTE_DIR / f"{row['example_id']}__{name}.wav", isolated)
        for name, wave in (
            ("raw", mix),
            ("oracle_target", t),
            ("hard_025", hard),
            ("fallback", fallback),
        ):
            write_wave(ROUTE_DIR / f"{row['example_id']}__{name}.wav", wave)
        rec = {
            **{
                k: row[k]
                for k in (
                    "example_id",
                    "split",
                    "session",
                    "condition",
                    "duration_seconds",
                    "duration_bin",
                    "target_reference",
                )
            },
            **source_meta,
            "sample_count": int(len(mix)),
            "route_activity_seconds": float(activity),
            "added_samples": int(np.count_nonzero(added_mask)),
            "added_seconds": float(np.count_nonzero(added_mask) / RATE),
            "added_fraction": float(np.mean(added_mask)),
            "added_target_component_energy": e["target_component_energy"] * gain**2,
            "added_competitor_component_energy": e["competitor_component_energy"] * gain**2,
            "added_cross_term_energy": e["cross_term_energy"] * gain**2,
            "added_mix_energy": float(added @ added),
            "added_target_si_sdr_db": (
                si_sdr(added, t[added_mask]) if row["condition"].startswith("overlap") else None
            ),
            "added_competitor_si_sdr_db": (
                si_sdr(added, c[added_mask]) if row["condition"].startswith("overlap") else None
            ),
            "added_source_target_share": e["target_power_share"],
            "added_source_competitor_share": e["competitor_power_share"],
            "mixture_target_si_sdr_db": si_sdr(mix, t),
            "mixture_competitor_si_sdr_db": si_sdr(mix, c),
            "peak_allocated_mib": float(torch.cuda.max_memory_allocated() / 2**20),
            "peak_reserved_mib": float(torch.cuda.max_memory_reserved() / 2**20),
            "route_seconds": float(route_elapsed),
        }
        saved.setdefault("records", []).append(rec)
        if idx % 20 == 0:
            dump_json(ROUTES, saved)
        if idx == 1 or idx % 20 == 0 or idx == len(pending):
            print(
                f"routed {idx}/{len(pending)} pending, total {len(saved['records'])}/{len(rows)}, elapsed {time.perf_counter()-started:.1f}s, peak alloc {rec['peak_allocated_mib']:.0f} MiB",
                flush=True,
            )
    saved["complete"] = len(saved.get("records", [])) == len(rows)
    saved["gpu"] = torch.cuda.get_device_name(0)
    saved["peak_allocated_mib"] = max(
        (r.get("peak_allocated_mib", 0) for r in saved.get("records", [])), default=0
    )
    saved["peak_reserved_mib"] = max(
        (r.get("peak_reserved_mib", 0) for r in saved.get("records", [])), default=0
    )
    saved["wall_seconds"] = saved.get("wall_seconds", 0.0) + float(time.perf_counter() - started)
    dump_json(ROUTES, saved)
    return saved


ADDITIONAL = ("add_target", "add_competitor", "repeat_hard", "repeat_fallback")


def methods_for(route: dict) -> tuple[str, ...]:
    if route["added_samples"] and route["condition"].startswith("overlap"):
        return METHODS + ADDITIONAL
    return METHODS


def checked_routes(rows: list[dict], route_data: dict) -> dict:
    routes = {r["example_id"]: r for r in route_data["records"]}
    if (
        not route_data.get("complete")
        or len(routes) != len(route_data["records"])
        or len(routes) != len(rows)
        or set(routes) != {r["example_id"] for r in rows}
        or route_data["manifest_sha256"] != file_hash(MANIFEST)
    ):
        raise ValueError("Missing, duplicate or stale routes")
    return routes


def run_decode(rows: list[dict], batch_size: int = 4) -> dict:
    from deployment.asr_engine import ASREngine

    base = load_json(BASE_CONFIG)
    engine = ASREngine(
        root=ROOT,
        attention=base["asr"]["attention"],
        max_new_tokens=base["asr"]["max_new_tokens"],
        chunk_mode=base["asr"]["chunk_mode"],
        chunk_seconds=base["asr"]["chunk_seconds"],
        chunk_overlap_seconds=base["asr"]["chunk_overlap_seconds"],
    )
    routes = checked_routes(rows, load_json(ROUTES))
    saved = (
        load_json(PREDICTIONS)
        if PREDICTIONS.exists()
        else {"records": [], "manifest_sha256": file_hash(MANIFEST), "batch_size": batch_size}
    )
    if saved["manifest_sha256"] != file_hash(MANIFEST) or saved["batch_size"] != batch_size:
        raise RuntimeError("Stale predictions")
    done = {(r["example_id"], r["method"]) for r in saved.get("records", [])}
    jobs = []
    for row in rows:
        for method in methods_for(routes[row["example_id"]]):
            if (row["example_id"], method) in done:
                continue
            waveform = {"repeat_hard": "hard_025", "repeat_fallback": "fallback"}.get(method, method)
            path = ROUTE_DIR / f"{row['example_id']}__{waveform}.wav"
            if not path.exists():
                raise FileNotFoundError(path)
            wave = sf.read(path, dtype="float32")[0]
            jobs.append((row, method, wave))
    if not jobs and saved.get("complete"):
        return saved
    started = time.perf_counter()
    for start in range(0, len(jobs), batch_size):
        group = jobs[start : start + batch_size]
        active = [x[2] for x in group if np.any(x[2])]
        got = iter(
            engine.transcribe_batch(active, ["Chinese"] * len(active), [""] * len(active))
            if active
            else []
        )
        for row, method, wave in group:
            pred = next(got) if np.any(wave) else {"silent_input": True}
            saved.setdefault("records", []).append(
                {
                    "example_id": row["example_id"],
                    "method": method,
                    "text": pred.get("text", ""),
                    "silent_input": pred.get("silent_input", False),
                    "batch_inference_seconds": float(pred.get("batch_inference_seconds", 0.0)),
                    "token_cap_hit": bool(pred.get("token_cap_hit", False)),
                }
            )
        if start % (batch_size * 20) == 0:
            dump_json(PREDICTIONS, saved)
            print(
                f"decoded {min(start + batch_size, len(jobs))}/{len(jobs)}, elapsed {time.perf_counter()-started:.1f}s",
                flush=True,
            )
    saved["complete"] = len(saved.get("records", [])) == sum(
        len(methods_for(r)) for r in routes.values()
    )
    saved["wall_seconds"] = saved.get("wall_seconds", 0.0) + float(time.perf_counter() - started)
    saved["peak_allocated_mib"] = float(engine.torch.cuda.max_memory_allocated() / 2**20)
    saved["peak_reserved_mib"] = float(engine.torch.cuda.max_memory_reserved() / 2**20)
    dump_json(PREDICTIONS, saved)
    return saved


def summarize(rows: list[dict], route_data: dict, pred_data: dict) -> tuple[list[dict], list[dict]]:
    routes = checked_routes(rows, route_data)
    preds = {(r["example_id"], r["method"]): r for r in pred_data.get("records", [])}
    expected = {(key, m) for key, route in routes.items() for m in methods_for(route)}
    if (
        not pred_data.get("complete")
        or pred_data["manifest_sha256"] != file_hash(MANIFEST)
        or len(preds) != len(pred_data["records"])
        or set(preds) != expected
    ):
        raise ValueError("Missing, duplicate or stale predictions")
    task_rows = []
    for row in rows:
        route = routes[row["example_id"]]
        ref = canonical(row["target_reference"])
        for method in methods_for(route):
            p = preds[row["example_id"], method]
            hyp = canonical(p.get("text", ""))
            counts = edit_counts(ref, hyp)
            task_rows.append(
                {
                    "example_id_hash": hashlib.sha256(row["example_id"].encode()).hexdigest()[:16],
                    "pair_id": row["pair_id"],
                    "session_id_hash": hashlib.sha256(
                        (row["split"] + row["session"]).encode()
                    ).hexdigest()[:16],
                    "split": row["split"],
                    "condition": row["condition"],
                    "duration_bin": row["duration_bin"],
                    "method": method,
                    "reference_units": counts["reference_units"],
                    "hypothesis_units": len(hyp),
                    "substitutions": counts["substitutions"],
                    "deletions": counts["deletions"],
                    "insertions": counts["insertions"],
                    "errors": counts["errors"],
                    "cer": (
                        counts["errors"] / counts["reference_units"]
                        if counts["reference_units"]
                        else None
                    ),
                    "nonempty_output": int(bool(hyp)),
                    "silent_input": int(p["silent_input"]),
                    "text_changed_vs_hard": int(
                        hyp != canonical(preds[row["example_id"], "hard_025"]["text"])
                    ),
                    "text_changed_vs_fallback": int(
                        hyp != canonical(preds[row["example_id"], "fallback"]["text"])
                    ),
                    "added_samples": route["added_samples"],
                    "added_mix_energy": route["added_mix_energy"],
                    "added_cross_term_energy": route["added_cross_term_energy"],
                    "added_seconds": route["added_seconds"],
                    "added_fraction": route["added_fraction"],
                    "added_target_component_energy": route["added_target_component_energy"],
                    "added_competitor_component_energy": route["added_competitor_component_energy"],
                    "target_power_share": route["added_source_target_share"],
                    "competitor_power_share": route["added_source_competitor_share"],
                    "added_target_si_sdr_db": route["added_target_si_sdr_db"],
                    "added_competitor_si_sdr_db": route["added_competitor_si_sdr_db"],
                    "mixture_target_si_sdr_db": route["mixture_target_si_sdr_db"],
                    "mixture_competitor_si_sdr_db": route["mixture_competitor_si_sdr_db"],
                    "route_activity_seconds": route["route_activity_seconds"],
                    "token_cap_hit": int(p.get("token_cap_hit", False)),
                }
            )
    groups = defaultdict(list)
    for r in task_rows:
        for split in (r["split"], "Pooled"):
            groups[(split, r["condition"], r["method"])].append(r)
    summary = []

    def statistic(items, key, fn=np.median):
        values = [r[key] for r in items if r[key] is not None and np.isfinite(r[key])]
        return float(fn(values)) if values else None

    for (split, condition, method), rr in sorted(groups.items()):
        refs = sum(r["reference_units"] for r in rr)
        errors = sum(r["errors"] for r in rr)
        absent = [r for r in rr if r["reference_units"] == 0]
        positive = [r for r in rr if r["added_seconds"] > 0]
        target_energy = sum(float(r["added_target_component_energy"]) for r in positive)
        competitor_energy = sum(float(r["added_competitor_component_energy"]) for r in positive)
        source_total = target_energy + competitor_energy
        summary.append(
            {
                "split": split,
                "condition": condition,
                "method": method,
                "examples": len(rr),
                "reference_units": refs,
                "substitutions": sum(r["substitutions"] for r in rr),
                "deletions": sum(r["deletions"] for r in rr),
                "insertions": sum(r["insertions"] for r in rr),
                "errors": errors,
                "cer": errors / refs if refs else None,
                "target_absent_nonempty_rate": (
                    sum(r["nonempty_output"] for r in absent) / len(absent) if absent else None
                ),
                "target_absent_output_units": (
                    sum(r["hypothesis_units"] for r in absent) if absent else 0
                ),
                "added_positive_examples": len(positive),
                "added_positive_rate": len(positive) / len(rr) if rr else None,
                "added_seconds_total": float(sum(r["added_seconds"] for r in positive)),
                "added_target_component_energy_total": target_energy,
                "added_competitor_component_energy_total": competitor_energy,
                "added_target_power_share_weighted": (
                    target_energy / source_total if source_total > 1e-14 else None
                ),
                "added_competitor_power_share_weighted": (
                    competitor_energy / source_total if source_total > 1e-14 else None
                ),
                "mean_target_power_share": statistic(positive, "target_power_share", np.mean),
                "mean_competitor_power_share": statistic(positive, "competitor_power_share", np.mean),
                "median_added_target_si_sdr_db": statistic(positive, "added_target_si_sdr_db"),
                "median_added_competitor_si_sdr_db": statistic(positive, "added_competitor_si_sdr_db"),
                "median_added_seconds": statistic(positive, "added_seconds"),
            }
        )
    return task_rows, summary


def paired_contrasts(tasks: list[dict]) -> list[dict]:
    """Only one row per mixture enters each contrast. Preserve shared denominators."""
    examples = defaultdict(dict)
    for t in tasks:
        examples[t["example_id_hash"]][t["method"]] = t
    groups = defaultdict(list)
    for item in examples.values():
        f = item["fallback"]
        if not f["condition"].startswith("overlap"):
            continue
        for split in (f["split"], "Pooled"):
            for condition in (f["condition"], "all_overlap"):
                groups[split, condition, "all"].append(item)
                if f["added_samples"]:
                    groups[split, condition, "added"].append(item)
    out = []
    for (split, condition, subset), cases in sorted(groups.items()):
        source = [c["fallback"] for c in cases]
        t = sum(c["added_target_component_energy"] for c in source)
        c = sum(c["added_competitor_component_energy"] for c in source)
        refs = sum(x["reference_units"] for x in source)
        record = dict(
            split=split,
            condition=condition,
            subset=subset,
            examples=len(cases),
            source_pairs=len({x["pair_id"] for x in source}),
            target_sessions=len({x["session_id_hash"] for x in source}),
            reference_units=refs,
            added_samples=sum(x["added_samples"] for x in source),
            target_energy_share=t / (t + c) if t + c else None,
            competitor_energy_share=c / (t + c) if t + c else None,
            competitor_dominant=sum((x["competitor_power_share"] or 0) > 0.5 for x in source),
        )
        for method in ("hard_025", "fallback", "add_target", "add_competitor"):
            if subset == "all" and method in ADDITIONAL:
                continue
            changes = [x[method]["errors"] - x["hard_025"]["errors"] for x in cases]
            record[method + "_errors"] = sum(x[method]["errors"] for x in cases)
            record[method + "_cer"] = record[method + "_errors"] / refs
            if method == "hard_025":
                continue
            for key in ("substitutions", "deletions", "insertions"):
                record[method + "_delta_" + key] = sum(
                    x[method][key] - x["hard_025"][key] for x in cases
                )
            record[method + "_improved"] = sum(d < 0 for d in changes)
            record[method + "_worsened"] = sum(d > 0 for d in changes)
            record[method + "_delta_pp"] = 100 * sum(changes) / refs
        out.append(record)
    return out


def session_omissions(tasks: list[dict]) -> list[dict]:
    """Retain all gains for each target session and omit one such cluster at a time."""
    out = []
    for key in sorted({x["session_id_hash"] for x in tasks}):
        others = [x for x in tasks if x["session_id_hash"] != key]
        for row in paired_contrasts(others):
            if row["split"] == "Pooled" and row["condition"] == "all_overlap":
                out.append({"omitted_target_session": key, **row})
    return out


def write_csv(filename: str, records: list[dict]) -> None:
    columns = list(dict.fromkeys(k for r in records for k in r))
    with (PUBLIC / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def publish(rows: list[dict], route_data: dict, pred_data: dict) -> None:
    tasks, summary = summarize(rows, route_data, pred_data)
    paired = paired_contrasts(tasks)
    fallback = [x for x in tasks if x["method"] == "fallback"]
    positive = [x for x in fallback if x["added_samples"]]
    for x in fallback:
        reconstructed = (
            x["added_target_component_energy"]
            + x["added_competitor_component_energy"]
            + x["added_cross_term_energy"]
        )
        if not np.isclose(reconstructed, x["added_mix_energy"], rtol=1e-5, atol=1e-10):
            raise ValueError("Added component energies fail closure")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    write_csv("controlled_source_task_metrics.csv", tasks)
    write_csv("controlled_source_summary.csv", summary)
    write_csv("controlled_source_paired.csv", paired)
    write_csv("controlled_source_omissions.csv", session_omissions(tasks))
    report = {
        "analysis": "Controlled source-attribution mixtures, independent-session protocol v2",
        "leave_one_target_session_out": "controlled_source_omissions.csv",
        "protocol": "Annotated solo intervals with 100 ms competitor guards from separate AISHELL-5 sessions with disjoint speaker IDs within split. Frozen Stage-7 routing and Qwen3-ASR-0.6B.",
        "source_energy": "Exact hard-zero to fallback-nonzero support. Energy shares divide summed gain-scaled component energies by their sum. Cross term reported separately. Local SI-SDR uses centered vectors restricted to added samples.",
        "interpretation": "Constructed components include residual cabin sound. Every source pair recurs across gains. CER and edit changes concern whole clips. These are exploratory synthetic controls.",
        "sessions": len({(r["split"], r["session"]) for r in rows}),
        "source_pairs": len({r["pair_id"] for r in rows}),
        "examples": len(rows),
        "waveform_tasks": len(tasks),
        "waveform_decodes": sum(1 - x["silent_input"] for x in tasks),
        "methods": list(METHODS),
        "conditions": list(CONDITIONS),
        "extra_methods_when_overlap_added": list(ADDITIONAL),
        "added_examples": len(positive),
        "added_seconds": sum(x["added_samples"] for x in positive) / RATE,
        "overlap_added": next(
            x
            for x in paired
            if x["subset"] == "added" and x["split"] == "Pooled" and x["condition"] == "all_overlap"
        ),
        "no_addition_text_mismatches": sum(
            x["text_changed_vs_hard"] for x in fallback if not x["added_samples"]
        ),
        "hard_redecode_text_mismatches": sum(
            x["text_changed_vs_hard"] for x in tasks if x["method"] == "repeat_hard"
        ),
        "fallback_redecode_text_mismatches": sum(
            x["text_changed_vs_fallback"] for x in tasks if x["method"] == "repeat_fallback"
        ),
        "token_cap_hits": sum(x["token_cap_hit"] for x in tasks),
        "batch_size": pred_data["batch_size"],
        "decode_peak_allocated_mib": pred_data["peak_allocated_mib"],
        "decode_peak_reserved_mib": pred_data["peak_reserved_mib"],
        "paired": "controlled_source_paired.csv",
        "route_complete": bool(route_data.get("complete")),
        "decode_complete": bool(pred_data.get("complete")),
        "route_gpu": route_data.get("gpu"),
        "route_peak_allocated_mib": route_data.get("peak_allocated_mib"),
        "route_peak_reserved_mib": route_data.get("peak_reserved_mib"),
        "route_wall_seconds": route_data.get("wall_seconds"),
        "decode_wall_seconds": pred_data.get("wall_seconds"),
        "manifest_sha256": file_hash(MANIFEST),
        "task_metrics": "controlled_source_task_metrics.csv",
        "summary": "controlled_source_summary.csv",
    }
    if LOCAL.name == "dx01_matched_v1":
        report["analysis"] = "Matched DX01C01 far-field remix v3"
        report["protocol"] += (" Keep source pairs with matching far-field labels, speaker, boundaries"
                               " within 1 ms, 100 ms solo guard and RMS >= 1e-6 for each DX01C01 excerpt."
                               " Both recorded noise tracks enter the mix. Enrollment stays near-field.")
    dump_json(PUBLIC / "controlled_source_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("manifest", "route", "decode", "publish", "all"), default="all")
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--far-field", action="store_true", help="Run matched DX01C01 replication in its own directory")
    args = ap.parse_args()
    if args.far_field:
        use_far_field()
    rows = build_manifest()
    if args.batch_size <= 0 or args.max_examples < 0:
        ap.error("Invalid batch size or example limit")
    if args.phase == "manifest":
        print(
            json.dumps(
                {"examples": len(rows), "conditions": list(CONDITIONS)}, ensure_ascii=False, indent=2
            )
        )
        return
    if args.phase in ("route", "all"):
        run_routes(rows, args.max_examples)
    if args.phase in ("decode", "all"):
        if not ROUTES.exists() or not load_json(ROUTES).get("complete"):
            raise RuntimeError("Complete route phase required before decode")
        run_decode(rows, args.batch_size)
    if args.phase in ("publish", "all"):
        route_data = load_json(ROUTES)
        pred_data = load_json(PREDICTIONS)
        if not route_data.get("complete") or not pred_data.get("complete"):
            raise RuntimeError("Complete routes and predictions required before publish")
        publish(rows, route_data, pred_data)


if __name__ == "__main__":
    main()
