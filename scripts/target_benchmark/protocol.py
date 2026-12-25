"""Deterministic protocol utilities with CPU-only dependencies."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scripts.evaluate import normalize

ROOT = Path(__file__).resolve().parents[2]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def canonical(text):
    return normalize(text).replace(" ", "")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def merge_intervals(intervals):
    merged = []
    for a, b in sorted(intervals, key=lambda pair: (float(pair[0]), float(pair[1]))):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([float(a), float(b)])
    return merged


def intersection_seconds(intervals, start, end):
    return sum(max(0., min(b, end) - max(a, start)) for a, b in merge_intervals(intervals))


def mask_audio(wave, intervals, rate=16000):
    result = np.zeros_like(wave)
    for start, end in merge_intervals(intervals):
        a, b = max(0, round(start * rate)), min(len(wave), round(end * rate))
        if b > a:
            result[a:b] = wave[a:b]
    return result


def evenly_select(rows, count):
    if len(rows) <= count:
        return list(rows)
    return [rows[i] for i in np.linspace(0, len(rows) - 1, count).round().astype(int)]


def assign_splits(sessions, development_speakers):
    """Group connected sessions so that every speaker belongs to one split."""
    development = set(development_speakers)
    changed = True
    while changed:
        changed = False
        for row in sessions:
            speakers = set(row["speakers"])
            if speakers & development and not speakers <= development:
                development |= speakers
                changed = True
    result = {row["session"]: "development" if set(row["speakers"]) & development else "evaluation" for row in sessions}
    groups = {split: {s for row in sessions if result[row["session"]] == split for s in row["speakers"]} for split in ("development", "evaluation")}
    if groups["development"] & groups["evaluation"]:
        raise ValueError("Speaker-disjoint split validation failed")
    if not all(groups.values()):
        raise ValueError("Both development and evaluation require speakers")
    return result


def conversation_windows(rows, duration, reserve, desired):
    """Cut at global annotation gaps, retaining every intersected voiced interval."""
    active = merge_intervals([(x["start"], x["end"]) for x in rows if canonical(x["text"])])
    cuts = [max(0., reserve)]
    # Start after any utterance crossing the reserved boundary.
    for a, b in active:
        if a < reserve < b:
            cuts[0] = b
    for (_, left), (right, _) in zip(active, active[1:]):
        cut = (left + right) / 2
        if cut > cuts[0] and cut - cuts[-1] >= desired and right - left >= .04:
            cuts.append(cut)
    if duration - cuts[-1] >= 2:
        cuts.append(duration)
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if 2 <= b-a <= 45]


def positive_f1(labels, predictions):
    labels, predictions = np.asarray(labels, bool), np.asarray(predictions, bool)
    tp = int(np.sum(labels & predictions))
    fp = int(np.sum(~labels & predictions))
    fn = int(np.sum(labels & ~predictions))
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.


def choose_threshold(rows, grid):
    if not rows or any(x["split"] != "development" for x in rows):
        raise ValueError("Threshold selection requires development rows only")
    labels = [x["label"] for x in rows]
    if len(set(labels)) < 2:
        raise ValueError("Threshold selection requires positive and negative examples")
    values = [{"threshold": float(t), "f1": positive_f1(labels, [x["score"] >= t for x in rows])} for t in grid]
    best = max(values, key=lambda x: (x["f1"], x["threshold"]))
    return {"selected": best["threshold"], "selection_metric": "development window positive-class F1", "candidates": values, "examples": len(rows)}


def edit_alignment(reference, hypothesis):
    """Levenshtein alignment matching evaluate.edit_counts tie order S, D, I."""
    reference, hypothesis = canonical(reference), canonical(hypothesis)
    n, m = len(reference), len(hypothesis)
    dp = np.zeros((n+1, m+1), np.int32)
    dp[:, 0], dp[0, :] = np.arange(n+1), np.arange(m+1)
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i,j] = min(dp[i-1,j-1] + (reference[i-1] != hypothesis[j-1]), dp[i-1,j]+1, dp[i,j-1]+1)
    result = []
    i, j = n, m
    while i or j:
        if i and j and dp[i,j] == dp[i-1,j-1] + (reference[i-1] != hypothesis[j-1]):
            result.append(("equal" if reference[i-1] == hypothesis[j-1] else "substitution", i-1, j-1))
            i -= 1; j -= 1
        elif i and dp[i,j] == dp[i-1,j]+1:
            result.append(("deletion", i-1, None)); i -= 1
        else:
            result.append(("insertion", i, j-1)); j -= 1
    return list(reversed(result))


def percentile(values, p):
    return float(np.percentile(values, p)) if values else None
