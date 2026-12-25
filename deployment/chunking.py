"""Contiguous offline audio segmentation with an optional low-energy boundary search."""
import math
import numpy as np


def plan_chunks(wave, seconds=15.0, mode='fixed', sample_rate=16000, overlap_seconds=1.0):
    wave = np.asarray(wave)
    if (wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all() or
            not math.isfinite(seconds) or not 2 <= seconds <= 20 or
            sample_rate < 1 or mode not in ('fixed', 'energy', 'overlap') or
            not math.isfinite(overlap_seconds) or not 0 <= overlap_seconds < seconds):
        raise ValueError('Use finite mono audio, 2-20 second chunks and fixed/energy/overlap mode')
    size = int(seconds * sample_rate)
    spans, start = [], 0
    while start < len(wave):
        end = min(len(wave), start + size)
        if mode == 'energy' and end < len(wave):
            # Examine trailing two seconds. Keep every sample, including silence.
            window = max(1, int(.1 * sample_rate))
            stride = max(1, int(.02 * sample_rate))
            lower = max(start + int(seconds * .6 * sample_rate), end - 2*sample_rate)
            candidates = np.arange(lower, end+1, stride, dtype=np.int64)
            powers = np.asarray([np.mean(np.square(wave[max(start, p-window):p].astype(np.float64)))
                                 for p in candidates])
            # Resolve equal minima toward the latest position to avoid needless tiny chunks.
            end = int(candidates[np.flatnonzero(powers <= powers.min() + 1e-15)[-1]])
        spans.append((start, end))
        if end == len(wave):
            break
        start = end - int(overlap_seconds * sample_rate) if mode == 'overlap' else end
    # Preserve the legacy sub-second tail merge. Longest resulting chunk is < seconds+1.
    tail_new_samples = spans[-1][1] - (spans[-2][1] if mode == 'overlap' and len(spans)>1 else spans[-1][0])
    if len(spans) > 1 and tail_new_samples < sample_rate:
        if spans[-1][1]-spans[-2][0] <= size+sample_rate:
            spans[-2] = (spans[-2][0], spans[-1][1])
            spans.pop()
    return spans


def merge_overlapping_texts(texts, language, max_units=24):
    """Exact normalized suffix/prefix match within a bounded overlap region.

    Chinese compares individual alphanumeric characters. Other languages compare
    words. Original output spelling and punctuation are preserved. Returns an audit
    log so removals remain inspectable. This heuristic has no word timestamps.
    """
    import re
    import unicodedata
    chinese = str(language).lower() in ('zh', 'chinese')
    def units(text):
        if chinese:
            return [(unicodedata.normalize('NFKC', c).casefold(), i, i+1)
                    for i,c in enumerate(text) if c.isalnum()]
        return [(unicodedata.normalize('NFKC', m.group()).casefold(), m.start(), m.end())
                for m in re.finditer(r"\w+(?:['’-]\w+)*", text)]
    merged = ''
    edits = []
    for index, text in enumerate(texts):
        text = text.strip()
        left, right = units(merged), units(text)
        limit = min(max_units, len(left), len(right))
        match = 0
        minimum = 2 if chinese else 1
        for n in range(limit, minimum-1, -1):
            if [x[0] for x in left[-n:]] == [x[0] for x in right[:n]]:
                match = n
                break
        removed = ''
        if match:
            cut = right[match][1] if match < len(right) else len(text)
            removed, text = text[:cut], text[cut:]
        edits.append(dict(chunk_index=index, matched_units=match, removed_prefix=removed))
        if text:
            merged += ('' if chinese or not merged else ' ') + text
    return merged, edits
