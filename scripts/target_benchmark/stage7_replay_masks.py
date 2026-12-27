"""Rebuild private addition masks on CPU and compare with the archived audit."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.target_benchmark.stage7_added_sample_source_audit import (
    BASE_PATH, HARD_PATH, LOCAL_OUT, TASK_DIR, annotation_masks, count_composition,
    load_json, LocalFrontends, patch_silero_jit_loader_for_windows_paths, raw_config, route_pair,
)

MASK_DIR = TASK_DIR / 'audit_cpu_masks'


def get_tasks():
    existing = {r['task_key']: r for r in load_json(LOCAL_OUT)['rows']}
    for split in ('eval1', 'eval2'):
        for task in load_json(TASK_DIR / split / 'tasks.json'):
            if task['kind'] == 'conversation':
                prev = existing[task['split'] + ':' + task['source_id']]
                yield task, prev, MASK_DIR / (task['source_id'] + '.npz')


def counts_match(task, mask, prev):
    groups = count_composition(mask, *annotation_masks(task, len(mask)))
    return all(prev[k] == v for k, v in groups.items())


def main():
    import torch
    torch.set_num_threads(4)
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    patch_silero_jit_loader_for_windows_paths()
    frontend = LocalFrontends(load_json(BASE_PATH), device='cpu')
    c, hardc = raw_config(), load_json(HARD_PATH)
    start = time.monotonic()
    failures = 0
    i = 0
    for task, prev, path in get_tasks():
        if not prev['added_nonzero_samples'] or path.exists():
            continue
        raw_file = ROOT / task['audio']
        if hashlib.sha256(raw_file.read_bytes()).hexdigest() != task['audio_sha256']:
            raise ValueError('Task audio changed')
        raw, rate = sf.read(raw_file, dtype='float32')
        assert rate == 16000 and raw.ndim == 1
        enroll = task['registrations']['same_session']
        hard, fallback, _ = route_pair(frontend, raw, ROOT / enroll['audio'], c, hardc)
        mask = (hard == 0) & (fallback != 0)
        failures += int(not counts_match(task, mask, prev))
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, mask=mask)
        tmp.replace(path)
        i += 1
        if i < 4 or i % 10 == 0:
            print(f'{i} replays, {failures} mismatches, {time.monotonic()-start:.1f}s', flush=True)
    print(f'Completed {i} replays, {failures} mismatches')


if __name__ == '__main__':
    main()
