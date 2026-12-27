"""Replay only the changed Dev waveform pairs with identical Qwen batch membership."""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.target_benchmark.dev_segment_router import CONFIG, LOCAL, PUBLIC, ROOT
from scripts.target_benchmark.protocol import canonical, dump_json, file_hash, load_json
from scripts.target_benchmark.stage2 import canonical_batches, score_row
from scripts.target_benchmark.stage6 import summarize
from scripts.target_benchmark.analyze import paired_bootstrap


def waveform(task):
    signal, sr = sf.read(ROOT/task['audio'], dtype='float32')
    if sr != 16000 or signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError('Invalid audio')
    return signal


def main():
    if 'GPU_RUN' in os.environ:
        monitor = ROOT/'tmp/gpu_experiments'/os.environ['GPU_RUN']
        (monitor/'worker.pid').write_text(str(os.getpid()), encoding='ascii')
    import torch
    from deployment.asr_engine import ASREngine

    cfg = load_json(ROOT/load_json(CONFIG)['base_config'])
    report = load_json(PUBLIC/'report.json')
    coverage = load_json(LOCAL/'inference/inference_coverage.json')
    baseline_path = LOCAL.parent/'stage5/raw_followup/predictions_evaluation.json'
    if file_hash(baseline_path) != report['baseline_sha256']:
        raise ValueError('Source changed')
    base = {t['source_id']:t for t in load_json(baseline_path) if
            t['registration']=='same_session' and t['method']=='raw_all_03' and t['kind']=='conversation'}
    changed = {t['cache_key']:t for t in load_json(LOCAL/'predictions.json')}
    expected = report['routing']
    if (len(changed) != expected['fresh_tasks'] or expected['new_zero'] or expected['reused_hard']
            or any(t['source_id'] not in base for t in changed.values())):
        raise ValueError('Expected novel conversation inputs only')
    for folder, key in [(ROOT, 'engine_sha256'), (ROOT/'models/qwen3-asr-0.6b-hf', 'source_models_sha256')]:
        for name, digest in coverage[key].items():
            if file_hash(folder/name) != digest:
                raise ValueError('Model or engine changed')
    refs = {e['id']:e for e in load_json(ROOT/cfg['data_dir']/'examples.json')}
    settings = cfg['asr']
    engine = ASREngine(root=ROOT, attention=settings['attention'], max_new_tokens=settings['max_new_tokens'],
                       chunk_mode=settings['chunk_mode'], chunk_seconds=settings['chunk_seconds'],
                       chunk_overlap_seconds=settings['chunk_overlap_seconds'])
    groups = canonical_batches(changed)
    engine.transcribe_batch([waveform(groups[0][0][1])], ['Chinese'], [''])
    names = ('raw_all_03', 'segment_ensemble')
    hypotheses = {name: {sid:t['prediction'] for sid,t in base.items()} for name in names}
    mismatches = dict.fromkeys(names, 0)
    caps = dict.fromkeys(names, 0)
    for batch in groups:
        for name in names:
            tasks = [base[t['source_id']] if name==names[0] else t for _, t in batch]
            results = engine.transcribe_batch([waveform(t) for t in tasks], ['Chinese']*len(batch), ['']*len(batch))
            for t, result in zip(tasks, results, strict=True):
                hypotheses[name][t['source_id']] = result['text']
                mismatches[name] += int(canonical(t['prediction']) != canonical(result['text']))
                caps[name] += int(result['token_cap_hit'])
        print('Replayed batch pair', len(batch), flush=True)
    scores = {name:[score_row(dict(t, method=name), hypotheses[name][sid], refs[sid])
                    for sid, t in sorted(base.items())] for name in names}
    summary = summarize(scores[names[0]] + scores[names[1]])
    # Only conversation scores were replayed. Omit control fields for this sensitivity check.
    for values in summary.values():
        for k in list(values):
            if k.startswith(('target_absent', 'synthetic_silence')):
                del values[k]
    boot = paired_bootstrap(scores[names[0]], scores[names[1]], 'session', 20000, 42)
    boot['direction'] = 'matched replay segment ensemble minus matched replay standard fallback'
    audit = dict(scope='Dev conversations only. Decode both versions of each changed waveform in the same batch order. Share archived outputs for unchanged signals.',
                 batches=[len(group) for group in groups], changed_normalized_transcripts_vs_archive=mismatches,
                 token_cap_hits=caps, conversations=summary, paired=boot, asr_signature=coverage['signature'],
                 script_sha256=file_hash(Path(__file__)), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    dump_json(PUBLIC/'paired_replay.json', audit)
    print('Paired check', mismatches, boot)


if __name__ == '__main__':
    main()
