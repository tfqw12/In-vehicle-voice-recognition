"""Exploratory Dev-only segment routing over the immutable hard and fallback outputs.

Run with python -m scripts.target_benchmark.dev_segment_router in the benchmark
CUDA environment. Features, waveform tasks and ASR cache stay under results/local.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from scripts.target_benchmark.analyze import paired_bootstrap, write_csv
from scripts.target_benchmark.protocol import ROOT, dump_json, file_hash, load_json
from scripts.target_benchmark.stage2 import (FEATURES, choose_cut, partition, probability_metrics,
                                            read_dataset, score_row, validate_split)
from scripts.target_benchmark.stage6 import decode, make_task, summarize

CONFIG = ROOT / 'configs/target_speaker_stage2.json'
LOCAL = ROOT / 'results/local/target_speaker_v1/dev_segment_router'
PUBLIC = ROOT / 'results/public/target_speaker_v1/dev_segment_router'
SEEDS = tuple(range(55, 65))
EPOCHS = 250
BATCH = 200


def utc():
    return datetime.now(timezone.utc).isoformat()


def segments(rows, x, occupancy, cfg):
    """Pool at most two adjacent central spans within one example, retaining the tail."""
    feats, labels, parts, examples = [], [], [], {}
    for row in rows:
        if row['registration'] != 'same_session':
            continue
        sid, part = row['source_id'], row['partition']
        if sid in examples or part != partition(row['session'], cfg):
            raise ValueError('Duplicate example or invalid split')
        spans = np.asarray(row['spans'])
        if len(spans) != row['end'] - row['start'] or not np.allclose(spans[:-1, 1], spans[1:, 0]):
            raise ValueError('Invalid central frame grid')
        blocks = []
        for i in range(0, len(spans), 2):
            bounds = spans[i:i + 2]
            weights = bounds[:, 1] - bounds[:, 0]
            if min(weights) <= 0:
                raise ValueError('Empty span')
            offset = row['start'] + i
            idx = slice(offset, offset + len(bounds))
            blocks.append((len(labels), bounds[0, 0], bounds[-1, 1]))
            feats.append(np.r_[np.average(x[idx], 0, weights), x[idx].max(0)])
            labels.append(np.average(occupancy[idx], weights=weights) >= cfg['frame_positive_occupancy'])
            parts.append(part if part != 'evaluation' else row['subset'])
        examples[sid] = (part, blocks)
    return np.array(feats), np.array(labels, dtype=int), np.array(parts), examples


def fit(x, y, parts, cfg):
    import torch
    from torch import nn
    from sklearn.linear_model import LogisticRegression
    from scipy.special import expit

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA device required for the training experiment')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, cal = parts == 'fit', parts == 'calibration'
    if set(parts) != {'fit', 'calibration', 'internal_eval1', 'internal_eval2'}:
        raise ValueError('Check Dev partitions')
    mu, sd = x[train].mean(0), x[train].std(0)
    sd[sd < 1e-8] = 1.0
    xx = torch.tensor((x-mu)/sd, dtype=torch.float32, device='cuda')
    yy = torch.tensor(y[train], dtype=torch.float32, device='cuda')
    xf = xx[torch.tensor(train, device='cuda')]
    calibrated, raw, timings = [], [], []
    for seed in SEEDS:
        print('Fit start', seed, utc(), flush=True)
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        model = nn.Sequential(nn.Linear(x.shape[1], 16), nn.ReLU(), nn.Linear(16, 1)).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(EPOCHS):
            order = torch.randperm(len(xf), device='cuda')
            for ids in order.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                z = model(xf[ids]).flatten()
                loss = nn.functional.binary_cross_entropy_with_logits(z, yy[ids])
                l2 = sum(layer.weight.square().sum() for layer in model if isinstance(layer, nn.Linear))
                (loss + 0.01 * l2 / (2 * len(xf))).backward()
                optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        with torch.inference_mode():
            logits = model(xx).cpu().numpy().astype(float)
        platt = LogisticRegression(C=1, max_iter=1000).fit(logits[cal], y[cal])
        raw.append(expit(logits[:, 0]))
        calibrated.append(platt.predict_proba(logits)[:, 1])
        timings.append(dict(seed=seed, fit_seconds=elapsed,
                            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        print('Fit complete', seed, utc(), timings[-1], flush=True)
    # The ensemble and operating point are fixed before inspecting internal scores.
    mean = np.mean(calibrated, axis=0)
    grid = [0.0] + cfg['threshold_grid']
    threshold, _ = choose_cut(y[cal], mean[cal], grid, cfg['minimum_calibration_recall'])
    report = dict(scope='Exploratory AISHELL-5 Dev only. Same-session enrollment. No official Eval1 or Eval2 inputs.',
                  features='Duration-weighted means and maxima of 12 frozen features within pairs of central frames. Keep final singletons.',
                  label='Duration-weighted target occupancy at least 0.25',
                  training=dict(seeds=list(SEEDS), epochs=EPOCHS, batch=BATCH, scaler='fit only',
                                model='24-16-1 ReLU MLP', optimizer='Adam lr=0.001', l2_alpha=0.01,
                                gpu=torch.cuda.get_device_name(), torch=torch.__version__, per_seed=timings),
                  counts={s:int((parts == s).sum()) for s in sorted(set(parts.tolist()))},
                  decision='Mean of ten separate Platt probabilities (C=1). Maximize specificity at >=95% calibration recall. Tie break by F2 then lower threshold. Retain fallback above or at threshold, otherwise use hard 0.25.',
                  calibration_grid=grid, threshold=threshold,
                  calibration_recall=float((mean[cal & (y == 1)] >= threshold).mean()))
    dump_json(LOCAL/'policy.json', report)
    np.savez(LOCAL/'scores.npz', raw=raw, platt=calibrated)
    metrics = []
    for name, scores in [('raw', raw), ('platt', calibrated)]:
        for seed, p in zip([*SEEDS, 'ensemble'], [*scores, np.mean(scores, axis=0)]):
            for group in ('both', 'internal_eval1', 'internal_eval2'):
                m = np.isin(parts, ['internal_eval1', 'internal_eval2']) if group == 'both' else parts == group
                row = dict(seed=seed, mapping=name, dev_pair=group, **probability_metrics(y[m], p[m]))
                if name == 'platt' and seed == 'ensemble':
                    row.update(recall=float((p[m & (y == 1)] >= threshold).mean()),
                               false_positive_rate=float((p[m & (y == 0)] >= threshold).mean()))
                else:
                    row.update(recall=None, false_positive_rate=None)
                metrics.append(row)
    write_csv(PUBLIC/'probability_metrics.csv', metrics)
    return mean, report


def route(hard, fallback, blocks, posterior, cut, rate=16000):
    if hard.ndim != 1 or hard.shape != fallback.shape or not np.isfinite([hard, fallback]).all():
        raise ValueError('Invalid input waveforms')
    if np.any((hard != 0) & (hard != fallback)):
        raise ValueError('Protected samples changed')
    routed = hard.copy()
    end = 0
    for index, start_sec, end_sec in blocks:
        if round(start_sec*rate) != end or not np.isfinite(posterior[index]):
            raise ValueError('Discontinuous segment grid or invalid probability')
        start, end = end, round(end_sec*rate)
        if posterior[index] >= cut:
            routed[start:end] = fallback[start:end]
    if end != len(routed):
        raise ValueError('Grid does not cover the signal')
    return routed


def evaluate(records, examples, p, threshold):
    sources = LOCAL.parent / 'stage5/raw_followup/predictions_evaluation.json'
    groups = {}
    for task in load_json(sources):
        if task['registration'] == 'same_session' and task['method'] in ('hard_025', 'raw_all_03'):
            groups.setdefault(task['source_id'], {})[task['method']] = task
    if len(groups) != 264 or set(groups) != {s for s, (part, _) in records.items() if part == 'evaluation'}:
        raise ValueError('Unexpected internal Dev roster')
    config = dict(local_dir=LOCAL.relative_to(ROOT).as_posix(), base_config='configs/target_speaker_v1.json',
                  public_dir=(LOCAL/'inference').relative_to(ROOT).as_posix())
    pending, routed_tasks, text, scores = [], {}, {}, []
    counts = dict(reused_fallback=0, reused_hard=0, new_zero=0, fresh_tasks=0,
                  added_samples=0, kept_added_samples=0)
    for sid, group in sorted(groups.items()):
        hard_task, fallback_task = group['hard_025'], group['raw_all_03']
        for task in (hard_task, fallback_task):
            scores.append(score_row(task, task['prediction'], examples[sid]))
        hard, rate = sf.read(ROOT/hard_task['audio'], dtype='float32')
        fallback, rate2 = sf.read(ROOT/fallback_task['audio'], dtype='float32')
        if rate != 16000 or rate2 != rate:
            raise ValueError('Sampling rate mismatch')
        out = route(hard, fallback, records[sid][1], p, threshold)
        counts['added_samples'] += int(np.count_nonzero(fallback != hard))
        counts['kept_added_samples'] += int(np.count_nonzero(out != hard))
        meta = {k: fallback_task[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
        routed_tasks[sid] = dict(meta, method='segment_ensemble')
        if np.array_equal(out, fallback):
            text[sid] = fallback_task['prediction']
            counts['reused_fallback'] += 1
        elif np.array_equal(out, hard):
            text[sid] = hard_task['prediction']
            counts['reused_hard'] += 1
        elif not np.any(out):
            text[sid] = ''
            counts['new_zero'] += 1
        else:
            pending.append(make_task(LOCAL, meta, 'segment_ensemble', out))
            counts['fresh_tasks'] += 1
    print('Routing', counts, flush=True)
    if pending:
        pred = decode(config, pending)
        prior = load_json(PUBLIC.parent/'stage5/raw_followup/inference_coverage.json')
        current = load_json(LOCAL/'inference/inference_coverage.json')
        if prior['signature'] != current['signature'] or current['missing']:
            raise ValueError('ASR signature or coverage mismatch')
        for task in pending:
            text[task['source_id']] = pred[task['id']]
    for sid, task in routed_tasks.items():
        scores.append(score_row(task, text[sid], examples[sid]))
    summary = summarize(scores)
    for key in ('hard_025', 'raw_all_03'):
        if summary[key] != load_json(PUBLIC.parent/'stage6/internal/results.json')['summary'][key]:
            raise ValueError('Dev baseline drift')
    def conversations(method):
        return [r for r in scores if r['kind']=='conversation' and r['method']==method]
    comparison = paired_bootstrap(conversations('raw_all_03'), conversations('segment_ensemble'), 'session', 20000, 42)
    comparison['direction'] = 'segment ensemble minus standard fallback'
    audit = []
    for idx, session in enumerate(sorted({r['session'] for r in scores}), 1):
        by_session = summarize([r for r in scores if r['session'] == session])
        audit.append(dict(dev_session=idx, fallback_cer=by_session['raw_all_03']['cer'],
                          segment_cer=by_session['segment_ensemble']['cer'],
                          characters=by_session['raw_all_03']['reference_units']))
    write_csv(PUBLIC/'paired_sessions.csv', audit)
    return dict(asr=summary, paired=comparison, routing=counts, baseline_sha256=file_hash(sources))


def main():
    if 'GPU_RUN' in os.environ:
        monitor = ROOT/'tmp/gpu_experiments'/os.environ['GPU_RUN']
        (monitor/'worker.pid').write_text(str(os.getpid()), encoding='ascii')
    print('Dev segment router', utc(), flush=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    cfg = load_json(CONFIG)
    base = load_json(ROOT/cfg['base_config'])
    examples = load_json(ROOT/base['data_dir']/'examples.json')
    validate_split(cfg, examples)
    folder = ROOT/cfg['local_dir']
    dataset, x, _, occ = read_dataset(folder)
    if dataset['features'] != FEATURES:
        raise ValueError('Unknown feature set')
    LOCAL.mkdir(exist_ok=True, parents=True)
    PUBLIC.mkdir(exist_ok=True, parents=True)
    inputs = {path.name:file_hash(path) for path in (CONFIG, folder/'frames.npz', folder/'dataset.json', Path(__file__))}
    a, b, parts, records = segments(dataset['rows'], x, occ, cfg)
    if (LOCAL/'fit_complete.json').exists() and load_json(LOCAL/'fit_complete.json') == inputs:
        report = load_json(LOCAL/'policy.json')
        with np.load(LOCAL/'scores.npz') as z:
            p = z['platt'].mean(0)
    else:
        p, report = fit(a, b, parts, cfg)
        dump_json(LOCAL/'fit_complete.json', inputs)
    report.update(evaluate(records, {e['id']:e for e in examples}, p, report['threshold']))
    report['sha256'] = inputs
    dump_json(PUBLIC/'report.json', report)
    print('Complete', utc(), report['asr'], report['paired'], flush=True)


if __name__ == '__main__':
    main()
