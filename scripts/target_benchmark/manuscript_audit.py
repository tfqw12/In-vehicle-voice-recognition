"""Audit published internal absence and CUDA summaries without exporting speech or text."""
from __future__ import annotations
import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scripts.target_benchmark.protocol import ROOT, canonical, dump_json, file_hash, load_json
from scripts.target_benchmark.analyze import write_csv

BASE = Path('results/public/target_speaker_v1')
METHODS = ('cosine_original', 'hard_025', 'raw_all_03', 'vad15_all_30', 'union')
LABELS = ('Hard 0.20', 'Hard 0.25', 'Fallback', 'Sensitive', 'Union')


def wilson(successes, total, z=1.959963984540054):
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError('Require a positive total and valid count')
    p = successes / total
    den = 1 + z*z/total
    center = (p + z*z/(2*total))/den
    half = z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))/den
    return [max(0., center-half), min(1., center+half)]


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def paired_binary(a, b):
    if set(a) != set(b):
        raise ValueError('Paired task rosters differ')
    return dict(both_nonempty=sum(a[k] and b[k] for k in a),
                only_a_nonempty=sum(a[k] and not b[k] for k in a),
                only_b_nonempty=sum(b[k] and not a[k] for k in a),
                both_empty=sum(not a[k] and not b[k] for k in a))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-waveforms', action='store_true')
    args = parser.parse_args()
    public = ROOT / BASE
    out = public / 'audit_20261226'
    rows = read_csv(public/'stage5/raw_followup/per_task_metrics.csv')
    rows += [r for r in read_csv(public/'stage5/low_vad_followup/per_task_metrics.csv')
             if r['method'] == 'vad15_all_30']
    rows += [r for r in read_csv(public/'stage6/internal/scores.csv') if r['method'] == 'union']
    absence, summary = {}, []
    for method, label in zip(METHODS, LABELS):
        rr = [r for r in rows if r['method'] == method and r['split'] == 'evaluation'
              and r['kind'] == 'target_absent' and r['registration'] == 'same_session']
        ids = [r['source_id'] for r in rr]
        if len(rr) != 48 or len(set(ids)) != 48:
            raise ValueError('Unexpected absence task roster')
        absence[method] = {r['source_id']: int(r['hypothesis_units']) > 0 for r in rr}
        count = sum(absence[method].values())
        chars = sum(int(r['hypothesis_units']) for r in rr)
        if any(int(r['reference_units']) != 0 or int(r['insertions']) != int(r['hypothesis_units']) for r in rr):
            raise ValueError('Absence scoring mismatch')
        summary.append(dict(method=method, label=label, tasks=48, nonempty=count,
                            nonempty_rate=count/48, output_characters=chars,
                            characters_per_clip=chars/48,
                            wilson95_low=wilson(count,48)[0], wilson95_high=wilson(count,48)[1]))
    pairs = [dict(method_a=a, method_b=b, **paired_binary(absence[a], absence[b]))
             for a,b in itertools.combinations(METHODS,2)]
    timing, timing_checks = [], []
    for suffix in ('raw_followup','low_vad_followup'):
        path = public/f'stage5/{suffix}/end_to_end_timing.json'
        d = load_json(path)
        groups = defaultdict(list)
        for r in d['records']:
            groups[r['method']].append(r)
            if r['peak_reserved_mb'] < r['peak_allocated_mb']:
                raise ValueError('CUDA peak ordering')
        for method, rr in groups.items():
            if suffix == 'low_vad_followup' and method != 'vad15_all_30':
                continue
            s = next(s for s in d['summary'] if s['method'] == method)
            for k in ('peak_allocated_mb','peak_reserved_mb'):
                if abs(s[k]-max(r[k] for r in rr)) > 1e-8:
                    raise ValueError('Timing reduction mismatch')
            def gib(r,k): return r[k]/1024
            peak = max(rr,key=lambda r:r['peak_allocated_mb'])
            timing.append(dict(method=method, requests=len(rr),
                allocated_min_gib=min(gib(r,'peak_allocated_mb') for r in rr),
                allocated_median_gib=float(np.median([gib(r,'peak_allocated_mb') for r in rr])),
                allocated_max_gib=max(gib(r,'peak_allocated_mb') for r in rr),
                reserved_max_gib=max(gib(r,'peak_reserved_mb') for r in rr),
                peak_audio_seconds=peak['audio_seconds'],
                max_within_request_slack_mib=max(r['peak_reserved_mb']-r['peak_allocated_mb'] for r in rr)))
        timing_checks.append(dict(file=path.relative_to(ROOT).as_posix(), sha256=file_hash(path),
                                  records=len(d['records']), summary_maxima_verified=True))
    phase = load_json(public/'audit_20261226/memory_phase_diagnostic.json')
    if phase['status'] != 'complete' or len(phase['records']) != phase['expected_requests']:
        raise ValueError('Incomplete phase diagnostic')
    phase_groups = defaultdict(list)
    for r in phase['records']:
        values = list(r['phase_peak_allocated_bytes'].values())
        if not values or r['peak_allocated_bytes'] != max(values) or r['peak_reserved_bytes'] < r['peak_allocated_bytes']:
            raise ValueError('Phase peak integrity check failed')
        phase_groups[r['method']].append(r)
    phase_summary = []
    for method, rr in sorted(phase_groups.items()):
        counts = defaultdict(int)
        for r in rr:
            for name in r['peak_phases']:
                counts[name] += 1
        allocated = [r['peak_allocated_bytes']/2**30 for r in rr]
        phase_summary.append(dict(method=method, requests=len(rr),
            allocated_min_gib=min(allocated), allocated_median_gib=float(np.median(allocated)),
            allocated_max_gib=max(allocated), reserved_max_gib=max(r['peak_reserved_bytes'] for r in rr)/2**30,
            peak_phase_counts='; '.join(f'{name}={count}' for name,count in sorted(counts.items()))))
    local = dict(status='skipped', scope='Public numeric audit only')
    if args.local_waveforms:
        import soundfile as sf
        predictions = {}
        for suffix, names in [('raw_followup',METHODS[:3]),('low_vad_followup',METHODS[3:4])]:
            for r in load_json(ROOT/f'results/local/target_speaker_v1/stage5/{suffix}/predictions_evaluation.json'):
                if r['method'] in names and r['kind'] == 'target_absent' and r['registration']=='same_session':
                    predictions[(r['source_id'],r['method'])] = r
        for r in load_json(ROOT/'results/local/target_speaker_v1/stage6/internal/predictions.json'):
            if r['kind'] == 'target_absent':
                predictions[(r['source_id'],'union')] = r
        comparisons = {pair:dict(waveform_identical=0, canonical_text_identical=0,
            changed_to_nonempty=0, changed_to_empty=0) for pair in itertools.combinations(METHODS,2)}
        public_counts = {(r['source_id'],r['method']):int(r['hypothesis_units']) for r in rows
                         if r['kind']=='target_absent' and r['split']=='evaluation' and r['registration']=='same_session'}
        for sid in sorted(absence['hard_025']):
            waves, texts = {}, {}
            for method in METHODS[:4]:
                r = predictions[(sid,method)]
                wave, sr = sf.read(ROOT/r['audio'],dtype='float32')
                if sr != 16000: raise ValueError('Sample rate')
                waves[method] = wave
                texts[method] = canonical(r['prediction'])
            waves['union'] = np.where(waves['raw_all_03'] != 0, waves['raw_all_03'], waves['vad15_all_30'])
            u = predictions.get((sid,'union'))
            texts['union'] = canonical(u['prediction']) if u else ''
            if u:
                uw, sr = sf.read(ROOT/u['audio'],dtype='float32')
                if sr != 16000 or not np.array_equal(uw,waves['union']): raise ValueError('Union waveform mismatch')
            elif np.any(waves['union']):
                raise ValueError('Missing nonzero union task')
            for method in METHODS:
                if len(texts[method]) != public_counts[(sid,method)]:
                    raise ValueError('Public and private output counts differ')
            for a,b in comparisons:
                c = comparisons[(a,b)]
                c['waveform_identical'] += int(np.array_equal(waves[a],waves[b]))
                c['canonical_text_identical'] += int(texts[a]==texts[b])
                c['changed_to_nonempty'] += int(not texts[a] and bool(texts[b]))
                c['changed_to_empty'] += int(bool(texts[a]) and not texts[b])
        local = dict(status='passed', tasks=48, public_private_unit_counts_verified=True,
            comparisons=[dict(method_a=a,method_b=b,**v) for (a,b),v in comparisons.items()],
            scope='Local PCM and canonical text compared. Only aggregate counts released. No decoding or threshold changes.')
    report = dict(date='2026-12-26', absence=summary, paired_absence=pairs,
        memory=timing, memory_phase=phase_summary, timing_checks=timing_checks, local_checks=local,
        uncertainty='Wilson intervals treat clips as independent. Clips share sessions and speakers. Intervals are descriptive and optimistic under clustering.',
        memory_scope='Historical whole-request allocator peaks with both models resident. Allocated and reserved maxima may occur at different instants. Windows sampled usage and CUDA peaks have distinct scopes.',
        script_sha256=file_hash(__file__))
    dump_json(out/'audit.json',report)
    write_csv(out/'absence_summary.csv',summary)
    write_csv(out/'memory_summary.csv',timing)
    write_csv(out/'memory_phase_summary.csv',phase_summary)
    write_csv(out/'absence_pairs.csv',pairs)
    lines=['# Internal absence and allocator audit','', 'The frozen evaluation outputs were audited on 2026-12-26. No thresholds were changed.','',
           '| Method | Nonempty / 48 | Output characters | Characters / clip | Descriptive Wilson 95% |',
           '| --- | --- | --- | --- | --- |']
    for r in summary:
        lines.append(f"| {r['label']} | {r['nonempty']}/48 | {r['output_characters']} | {r['characters_per_clip']:.2f} | {100*r['wilson95_low']:.1f}–{100*r['wilson95_high']:.1f}% |")
    lines += ['',report['uncertainty'],'','## Paired and waveform checks','',f"Local verification status is {local['status']}."]
    if args.local_waveforms:
        for p in local['comparisons']:
            if p['method_a']=='hard_025':
                lines.append(f"- {p['method_b']} versus hard_025 has {p['waveform_identical']}/48 identical waveforms and {p['canonical_text_identical']}/48 identical normalized transcripts.")
    lines += ['','## Memory interpretation','',report['memory_scope'],
              'Each displayed maximum is recomputed from 12 individual records. Record-level minima and medians are released alongside maxima. Model residency, shared extraction and uncached feature computation contribute to all methods. The separate 24-request phase diagnostic retains the maximum counter from every phase within each full request.']
    lines += ['', '| Method | Requests | Allocated min / median / max (GiB) | Reserved max (GiB) | Peak phase counts |', '| --- | ---: | --- | ---: | --- |']
    for r in phase_summary:
        lines.append(f"| {r['method']} | {r['requests']} | {r['allocated_min_gib']:.2f} / {r['allocated_median_gib']:.2f} / {r['allocated_max_gib']:.2f} | {r['reserved_max_gib']:.2f} | {r['peak_phase_counts']} |")
    lines.append('')
    out.mkdir(parents=True,exist_ok=True)
    (out/'report.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    import json
    main()
