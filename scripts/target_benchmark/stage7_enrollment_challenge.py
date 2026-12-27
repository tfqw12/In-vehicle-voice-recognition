"""Post-hoc enrollment-coverage challenge with frozen routing and recognition.

Only individually eligible targets from the eleven pair-excluded sessions are
scored. Missing enrollment remains a recorded request-for-enrollment outcome.
Original Eval1/Eval2 manifests and scores are left unchanged.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.target_benchmark.protocol import canonical, dump_json, file_hash, load_json
from scripts.target_benchmark.stage7_prepare import extract_sessions, build_tasks
from scripts.target_benchmark.stage7_benchmark import route_pair, patch_silero_jit_loader_for_windows_paths, summarize
from scripts.target_benchmark.stage5_raw import config as raw_config
from scripts.target_benchmark.frontends import LocalFrontends
from scripts.evaluate import edit_counts

LOCAL = ROOT / 'results/local/target_speaker_v1/stage7/enrollment_challenge'
PUBLIC = ROOT / 'results/public/target_speaker_v1/stage7'
METHODS = ('hard_025', 'raw_all_03', 'raw_all_03_presence_gate')


def prepare():
    LOCAL.mkdir(parents=True, exist_ok=True)
    protocol = {
        'analysis': 'Post-hoc participant-level enrollment-coverage challenge',
        'recorded_utc': datetime.now(timezone.utc).isoformat(),
        'eligibility': 'Use every target with >=1.0 s eligible solo enrollment in first 90 s from sessions excluded by the both-participants rule.',
        'missing_enrollment_action': 'Request additional enrollment and release no transcript for the unavailable target.',
        'task_sampling': 'Original Stage 7 eight conversation windows per session and up to two absence controls per eligible target, unchanged sampling code.',
        'comparison': list(METHODS),
        'routing_and_decoder': 'Frozen Stage 7 Qwen settings, no threshold fitting or selection. Only same-session enrollment is evaluated.',
        'reporting': 'Report added sessions separately, then participant-eligible coverage across all 36 sessions. Original locked estimates remain unchanged.',
        'status': 'specified before challenge recognition',
    }
    pp = LOCAL / 'protocol.json'
    if pp.exists():
        existing = load_json(pp)
        for k, v in protocol.items():
            if k != 'recorded_utc' and existing[k] != v:
                raise ValueError('Challenge protocol changed after preparation')
    else:
        dump_json(pp, protocol)
    tasks = []
    excluded = []
    records = []
    for split in ('Eval1', 'Eval2'):
        inv = load_json(PUBLIC / f'{split.lower()}_inventory.json')
        sessions = [r for r in inv['sessions'] if not all(p['registration_1s_available'] for p in r['speaker_registration'])]
        dest = LOCAL / split.lower()
        archive = ROOT / f'data/official_archives/{split}.tar.gz'
        extract_sessions(archive, split, [r['session'] for r in sessions], dest)
        for record in sessions:
            targets = [p['speaker'] for p in record['speaker_registration'] if p['registration_1s_available']]
            t, e, meta = build_tasks(archive, split, record['session'], dest, pre_extracted=True,
                                     target_speakers=targets, include_wrong_registration=False)
            if any(x['registrations']['same_session']['seconds'] < .9999 for x in t):
                raise ValueError('Underlength challenge enrollment')
            tasks.extend(t)
            excluded.extend(e)
            records.append({'split':split, 'session':record['session'], 'eligible_targets':len(targets), 'unavailable_targets':len(record['speaker_registration'])-len(targets), 'tasks':len(t)})
            print('prepared challenge', split, record['session'], len(t), flush=True)
    dump_json(LOCAL / 'tasks.json', tasks)
    dump_json(LOCAL / 'excluded.json', excluded)
    dump_json(LOCAL / 'sessions.json', records)
    print('prepared total', len(tasks), flush=True)


def score(task, method, pred, activity, route_seconds):
    ref = canonical(task['reference'])
    hyp = canonical(pred['text'])
    counts = edit_counts(ref, hyp)
    return {'split':task['split'], 'source_id':task['source_id'], 'session':task['session'],
            'speaker':task['speaker'], 'kind':task['kind'], 'registration':'same_session', 'method':method,
            'duration':task['duration'], 'activity_seconds':activity,
            'output_suppressed':method.endswith('presence_gate') and activity < .1,
            'reference_units':counts['reference_units'], 'hypothesis_units':len(hyp),
            'substitutions':counts['substitutions'], 'deletions':counts['deletions'],
            'insertions':counts['insertions'], 'errors':counts['errors'],
            'route_seconds':route_seconds, 'token_cap_hit':bool(pred.get('token_cap_hit',False))}


def evaluate(limit=0):
    import torch
    from deployment.asr_engine import ASREngine
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    base = load_json(ROOT / 'configs/target_speaker_v1.json')
    config = raw_config()
    hard = load_json(ROOT / config['control_config'])
    tasks = load_json(LOCAL / 'tasks.json')
    signature = hashlib.sha256((file_hash(LOCAL / 'tasks.json') + file_hash(LOCAL / 'protocol.json') + file_hash(Path(__file__))).encode()).hexdigest()
    checkpoint = LOCAL / 'results.json'
    rows = []
    if checkpoint.exists():
        old = load_json(checkpoint)
        if old['signature'] != signature:
            raise ValueError('Resume signature mismatch')
        rows = old['rows']
    done = {r['source_id'] for r in rows}
    pending = [t for t in tasks if t['source_id'] not in done]
    if limit:
        pending = pending[:limit]
    patch_silero_jit_loader_for_windows_paths()
    frontend = LocalFrontends(base)
    engine = ASREngine(root=ROOT, attention=base['asr']['attention'], max_new_tokens=base['asr']['max_new_tokens'],
                       chunk_mode=base['asr']['chunk_mode'], chunk_seconds=base['asr']['chunk_seconds'],
                       chunk_overlap_seconds=base['asr']['chunk_overlap_seconds'])
    begin = time.perf_counter()
    for index, task in enumerate(pending, 1):
        raw = sf.read(ROOT/task['audio'], dtype='float32')[0]
        enrollment = ROOT/task['registrations']['same_session']['audio']
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        parent, fallback, activity = route_pair(frontend, raw, enrollment, config, hard)
        elapsed = time.perf_counter()-start
        waves = [parent, fallback]
        predictions = [{'text':'', 'token_cap_hit':False} for _ in waves]
        active = [i for i,w in enumerate(waves) if np.any(w)]
        if active:
            got = engine.transcribe_batch([waves[i] for i in active], ['Chinese']*len(active), ['']*len(active))
            for i, pred in zip(active, got):
                predictions[i] = pred
        all_predictions = [predictions[0], predictions[1], predictions[1] if activity >= .1 else {'text':'', 'token_cap_hit':False}]
        for method, pred in zip(METHODS, all_predictions):
            row = score(task, method, pred, activity, elapsed)
            row['peak_allocated_mib'] = torch.cuda.max_memory_allocated()/2**20
            rows.append(row)
        dump_json(checkpoint, {'signature':signature, 'rows':rows})
        print(f"challenge scored {len({r['source_id'] for r in rows})}/{len(tasks)}, elapsed {time.perf_counter()-begin:.1f}s, peak allocated {row['peak_allocated_mib']:.0f} MiB", flush=True)
    if len({r['source_id'] for r in rows}) != len(tasks):
        return
    summaries = []
    for split in ('Eval1','Eval2','Eval1+Eval2'):
        selected = rows if split == 'Eval1+Eval2' else [r for r in rows if r['split']==split]
        summaries.extend({'split':split, **r} for r in summarize(selected))
    with (PUBLIC/'enrollment_challenge_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    protocol = load_json(LOCAL/'protocol.json')
    sessions = load_json(LOCAL/'sessions.json')
    dump_json(PUBLIC/'enrollment_challenge_summary.json', {
        'protocol':protocol, 'sessions':len(sessions), 'eligible_targets_added':sum(r['eligible_targets'] for r in sessions),
        'still_unavailable_targets':sum(r['unavailable_targets'] for r in sessions),
        'task_count':len(tasks), 'summary':summaries,
        'coverage_combined':{'official_sessions':36, 'sessions_with_at_least_one_eligible_target':36,
            'official_participant_sessions':72, 'eligible_participant_sessions':61, 'full_pair_eligible_sessions':25},
        'task_manifest_sha256':file_hash(LOCAL/'tasks.json'), 'protocol_sha256':file_hash(LOCAL/'protocol.json'),
        'source_signature':signature, 'gpu':torch.cuda.get_device_name(0),
        'peak_allocated_mib':max(r['peak_allocated_mib'] for r in rows),
        'memory_note':'CUDA allocated peak is reported. Reserved-memory peaks are omitted because caching-allocator reservations persisted and accumulated between requests in this multi-request process.',
        'interpretation':'Post-hoc challenge on individually eligible targets in pair-excluded sessions. The eleven unavailable targets trigger request-for-enrollment. Scores remain conditional on enrollment availability.'})
    print('challenge complete',len(tasks),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','evaluate'])
    parser.add_argument('--limit',type=int,default=0)
    args = parser.parse_args()
    prepare() if args.action == 'prepare' else evaluate(args.limit)
