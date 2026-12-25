"""Validate local data, registrations, reference integrity and reproducibility hashes."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.protocol import canonical,dump_json,file_hash,fingerprint,load_json


def audit(config,check_archive=False):
    data=ROOT/config['data_dir'];protocol=load_json(data/'protocol.json');examples=load_json(data/'examples.json')
    if protocol['config_sha256']!=fingerprint(config):raise ValueError('Config hash mismatch')
    if protocol['manifest_sha256']!=fingerprint(examples):raise ValueError('Manifest hash mismatch')
    if check_archive and protocol['source_archive_sha256']!=file_hash(ROOT/config['source_archive']):raise ValueError('Archive hash mismatch')
    ids=set();speakers={'development':set(),'evaluation':set()};enrollments={};wave_cache={};coverage={}
    def read(path):
        path=str(path)
        if path not in wave_cache:
            if len(wave_cache)>12:wave_cache.clear()
            wave,rate=sf.read(path,dtype='float32')
            if rate!=16000 or wave.ndim!=1 or not np.isfinite(wave).all():raise ValueError('Invalid input waveform')
            wave_cache[path]=wave
        return wave_cache[path]
    for example in examples:
        if example['id'] in ids:raise ValueError('Duplicate example ID')
        ids.add(example['id'])
        speakers[example['split']].add(example['target_speaker'])
        if protocol['splits'][example['session']]!=example['split']:raise ValueError('Split differs from session protocol')
        if file_hash(ROOT/example['audio'])!=example['audio_sha256']:raise ValueError('Audio hash mismatch')
        ordered=sorted([x for x in example['intervals'] if x['speaker']==example['target_speaker']],key=lambda x:x['start'])
        if canonical(''.join(x['text'] for x in ordered))!=canonical(example['reference']):raise ValueError('Reference mismatch')
        if example['kind']=='target_absent' and example['reference']:raise ValueError('Absent control has target content')
        if example['kind']!='synthetic_silence':
            if example['start']+1e-6<protocol['reserve_end_by_session'][example['session']]:raise ValueError('Assessment intersects reserved enrollment region')
            original=data/'raw'/example['session']/'DX01C01.wav'
            expected=read(original)[round(example['start']*16000):round(example['end']*16000)]
            if not np.array_equal(expected,read(ROOT/example['audio'])):raise ValueError('Farfield crop mismatch')
            original=data/'raw'/example['session']/f"{example['target_channel']}.wav"
            expected=read(original)[round(example['start']*16000):round(example['end']*16000)]
            if not np.array_equal(expected,read(ROOT/example['nearfield'])):raise ValueError('Nearfield crop mismatch')
        elif np.any(read(ROOT/example['audio'])):raise ValueError('Synthetic silence is nonzero')
        for key in ('enrollment','cross_session_enrollment','wrong_enrollment'):
            enrollment=example[key];enrollments[enrollment['audio']]=enrollment
            source_session=enrollment['source_session']
            if protocol['splits'][source_session]!=example['split']:raise ValueError('Registration crosses data split')
            if any(a<0 or b>protocol['reserve_end_by_session'][source_session]+1e-6 or b<=a for a,b in enrollment['source_spans']):raise ValueError('Registration source span invalid')
            if key!='wrong_enrollment' and enrollment['speaker']!=example['target_speaker']:raise ValueError('Enrollment speaker mismatch')
            if key=='cross_session_enrollment' and source_session==example['session']:raise ValueError('Cross-session registration uses same session')
        if example['kind']=='conversation':coverage.setdefault((example['session'],example['index']),set()).add(example['target_speaker'])
    if speakers['development']&speakers['evaluation']:raise ValueError('Speaker leakage between splits')
    for path,enrollment in enrollments.items():
        if file_hash(ROOT/path)!=enrollment['sha256']:raise ValueError('Enrollment hash mismatch')
        if abs(len(read(ROOT/path))/16000-config['enrollment_seconds'])>1/16000:raise ValueError('Enrollment duration mismatch')
    if not all(len(targets)==2 for targets in coverage.values()):raise ValueError('Missing target-switch pair')
    result={'status':'passed','examples_checked':len(examples),'enrollments_checked':len(enrollments),
            'target_switch_windows':len(coverage),'speaker_counts':{k:len(v) for k,v in speakers.items()},
            'example_counts':dict(Counter(f"{x['split']}/{x['kind']}" for x in examples)),
            'config_sha256':fingerprint(config),'manifest_sha256':fingerprint(examples),'archive_rehashed':check_archive,
            'checks':['speaker-disjoint subsets','reserved enrollment intervals','cross-session source isolation',
                      'farfield and nearfield crop equality','target reference concatenation','audio and enrollment hashes',
                      'absent and synthetic-silence labels','paired target switching']}
    dump_json(ROOT/config['public_dir']/'data_audit.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_v1.json')
    p.add_argument('--check-archive',action='store_true')
    args=p.parse_args();print(audit(load_json(args.config),args.check_archive))


if __name__=='__main__':main()
