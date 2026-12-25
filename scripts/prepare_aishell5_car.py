"""Prepare a single-session AISHELL-5 single-speaker car-speech pilot."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate import normalize


def parse_textgrid(text):
    """Read Praat long-text IntervalTier labels, retaining speaker and timing."""
    rows=[]
    tiers=re.split(r'\n\s*item \[\d+\]:',text)
    interval=re.compile(r'intervals \[\d+\]:\s*xmin\s*=\s*([\d.eE+-]+)\s*xmax\s*=\s*([\d.eE+-]+)\s*text\s*=\s*"((?:[^"]|"")*)"')
    for tier in tiers[1:]:
        if '"IntervalTier"' not in tier:continue
        name=re.search(r'\bname\s*=\s*"([^"]+)"',tier)
        if name is None:raise ValueError('Tier has no speaker name')
        for a,b,text in interval.findall(tier):
            start,end=float(a),float(b)
            if not 0<=start<end:raise ValueError('Invalid interval')
            rows.append(dict(speaker=name[1],start=start,end=end,text=text.replace('""','"').strip()))
    if not rows:raise ValueError('No supported intervals found')
    return rows


def eligible(rows,min_seconds=2,max_seconds=12):
    voiced=[r for r in rows if normalize(r['text'])]
    result=[]
    for row in voiced:
        if not min_seconds<=row['end']-row['start']<=max_seconds:continue
        if len(normalize(row['text']).replace(' ',''))<4 or re.search(r'[<>\[\]{}]',row['text']):continue
        # Require 150 ms of margin from every other speaker's labelled activity.
        if any(other['speaker']!=row['speaker'] and
               min(row['end']+.15,other['end'])>max(row['start']-.15,other['start']) for other in voiced):continue
        result.append(row)
    return result


def sha256(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    import soundfile as sf
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='Authorized local source folder containing source.json and raw/')
    p.add_argument('--output',type=Path,default=ROOT/'data/aishell5_car_30')
    p.add_argument('--count',type=int,default=30)
    p.add_argument('--require-no-stereo-reference',action='store_true',help='Select the no-stereo-reference subset for a controlled pilot')
    a=p.parse_args()
    if a.count<1:p.error('count must be positive')
    source=json.loads((a.source/'source.json').read_text('utf8'))
    if a.require_no_stereo_reference and source.get('stereo_reference_present') is not False:
        p.error('This requested subset requires a source explicitly marked without stereo reference channels')
    raw=a.source/'raw'
    for entry in source['files']:
        if sha256(raw/entry['path'])!=entry['sha256']:raise ValueError('Source hash mismatch')
    rows=[]
    for path in sorted(raw.glob('DA*.TextGrid')):rows.extend(parse_textgrid(path.read_text('utf-8-sig')))
    choices=eligible(rows)
    if len(choices)<a.count:raise ValueError(f'Only {len(choices)} eligible intervals for {a.count} requests')
    # Interleave speakers before deterministic sampling to avoid selecting one speaker only.
    groups={}
    for row in choices:groups.setdefault(row['speaker'],[]).append(row)
    rng=random.Random(42)
    for group in groups.values():rng.shuffle(group)
    selected=[]
    while len(selected)<a.count:
        for speaker in sorted(groups):
            if groups[speaker] and len(selected)<a.count:selected.append(groups[speaker].pop())
    selected.sort(key=lambda r:r['start'])
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'audio').mkdir()
    wave,rate=sf.read(raw/'DX01C01.wav',dtype='float32',always_2d=True)
    if wave.shape[1]!=1 or rate!=16000:raise ValueError('Expected mono 16 kHz official audio')
    refs=[]
    for i,row in enumerate(selected,1):
        start=max(0,int((row['start']-.15)*rate));end=min(len(wave),int((row['end']+.15)*rate))
        if end<=start:raise ValueError('Empty crop')
        name=f'aishell5_{source["session"]}_{i:03}'
        path=a.output/'audio'/f'{name}.wav'
        sf.write(path,wave[start:end,0],rate,subtype='FLOAT')
        stored,sr=sf.read(path,dtype='float32')
        if sr!=rate or not np.array_equal(stored,wave[start:end,0]):raise ValueError('Crop round-trip mismatch')
        refs.append(dict(id=name,audio=f'audio/{path.name}',language='Chinese',text=row['text'],context='',
                         condition='car_farfield_single_speaker',source_session=source['session'],speaker=row['speaker'],
                         channel='DX01C01',start_seconds=start/rate,end_seconds=end/rate,
                         audio_sha256=sha256(path),split='dev_pilot',license=source['license']))
    (a.output/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in refs),encoding='utf8')
    metadata=dict(dataset='AISHELL-5',license=source['license'],source=source,seed=42,utterances=len(refs),
                  require_no_stereo_reference=a.require_no_stereo_reference,
                  total_seconds=sum(r['end_seconds']-r['start_seconds'] for r in refs),
                  speakers=dict(Counter(r['speaker'] for r in refs)),eligible_intervals=len(choices),
                  reference_policy='Original raw TextGrid labels; existing NFKC scoring; no semantic normalization',
                  limitations=['One session and microphone, development pilot, no independent test split',
                               'Other-speaker labelled overlap excluded; residual quiet/unlabelled speech may remain',
                               'Natural in-car conversations; command-intent annotations not provided',
                               'Vehicle speed/window/AC scenario not available in retrieved metadata'])
    (a.output/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
    print('MANIFEST',a.output/'manifest.jsonl',json.dumps({k:metadata[k] for k in ['utterances','total_seconds','speakers','eligible_intervals']},ensure_ascii=False))


if __name__=='__main__':main()
