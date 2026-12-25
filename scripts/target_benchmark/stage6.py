"""Development-only combinations of frozen Stage 5 fallback waveforms."""
import hashlib
import shutil
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import ROOT, dump_json, load_json, file_hash, canonical
from scripts.target_benchmark.stage2 import infer, paths, score_row


def combine(hard, standard, sensitive, radius=3200):
    if radius < 0 or hard.ndim != 1 or hard.shape != standard.shape or hard.shape != sensitive.shape:
        raise ValueError('Invalid waveform geometry')
    for wave in (hard, standard, sensitive):
        if not np.isfinite(wave).all() or np.any((hard != 0) & (hard != wave)):
            raise ValueError('Invalid or modified protected samples')
    support = standard != 0
    counts = np.r_[0, np.cumsum(support)]
    idx = np.arange(len(hard))
    near = counts[np.minimum(idx + radius + 1, len(hard))] > counts[np.maximum(idx - radius, 0)]
    return {'intersection': np.where(sensitive != 0, standard, 0),
            'union': np.where(support, standard, sensitive),
            'edge200': np.where(support, standard, np.where(near, sensitive, 0))}


def settings(run):
    return dict(base_config='configs/target_speaker_v1.json',
                local_dir='results/local/target_speaker_v1/stage6/'+run,
                public_dir='results/public/target_speaker_v1/stage6/'+run)


def make_task(local, task, name, wave):
    path = local / (hashlib.sha256(wave.astype('<f4').tobytes()).hexdigest()+'.wav')
    if not path.exists():
        sf.write(path, wave, 16000, subtype='FLOAT')
    return dict(task, id=task['source_id']+'__'+name, method=name, variant=name,
                audio=path.relative_to(ROOT).as_posix(), zero_guard=not bool(np.any(wave)))


def decode(config, tasks):
    _, local, _ = paths(config)
    dump_json(local/'tasks.json', [t for t in tasks if not t['zero_guard']])
    infer(config)
    predictions = {p['id']:p['prediction'] for p in load_json(local/'predictions.json')}
    return {t['id']:'' if t['zero_guard'] else predictions[t['id']] for t in tasks}


def summarize(rows):
    out = {}
    for name in sorted({r['method'] for r in rows}):
        items = [r for r in rows if r['method']==name]
        main = [r for r in items if r['kind']=='conversation']
        d = {k:sum(int(r[k]) for r in main) for k in ('substitutions','deletions','insertions','reference_units')}
        d['cer'] = sum(d[k] for k in ('substitutions','deletions','insertions')) / d['reference_units']
        d['conversations'] = len(main)
        for kind in ('target_absent','synthetic_silence'):
            subset = [r for r in items if r['kind']==kind]
            d[kind] = len(subset)
            d[kind+'_nonempty'] = sum(r['hypothesis_units']>0 for r in subset)
        out[name] = d
    return out


def main():
    config = settings('development')
    base, local, public = paths(config)
    examples = {e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    prior = {}
    cache = local/'asr_cache'
    cache.mkdir(exist_ok=True)
    for suffix, names in [('raw', ('hard_025','raw_all_03')), ('low_vad', ('vad15_all_30',))]:
        src = ROOT/base['results_dir']/'stage5'/(suffix+'_followup')
        for t in load_json(src/'predictions_development.json'):
            if t['method'] in names:
                if t['session'] not in ('002','012','013') or t['registration']!='same_session':
                    raise ValueError('Unexpected partition')
                prior.setdefault(t['source_id'], {})[t['method']] = t
        for path in sorted((src/'asr_cache').glob('*.json')):
            if not (cache/path.name).exists():
                shutil.copyfile(path, cache/path.name)
    if len(prior)!=66:
        raise ValueError('Incomplete development set')
    tasks, rows = [], []
    for sid, group in sorted(prior.items()):
        waves = []
        for name in ('hard_025','raw_all_03','vad15_all_30'):
            p = group[name]
            rows.append(score_row(p, p['prediction'], examples[sid]))
            wave, rate = sf.read(ROOT/p['audio'], dtype='float32')
            if rate != 16000:
                raise ValueError('Unexpected sample rate')
            waves.append(wave)
        task = {k:p[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
        for name, wave in combine(*waves).items():
            tasks.append(make_task(local, task, name, wave))
    pred = decode(config, tasks)
    rows.extend(score_row(t, pred[t['id']], examples[t['source_id']]) for t in tasks)
    summary = summarize(rows)
    a,b = summary['raw_all_03'], summary['vad15_all_30']
    selected = [n for n in ('intersection','union','edge200') if summary[n]['cer'] < min(a['cer'],b['cer'])
                and all(summary[n][k]<=a[k] for k in ('deletions','target_absent_nonempty','synthetic_silence_nonempty'))]
    dump_json(public/'screen.json', dict(summary=summary, shortlist=selected, source_sha256=file_hash(__file__)))
    print(summary, selected)


if __name__=='__main__':
    main()
