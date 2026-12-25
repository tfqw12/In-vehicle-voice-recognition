"""Follow shortlisted union on the repeatedly examined Dev evaluation pairs."""
import shutil
import soundfile as sf
from scripts.target_benchmark.stage6 import (ROOT, load_json, dump_json, paths, settings,
    combine, make_task, decode, score_row, summarize)
from scripts.target_benchmark.analyze import write_csv, paired_bootstrap, utterance_features


def main():
    dev = settings('development')
    if load_json(ROOT/dev['public_dir']/'screen.json')['shortlist'] != ['union']:
        raise ValueError('Development screen did not uniquely shortlist union')
    config = settings('internal')
    base, local, public = paths(config)
    examples = {e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    cache = local/'asr_cache'
    cache.mkdir(exist_ok=True)
    groups = {}
    for suffix, names in [('raw', ('hard_025','raw_all_03')), ('low_vad', ('vad15_all_30',))]:
        src = ROOT/base['results_dir']/'stage5'/(suffix+'_followup')
        for t in load_json(src/'predictions_evaluation.json'):
            if t['method'] in names and t['registration']=='same_session' and t['split']=='evaluation':
                groups.setdefault(t['source_id'], {})[t['method']] = t
        for path in sorted((src/'asr_cache').glob('*.json')):
            if not (cache/path.name).exists():
                shutil.copyfile(path, cache/path.name)
    if len(groups)!=264:
        raise ValueError(f'Incomplete task roster {len(groups)}')
    tasks, rows = [], []
    for sid, group in sorted(groups.items()):
        waves = []
        for name in ('hard_025','raw_all_03','vad15_all_30'):
            p = group[name]
            rows.append(score_row(p, p['prediction'], examples[sid]))
            wave, rate = sf.read(ROOT/p['audio'], dtype='float32')
            if rate != 16000:
                raise ValueError('Unexpected sample rate')
            waves.append(wave)
        task = {k:p[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
        tasks.append(make_task(local, task, 'union', combine(*waves)['union']))
    pred = decode(config, tasks)
    rows.extend(score_row(t, pred[t['id']], examples[t['source_id']]) for t in tasks)
    write_csv(public/'scores.csv', rows)
    def main_rows(name):
        return [r for r in rows if r['method']==name and r['kind']=='conversation']
    summary = summarize(rows)
    comparisons = []
    for name in ('hard_025','raw_all_03','vad15_all_30'):
        boot = paired_bootstrap(main_rows(name),main_rows('union'),'session',2000,42)
        boot['direction'] = 'union minus '+name
        if abs(boot['difference']-(summary['union']['cer']-summary[name]['cer']))>1e-8:
            raise ValueError('Bootstrap direction')
        comparisons.append(boot)
    dump_json(public/'results.json',dict(summary=summary, comparisons=comparisons))
    from scripts.target_benchmark.stage2_diagnostics import attribute_sdi
    threshold = load_json(ROOT/base['public_dir']/'stage5/raw_followup/analysis_protocol.json')['low_energy_dev_q25_relative_db']
    parts = []
    for t in tasks:
        if t['kind']=='conversation':
            e = examples[t['source_id']]
            parts.extend(attribute_sdi(e,pred[t['id']],utterance_features(e)))
    strata = {}
    for label,items in [('short',[u for u in parts if u['duration']<=1]),('low',[u for u in parts if u['relative_to_enrollment_db']<=threshold])]:
        strata[label] = {k:sum(u[k] for u in items) for k in ('characters','substitutions','deletions')}
    dump_json(public/'union_strata.json',strata)
    print(summary, comparisons, strata)


if __name__=='__main__':
    main()
