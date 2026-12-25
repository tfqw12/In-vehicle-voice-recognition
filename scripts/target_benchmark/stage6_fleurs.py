"""Frozen cross-corpus non-target stress test. No FLEURS text or IDs released."""
import gc
import hashlib
import io
import tarfile
import numpy as np
import soundfile as sf
from scripts.target_benchmark.stage6 import ROOT,load_json,dump_json,paths,settings,make_task,decode,canonical,file_hash
from scripts.target_benchmark.stage5_timing import route, LocalFrontends, config


def main():
    import torch
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    study = settings('fleurs')
    base,local,public = paths(study)
    c = config()
    control = load_json(ROOT/c['control_config'])
    enroll = {}
    examples = load_json(ROOT/base['data_dir']/'examples.json')
    for e in sorted(examples, key=lambda item:item['session']):
        enroll.setdefault(e['target_speaker'],ROOT/e['enrollment']['audio'])
    if len(enroll)!=6:
        raise ValueError('Expected six enrollment identities')
    bank = [enroll[k] for k in sorted(enroll)]
    archive = ROOT/'data/fleurs_cmn_test.tar.gz'
    files = []
    with tarfile.open(archive,'r:gz') as src:
        names = sorted(m.name for m in src if m.isfile() and m.name.endswith('.wav'))
        for name in names[-48:]:
            signal, rate = sf.read(io.BytesIO(src.extractfile(name).read()),dtype='float32')
            if rate!=16000 or signal.ndim!=1 or not np.isfinite(signal).all():
                raise ValueError('Invalid input')
            files.append(signal)
    hashes = {hashlib.sha256(w.astype('<f4').tobytes()).hexdigest() for w in files}
    if len(hashes)!=48:
        raise ValueError('Duplicate or missing FLEURS inputs')
    for e in examples:
        w = sf.read(ROOT/e['audio'],dtype='float32')[0]
        if hashlib.sha256(w.astype('<f4').tobytes()).hexdigest() in hashes:
            raise ValueError('Duplicate with Dev')
    dump_json(public/'protocol.json',dict(archive_sha256=file_hash(archive),
        selection='Lexicographically last 48 .wav paths of Mandarin FLEURS test. Six sorted AISHELL-5 Dev speaker IDs assigned cyclically, earliest session per ID.',
        interpretation='External negative proxy. Cross-corpus participant identity unknown. No exact decoded waveform matches against Dev crops. No tuning.',
        inputs_sha256=sorted(hashes),source_sha256=file_hash(__file__)))
    frontend = LocalFrontends(base)
    tasks=[]
    for i, wave in enumerate(files):
        job = dict(source_id=f'fleurs_{i:02d}',duration=len(wave)/16000,kind='target_absent',registration='cross_corpus',session='external',speaker=f'enroll_{i%6}',split='external',subset='fleurs')
        for mode in ['hard_025','raw_all_03']:
            out,_ = route(frontend,wave,bank[i%6],mode,.1,c,control)
            tasks.append(make_task(local,job,mode,out))
        if i%8==0:
            print('External',i,flush=True)
    del frontend
    gc.collect()
    torch.cuda.empty_cache()
    pred = decode(study,tasks)
    results = {}
    for name in ['hard_025','raw_all_03']:
        sub = [t for t in tasks if t['method']==name]
        counts = [len(canonical(pred[t['id']])) for t in sub]
        seconds = sum(t['duration'] for t in sub)
        results[name] = dict(n=len(sub),nonempty=sum(x>0 for x in counts),characters=sum(counts),
            seconds=seconds,characters_per_minute=60*sum(counts)/seconds,zero_inputs=sum(t['zero_guard'] for t in sub),counts=counts)
    dump_json(public/'results.json',results)
    print(results)


if __name__=='__main__':
    main()
