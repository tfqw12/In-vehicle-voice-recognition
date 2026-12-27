"""Phase-instrumented CUDA diagnostic on a declared subset of the historical workload."""
from __future__ import annotations
import argparse
import gc
import time
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import ROOT, dump_json, file_hash, load_json
from scripts.target_benchmark.frontends import LocalFrontends
from scripts.target_benchmark.stage2 import paths
from scripts.target_benchmark.stage5_timing import route


class PhaseFrontend:
    def __init__(self, frontend):
        self.frontend = frontend
        self.phases = []
        self.feature_index = 0

    def __getattr__(self, name):
        return getattr(self.frontend, name)

    def measure(self, name, callback):
        torch = self.frontend.torch
        self.frontend.sync()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        started = time.perf_counter()
        result = callback()
        self.frontend.sync()
        self.phases.append(dict(phase=name, start_allocated_bytes=allocated,
            start_reserved_bytes=reserved, end_allocated_bytes=torch.cuda.memory_allocated(),
            end_reserved_bytes=torch.cuda.memory_reserved(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            seconds=time.perf_counter()-started))
        return result

    def extract(self, *args, **kwargs):
        return self.measure('extraction', lambda:self.frontend.extract(*args, **kwargs))

    def features(self, *args, **kwargs):
        self.feature_index += 1
        name = 'raw_features' if self.feature_index == 1 else 'extracted_features'
        return self.measure(name, lambda:self.frontend.features(*args, **kwargs))

    def embedding(self, *args, **kwargs):
        return self.measure('fallback_embedding', lambda:self.frontend.embedding(*args, **kwargs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeats',type=int,default=2)
    a = p.parse_args()
    if a.repeats < 1: raise ValueError('Positive repeat count required')
    from scripts.target_benchmark.stage5_raw import config as raw_config
    from scripts.target_benchmark.stage5_low_vad import config as low_config
    import torch
    from deployment.asr_engine import ASREngine
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    c = raw_config()
    low = low_config()
    base,_,_ = paths(c)
    historical = load_json(ROOT/'results/public/target_speaker_v1/stage5/raw_followup/end_to_end_timing.json')
    refs = {r['source_id']:r for r in historical['records'] if r['method']=='hard_025'}
    ordered = sorted(refs, key=lambda sid:refs[sid]['peak_allocated_mb'])
    selected = [ordered[0],ordered[len(ordered)//2],ordered[-1]]
    workload_case = {sid:label for sid,label in zip(selected,('minimum','median','maximum'))}
    examples = {e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    hard = load_json(ROOT/c['control_config'])
    threshold = load_json(ROOT/base['results_dir']/'thresholds.json')['methods']['wesep_verify']['selected']
    frontend = LocalFrontends(base)
    frontend.sync()
    after_extractor = torch.cuda.memory_allocated()
    engine = ASREngine(root=ROOT,attention=base['asr']['attention'],max_new_tokens=base['asr']['max_new_tokens'],
        chunk_mode=base['asr']['chunk_mode'],chunk_seconds=base['asr']['chunk_seconds'],chunk_overlap_seconds=base['asr']['chunk_overlap_seconds'])
    frontend.sync()
    residency = dict(after_extractor_allocated_bytes=after_extractor,
                    both_models_allocated_bytes=torch.cuda.memory_allocated())
    for sid in selected: frontend.enrollment(ROOT/examples[sid]['enrollment']['audio'])
    first = examples[selected[0]]
    wave = sf.read(ROOT/first['audio'],dtype='float32')[0]
    out,skip = route(frontend,wave,ROOT/first['enrollment']['audio'],'raw_all_03',threshold,c,hard)
    if not skip: engine.transcribe_batch([out],['Chinese'],[''])
    del out,wave
    methods = ('cosine_original','hard_025','raw_all_03','vad15_all_30')
    jobs = [(sid,method,repeat) for repeat in range(a.repeats) for sid in selected for method in methods]
    np.random.default_rng(42).shuffle(jobs)
    records=[]
    target=ROOT/'results/public/target_speaker_v1/audit_20261226/memory_phase_diagnostic.json'
    for sid,method,repeat in jobs:
        gc.collect()
        frontend.sync()
        torch.cuda.empty_cache()
        e=examples[sid]
        wave=sf.read(ROOT/e['audio'],dtype='float32')[0]
        proxy=PhaseFrontend(frontend)
        out,skip=route(proxy,wave,ROOT/e['enrollment']['audio'],method,threshold,low if method=='vad15_all_30' else c,hard)
        if not skip: proxy.measure('asr',lambda:engine.transcribe_batch([out],['Chinese'],['']))
        phases=proxy.phases
        phase_peaks={name:max(r['peak_allocated_bytes'] for r in phases if r['phase']==name)
                     for name in sorted({r['phase'] for r in phases})}
        overall_allocated=max(phase_peaks.values())
        overall_reserved=max(r['peak_reserved_bytes'] for r in phases)
        peak_phases=[name for name,value in phase_peaks.items() if value==overall_allocated]
        if overall_allocated < torch.cuda.memory_allocated():
            raise ValueError('Request peak below live allocation')
        if overall_reserved < overall_allocated:
            raise ValueError('Reserved peak below allocated peak')
        records.append(dict(workload_case=workload_case[sid],method=method,repeat=repeat,audio_seconds=len(wave)/16000,
            peak_phases=peak_phases,phase_peak_allocated_bytes=phase_peaks,
            peak_allocated_bytes=overall_allocated,peak_reserved_bytes=overall_reserved,
            asr_skipped=skip,phases=phases))
        del out,wave,proxy
        report=dict(date='2026-12-26',status='complete' if len(records)==len(jobs) else 'running',
            gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,cuda_version=torch.version.cuda,
            selected_workload_cases=['minimum','median','maximum'],selection='Min, upper-median and max historical hard_025 allocated peak among the 12 fixed workload files. Phase maxima retain each phase-specific counter across the entire request.',
            seed=42,repeats=a.repeats,expected_requests=len(jobs),model_residency=residency,records=records,
            script_sha256=file_hash(__file__),
            scope='Post-hoc phase diagnostic on internal Dev audio. Frozen routing and ASR settings. Every request reports the maximum over all phase-specific peak counters, retaining extraction peaks across later phase resets. Synchronization and phase counter resets change timing overhead. Historical latency table remains unchanged. This diagnostic leaves Eval1 and Eval2 untouched.')
        dump_json(target,report)
        print('MEMORY_PHASE',len(records),'/',len(jobs),sid,method,peak_phases,round(overall_allocated/2**30,3),flush=True)


if __name__=='__main__':main()
