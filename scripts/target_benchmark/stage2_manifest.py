"""Save the audited Stage-2 source/configuration/output manifest."""
from pathlib import Path
from scripts.target_benchmark.protocol import dump_json,file_hash,load_json,fingerprint
from scripts.target_benchmark.stage2 import ROOT,paths


def run(config):
    base,local,public=paths(config)
    sources=[ROOT/'configs/target_speaker_stage2.json',ROOT/'configs/target_speaker_v1.json',
        ROOT/'scripts/run_target_stage2.sh',ROOT/'tests/test_target_benchmark_stage2.py',
        ROOT/'docs/STAGE2_PROTOCOL.md',ROOT/'docs/STAGE2_CORRECTIONS.md',
        ROOT/'scripts/target_benchmark/frontends.py',ROOT/'scripts/target_benchmark/protocol.py']
    sources+=sorted((ROOT/'scripts/target_benchmark').glob('stage2*.py'))
    source_hashes={p.relative_to(ROOT).as_posix():file_hash(p) for p in sources}
    artifacts={p.relative_to(public).as_posix():file_hash(p) for p in sorted(public.rglob('*'))
        if p.is_file() and p.name!='experiment_manifest.json'}
    d=load_json(local/'dataset.json');frozen=load_json(local/'frozen.json')
    if d['signature']!=frozen['dataset_signature']:raise ValueError('Dataset/model signature mismatch')
    for rel in ('inference_coverage.json','gain_baseline/inference_coverage.json'):
        coverage=load_json(public/rel)
        if coverage['missing']:raise ValueError('Incomplete inference coverage')
    dump_json(public/'experiment_manifest.json',{'stage':2,'source_sha256':source_hashes,
        'public_artifacts_sha256':artifacts,'source_content_sha256':fingerprint(source_hashes),
        'model_sha256':frozen['models_sha256'],'feature_dataset_signature':d['signature'],
        'inference_model_sha256':load_json(public/'inference_coverage.json')['source_models_sha256'],
        'main_asr_primary_seed':config['primary_seed'],'training_seeds':config['training_seeds'],
        'bootstrap_seeds':config['bootstrap_seeds'],
        'self_hash_policy':'The manifest excludes itself from artifact hashes.',
        'reference_policy':'Private speech, annotation text, hypotheses and embeddings remain local.'})
    print('EXPERIMENT MANIFEST COMPLETE')

if __name__=='__main__':run(load_json(ROOT/'configs/target_speaker_stage2.json'))
