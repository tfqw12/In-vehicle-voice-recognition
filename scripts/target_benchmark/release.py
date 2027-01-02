"""Create a reviewed source-and-metrics snapshot without recordings or transcripts."""
from __future__ import annotations
import argparse
import csv
import io
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.protocol import dump_json,file_hash,fingerprint,load_json

FORBIDDEN_SUFFIXES={'.wav','.mp3','.flac','.ogg','.m4a','.mp4','.safetensors','.pt','.npz','.gz','.zip','.textgrid','.pem','.key','.joblib'}
PRIVATE_KEYS={'reference','prediction','hypothesis','competitor_reference','raw_prediction','wesep_prediction','embedding','embeddings','password','api_key','access_token'}
PATH_PATTERN=re.compile(r'(?<![A-Za-z0-9])(?:[A-Za-z]:[\\/]|/mnt/[a-z]/|/ho' r'me/[^\s/]+/)')
SECRET_PATTERNS={
    'aws_key':re.compile(r'AKIA[0-9A-Z]{16}'),
    'hf_token':re.compile(r'hf_[A-Za-z0-9]{30,}'),
    'github_token':re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}'),
    'private_key':re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
}


def private_json_keys(value):
    found=set()
    if isinstance(value,dict):
        found|=set(value)&PRIVATE_KEYS
        for item in value.values():found|=private_json_keys(item)
    elif isinstance(value,list):
        for item in value:found|=private_json_keys(item)
    return found


def scan_tree(root):
    root=Path(root);issues=[];files=[]
    for path in sorted(root.rglob('*')):
        if not path.is_file():continue
        name=path.relative_to(root).as_posix();files.append(name)
        if path.is_symlink():issues.append({'file':name,'reason':'symlink'})
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.name.startswith('.env'):
            issues.append({'file':name,'reason':'private or binary asset extension'})
        if path.stat().st_size>20*1024*1024:issues.append({'file':name,'reason':'file exceeds release size budget'})
        try:text=path.read_text(encoding='utf-8-sig')
        except UnicodeError:
            issues.append({'file':name,'reason':'non-text payload'});continue
        if PATH_PATTERN.search(text):issues.append({'file':name,'reason':'machine-specific absolute path'})
        for kind,pattern in SECRET_PATTERNS.items():
            if pattern.search(text):issues.append({'file':name,'reason':kind})
        if name.startswith('results/public/'):
            if path.suffix=='.json':
                if private_json_keys(json.loads(text)):issues.append({'file':name,'reason':'private result fields'})
            elif path.suffix=='.csv':
                header=next(csv.reader(io.StringIO(text)),[])
                if set(header)&PRIVATE_KEYS:issues.append({'file':name,'reason':'private result columns'})
    return {'status':'passed' if not issues else 'failed','files_checked':len(files),'issues':issues}


def source_paths(config):
    files=[Path(x) for x in (
        'README.md','LICENSE','CITATION.cff','THIRD_PARTY_NOTICES.md','CONTRIBUTING.md','.gitignore','.gitattributes','pytest.ini',
        '.github/workflows/benchmark-cpu.yml','requirements-benchmark.txt','requirements-benchmark-cpu.txt',
        'configs/target_speaker_v1.json','configs/target_speaker_assets.json','configs/target_speaker_stage2.json','configs/target_speaker_stage3.json','configs/target_speaker_stage4.json','configs/target_speaker_stage4_soft.json','configs/target_speaker_stage5.json','configs/target_speaker_stage5_bounded.json','configs/target_speaker_stage5_raw.json','configs/target_speaker_stage5_low_vad.json','configs/target_speaker_stage7.json','configs/target_speaker_pair_extension.json',
        'scripts/run_target_benchmark.sh','scripts/setup_target_benchmark.sh','scripts/run_target_stage2.sh','scripts/run_target_stage3.sh','scripts/run_target_stage4.sh','scripts/run_target_stage5.sh',
        'scripts/evaluate.py','scripts/prepare_aishell5_car.py','scripts/compare_audio.py','scripts/prepare_bilingual.py',
        'scripts/score_extended.py','scripts/target_benchmark/stage7_inventory.py','scripts/target_benchmark/stage7_prepare.py','scripts/target_benchmark/stage7_benchmark.py','deployment/asr_engine.py','deployment/whisper_engine.py','deployment/chunking.py','deployment/validation.py',
        'tests/test_metrics.py','tests/test_target_benchmark.py')]
    files.extend(p.relative_to(ROOT) for p in (ROOT/'scripts/target_benchmark').glob('*.py'))
    files.extend(p.relative_to(ROOT) for p in (ROOT/'tests').glob('test_target_benchmark_*.py'))
    files.extend(p.relative_to(ROOT) for p in (ROOT/'docs').glob('*.md') if p.name in ('BENCHMARK_PROTOCOL.md','REPRODUCIBILITY.md','OPEN_SOURCE_CHECKLIST.md','STAGE2_PROTOCOL.md','STAGE2_CORRECTIONS.md','STAGE3_PROTOCOL.md','MANUSCRIPT_EVIDENCE.md','STAGE4_PROTOCOL.md','APPLIED_ACOUSTICS_CHECK.md','STAGE5_PROTOCOL.md','JOURNAL_AUTHOR_GUIDES.md','STAGE5_DECISION.md','STAGE7_P0.md','MAJOR_REVISION_EVIDENCE.md','CONTROLLED_SOURCE_EXPERIMENT.md','PAIR_VALIDATION.md','DEVICE_MIGRATION.md'))
    files.extend(p.relative_to(ROOT) for p in (ROOT/config['public_dir']).rglob('*') if p.suffix in ('.json','.csv','.md','.svg'))
    lock=ROOT/'requirements-benchmark-lock.txt'
    if lock.exists():files.append(lock.relative_to(ROOT))
    return sorted(set(files),key=lambda p:p.as_posix())


def build_release(config,require_results=True):
    public=ROOT/config['public_dir']
    if require_results:
        for name in ('report.json','timing_summary.json','data_audit.json','asset_verification.json'):
            if not (public/name).exists():raise ValueError(f'Required result missing {name}')
    paths=source_paths(config)
    hashes={p.as_posix():file_hash(ROOT/p) for p in paths}
    signature=fingerprint(hashes)
    stage=ROOT/'artifacts'/f"target_speaker_benchmark_v1_{signature[:12]}"
    stage.mkdir(parents=True,exist_ok=True)
    for path in paths:
        destination=stage/path;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/path,destination)
    dump_json(stage/'release_manifest.json',{'version':'0.1.0','content_sha256':signature,'files_sha256':hashes,
              'scope':'Original code, configuration, text-free metrics, tests and documentation',
              'excluded':['recordings','natural conversation transcripts','model weights','speaker embeddings','upstream source trees','local caches'],
              'manifest_self_hash':'The manifest is outside its own files_sha256 mapping.'})
    audit=scan_tree(stage)
    if audit['issues']:
        dump_json(ROOT/'artifacts'/'release_scan_failure.json',audit)
        raise ValueError(f"Release scan found {len(audit['issues'])} issues. See artifacts/release_scan_failure.json")
    archive=stage.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as output:
        for path in sorted(stage.rglob('*')):
            if not path.is_file():continue
            name=path.relative_to(stage).as_posix()
            info=zipfile.ZipInfo(name,date_time=(2026,12,25,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=(0o100644<<16)
            output.writestr(info,path.read_bytes())
    result={**audit,'directory':stage.relative_to(ROOT).as_posix(),'archive':archive.relative_to(ROOT).as_posix(),
            'archive_sha256':file_hash(archive),'archive_bytes':archive.stat().st_size,'content_sha256':signature}
    dump_json(ROOT/'artifacts'/'latest_target_speaker_release.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_v1.json')
    p.add_argument('--scan',type=Path)
    args=p.parse_args()
    result=scan_tree(args.scan) if args.scan else build_release(load_json(args.config))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result['status']!='passed':raise SystemExit(1)


if __name__=='__main__':main()
