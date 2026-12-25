"""Verify pinned assets and optionally obtain missing upstream code or weights."""
from __future__ import annotations
import argparse
import io
from pathlib import Path,PurePosixPath
import shutil
import sys
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.protocol import dump_json,file_hash,load_json


def download(url,path,expected=None):
    import requests
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.part')
    with requests.get(url,stream=True,timeout=(30,180)) as response:
        response.raise_for_status()
        with temporary.open('wb') as output:
            for block in response.iter_content(1024*1024):output.write(block)
    if expected and file_hash(temporary)!=expected:raise ValueError('Downloaded asset hash mismatch')
    temporary.replace(path)


def validate_files(root,hashes):
    return [name for name,expected in hashes.items() if not (root/name).is_file() or file_hash(root/name)!=expected]


def fetch_source(source):
    import requests
    url=f"https://codeload.github.com/{source['repository']}/zip/{source['commit']}"
    response=requests.get(url,timeout=(30,120));response.raise_for_status()
    root=ROOT/source['directory'];root.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for member in archive.infolist():
            parts=PurePosixPath(member.filename).parts
            if member.is_dir() or len(parts)<2 or '..' in parts:continue
            name=PurePosixPath(*parts[1:]).as_posix()
            if name not in source['python_files_sha256'] and name not in ('LICENSE','LICENSE.txt','COPYING','README.md','setup.py','requirements.txt'):continue
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(archive.read(member))


def verify(manifest,fetch=False):
    checked=[]
    for source in manifest['sources']:
        root=ROOT/source['directory'];bad=validate_files(root,source['python_files_sha256'])
        if bad and fetch:
            fetch_source(source);bad=validate_files(root,source['python_files_sha256'])
        if bad:raise ValueError(f"Source files missing or changed for {source['name']}, count {len(bad)}. Use --download for missing assets.")
        checked.append({'component':source['name'],'commit':source['commit'],'python_files_checked':len(source['python_files_sha256'])})
    qwen=manifest['qwen'];root=ROOT/qwen['directory'];bad=validate_files(root,qwen['files_sha256'])
    if bad and fetch:
        from huggingface_hub import snapshot_download
        snapshot_download(qwen['repository'],revision=qwen['revision'],local_dir=str(root),allow_patterns=list(qwen['files_sha256']))
        bad=validate_files(root,qwen['files_sha256'])
    if bad:raise ValueError(f'Qwen assets missing or changed, count {len(bad)}')
    checked.append({'component':'Qwen3-ASR','revision':qwen['revision'],'files_sha256':qwen['files_sha256']})
    wesep=manifest['wesep'];root=ROOT/wesep['directory'];bad=validate_files(root,wesep['files_sha256'])
    if bad and fetch:
        archive_path=root/'bsrnn_ecapa_vox1.tar.gz'
        if not archive_path.exists() or file_hash(archive_path)!=wesep['archive_sha256']:download(wesep['url'],archive_path,wesep['archive_sha256'])
        with tarfile.open(archive_path,'r:gz') as archive:
            for member in archive:
                name=PurePosixPath(member.name).as_posix().removeprefix('./')
                if not member.isfile() or name not in wesep['files_sha256']:continue
                with archive.extractfile(member) as source,(root/name).open('wb') as destination:shutil.copyfileobj(source,destination)
        bad=validate_files(root,wesep['files_sha256'])
    if bad:raise ValueError(f'WeSep assets missing or changed, count {len(bad)}')
    checked.append({'component':'WeSep checkpoint','files_sha256':wesep['files_sha256'],'archive_sha256':wesep['archive_sha256']})
    return {'status':'passed','components':checked,'download_requested':fetch,'dataset_downloaded':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'configs/target_speaker_assets.json')
    p.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_v1.json')
    p.add_argument('--download',action='store_true')
    args=p.parse_args();report=verify(load_json(args.manifest),args.download)
    config=load_json(args.config);dump_json(ROOT/config['public_dir']/'asset_verification.json',report)
    print('ASSET VERIFICATION',report['status'])


if __name__=='__main__':main()
