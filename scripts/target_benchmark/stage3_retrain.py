"""Repeat the three CPU fits from frozen features and compare all probabilities."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from scripts.target_benchmark.protocol import load_json,dump_json
from scripts.target_benchmark.stage2 import ROOT,paths


def main():
    c=load_json(ROOT/'configs/target_speaker_stage3.json');base,local,public=paths(c)
    repeat=dict(c,local_dir=c['local_dir']+'/retraining',public_dir=c['local_dir']+'/retraining/report')
    config=local/'retraining_config.json';dump_json(config,repeat)
    env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    subprocess.run([sys.executable,'-u','-m','scripts.target_benchmark.stage3','train','--config',str(config)],cwd=ROOT,env=env,check=True)
    with np.load(local/'probabilities.npz') as a,np.load(local/'retraining/probabilities.npz') as b:
        checks={k:{'exactly_equal':bool(np.array_equal(a[k],b[k])),
            'max_absolute_difference':float(np.max(np.abs(a[k]-b[k])))} for k in a.files}
    result={'checks':checks,'all_exactly_equal':all(v['exactly_equal'] for v in checks.values()),
        'scope':'Fresh three-seed CPU refit from frozen features in the same inference environment with four BLAS threads. ECAPA and WeSep features are reused.'}
    dump_json(public/'retraining_check.json',result);print(result)

if __name__=='__main__':main()
