"""Compare fixed and transferred release rules using a shared transcript per task."""
from __future__ import annotations

import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.stage7_pair_probe import LOCAL, ST, REGS, jobs
from scripts.target_benchmark.stage7_group_analysis import write, read, OUT
from scripts.target_benchmark.protocol import canonical, load_json, fingerprint, dump_json, file_hash
from scripts.evaluate import edit_counts


def development():
    examples={x["id"]:x for x in load_json(ROOT/"data/target_speaker_benchmark_v1/examples.json")}
    tasks={(x["source_id"],x["method"]):x for x in load_json(LOCAL/"tasks.json") if x["registration"]==REGS[0]}
    preds=load_json(LOCAL/"stage5/raw_followup/predictions_development.json")
    rows=[]
    for r in preds:
        if r["method"]!="raw_all_03" or r["kind"]=="synthetic_silence":
            continue
        ex=examples[r["source_id"]]
        x,rate=sf.read(ROOT/ex["audio"],dtype="float32")
        if rate!=16000 or file_hash(ROOT/ex["audio"])!=ex["audio_sha256"]:
            raise ValueError("Dev audio changed")
        def span(m):
            return sum(b-a for a,b in tasks[r["source_id"],m]["retained_intervals"])
        hyp=canonical(r["prediction"])
        ref=canonical(ex["reference"])
        rows.append(dict(split="Dev",registration=r["registration"],kind=r["kind"],
                         activity=span("target_vad"),vad=span("vad"),energy=float(10*np.log10(1e-12+np.mean(x.astype(float)**2))),
                         n=len(ref),err=edit_counts(ref,hyp)["errors"],units=len(hyp)))
    if len(rows)!=60 or sum(r["kind"]=="target_absent" for r in rows)!=12:
        raise ValueError("Dev denominator")
    return rows


def apply(rows, k, t):
    p=[r for r in rows if r["kind"]=="conversation"]
    a=[r for r in rows if r["kind"]=="target_absent"]
    n=sum(r["n"] for r in p)
    e=sum(r["err"] if r[k]>=t else r["n"] for r in p)
    nonempty=sum(r["units"]>0 and r[k]>=t for r in a)
    return dict(conversations=len(p),controls=len(a),chars=n,errors=e,cer_pct=100*e/n,
                nonempty=nonempty,nonempty_pct=100*nonempty/len(a),released=sum(r[k]>=t for r in p))


def select():
    d=development()
    cap=apply(d,"activity",.1)["nonempty"]
    config=dict(activity=.1)
    for k in ("energy","vad"):
        grid=sorted({r[k] for r in d})
        config[k]=float(next(t for t in grid+[np.nextafter(grid[-1],np.inf)] if apply(d,k,t)["nonempty"]<=cap))
    e1={r["score"]:float(r["threshold"]) for r in read(ST/"revision/release_budget.csv")
        if r["split"]=="Eval1" and r["registration"]==REGS[0]}
    out=dict(Dev=config,Eval1=e1,scope="First ascending calibration cutoff at or below the same-enrollment nonempty count of conditioned release. Transfer unchanged to both arms.",dev_controls=12,dev_count=cap,eval1_controls=54,eval1_count=11)
    dest=OUT/"calibration.json"
    if dest.exists() and load_json(dest)!=out:
        raise RuntimeError("Calibration rule changed")
    dump_json(dest,out)
    print(out)
    return out


def evaluation():
    from scripts.target_benchmark.stage7_revision import read_inputs
    rr,_,_=read_inputs()
    return [dict(split=r["split"],registration=r["registration"],kind=r["kind"],activity=r["activity"],vad=r["vad"],
                 energy=r["energy"],n=r["n"],err=r["f"],units=r["fu"]) for r in rr]


def extra():
    d=LOCAL/"pair_extension"
    man=load_json(d/"manifest.json")
    routes=load_json(d/"routes.json")
    pred=load_json(d/"decode.json")
    if routes["manifest"]!=fingerprint(man) or pred["routes"]!=fingerprint(routes):
        raise RuntimeError("Inconsistent checkpoints")
    result=[]
    for task,reg,key in jobs("pair_extension",man["tasks"]):
        r=routes["records"][key]
        h=pred["records"][r["waves"]["c30"]]
        ref=canonical(task["reference"])
        result.append(dict(split="Extra",registration=reg,kind=task["kind"],activity=r["activity"],vad=r["vad"],
                           energy=r["energy"],n=len(ref),err=edit_counts(ref,h)["errors"],units=len(h)))
    return result


def transfer():
    config=select()
    data=development()+evaluation()+extra()
    result=[]
    for source in ("Dev","Eval1"):
        for target in ("Dev","Eval1","Eval2","Extra"):
            if source=="Eval1" and target=="Dev":
                continue
            for reg in REGS:
                rows=[r for r in data if r["split"]==target and r["registration"]==reg]
                if not rows:
                    continue
                for k,t in config[source].items():
                    result.append(dict(calibration=source,split=target,registration=reg,score=k,threshold=t,**apply(rows,k,t)))
    write("release_transfer",result)


if __name__=="__main__":
    if "--select" in sys.argv:
        select()
    else:
        transfer()
