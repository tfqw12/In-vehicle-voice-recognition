"""Post-hoc, paired activity-gate error stratification on locked Eval1/Eval2 outputs.

Uses frozen per-task S/D/I counts and corpus speaker intervals. It performs no
model inference and writes aggregate-only public outputs.
"""
from __future__ import annotations
import csv, hashlib, json, math, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/public/target_speaker_v1/stage7"
LOCAL = ROOT / "results/local/target_speaker_v1/stage7"
SEED = 20261230
REPLICATES = 20000

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def merge(intervals):
    out=[]
    for a,b in sorted(intervals):
        if b<=a: continue
        if out and a<=out[-1][1]: out[-1]=(out[-1][0],max(out[-1][1],b))
        else: out.append((a,b))
    return out

def overlap_seconds(a, b):
    aa,bb=merge(a),merge(b); i=j=0; total=0.0
    while i<len(aa) and j<len(bb):
        total += max(0.0,min(aa[i][1],bb[j][1])-max(aa[i][0],bb[j][0]))
        if aa[i][1] < bb[j][1]: i+=1
        else: j+=1
    return total

def nearfield_map(folder: Path):
    result={}
    for tg in folder.glob("DA*.TextGrid"):
        text=tg.read_text(encoding="utf-8",errors="replace")
        match=re.search(r'name\s*=\s*"([^"]+)"',text)
        if match: result[match.group(1)]=tg.with_suffix(".wav")
    return result

def load_split(split: str):
    key=split.lower(); base=LOCAL/key
    task_path=base/"tasks.json"; result_path=base/f"results_{key}.json"
    tasks=json.loads(task_path.read_text(encoding="utf-8"))
    rows=json.loads(result_path.read_text(encoding="utf-8"))["rows"]
    paired={}
    for row in rows:
        if row["registration"]!="same_session" or row["kind"]!="conversation": continue
        if row["method"] in ("raw_all_03","raw_all_03_presence_gate"):
            paired.setdefault(row["source_id"],{})[row["method"]]=row
    maps={}; audio={}; records=[]
    for task in tasks:
        if task["kind"]!="conversation" or task["source_id"] not in paired: continue
        pair=paired[task["source_id"]]
        if set(pair)!={"raw_all_03","raw_all_03_presence_gate"}: continue
        target=task["speaker"]; session=task["session"]
        if session not in maps: maps[session]=nearfield_map(base/"audio"/session)
        path=maps[session].get(target)
        if path is None: raise ValueError(f"No DA reference for target in {split}/{session}")
        if (session,target) not in audio: audio[(session,target)]=sf.read(path,dtype="float32")[0]
        wave=audio[(session,target)]
        target_iv=[(float(x["start"]),float(x["end"])) for x in task["intervals"] if x["speaker"]==target]
        other_iv=[(float(x["start"]),float(x["end"])) for x in task["intervals"] if x["speaker"]!=target]
        tsec=sum(b-a for a,b in merge(target_iv))
        ov=overlap_seconds(target_iv,other_iv)
        parts=[]
        for a,b in merge(target_iv):
            lo=max(0,round(a*16000)); hi=min(len(wave),round(b*16000))
            if hi>lo: parts.append(wave[lo:hi])
        joined=np.concatenate(parts) if parts else np.zeros(1,dtype=np.float32)
        rms=float(np.sqrt(np.mean(joined.astype(np.float64)**2)+1e-20))
        dbfs=20*math.log10(max(rms,1e-10))
        raw=pair["raw_all_03"]; gate=pair["raw_all_03_presence_gate"]
        if raw["reference_units"]!=gate["reference_units"]: raise ValueError("Reference mismatch")
        records.append({"split":split,"session":session,"target_seconds":tsec,"overlap_seconds":ov,"target_rms_dbfs":dbfs,
          "ref":raw["reference_units"],"raw_s":raw["substitutions"],"raw_d":raw["deletions"],"raw_i":raw["insertions"],
          "gate_s":gate["substitutions"],"gate_d":gate["deletions"],"gate_i":gate["insertions"]})
    duration_q=np.quantile([r["target_seconds"] for r in records],[.25,.75])
    energy_q=np.quantile([r["target_rms_dbfs"] for r in records],[.25,.75])
    for r in records:
        r["low_activity_q1"]=r["target_seconds"]<=duration_q[0]
        r["high_activity_q4"]=r["target_seconds"]>=duration_q[1]
        r["low_energy_q1"]=r["target_rms_dbfs"]<=energy_q[0]
        r["high_energy_q4"]=r["target_rms_dbfs"]>=energy_q[1]
        r["overlap_any"]=r["overlap_seconds"]>.05
    return records,{"duration_q25_seconds":float(duration_q[0]),"duration_q75_seconds":float(duration_q[1]),
                    "nearfield_rms_q25_dbfs":float(energy_q[0]),"nearfield_rms_q75_dbfs":float(energy_q[1]),
                    "tasks":len(records),"sessions":len({r["session"] for r in records})},[sha(task_path),sha(result_path)]

def counts(rows):
    return {k:sum(r[k] for r in rows) for k in ("ref","raw_s","raw_d","raw_i","gate_s","gate_d","gate_i")}

def values(c):
    raw=c["raw_s"]+c["raw_d"]+c["raw_i"]
    gate=c["gate_s"]+c["gate_d"]+c["gate_i"]
    if not c["ref"]: return None,None,None
    return 100*raw/c["ref"],100*gate/c["ref"],100*(gate-raw)/c["ref"]

def bootstrap_delta(rows_by_split, select, rng):
    session_maps={}
    for split,rows in rows_by_split.items():
        grouped=defaultdict(list)
        for r in rows:
            if select(r): grouped[r["session"]].append(r)
        session_maps[split]=grouped
    splits=list(rows_by_split); draws=[]
    for _ in range(REPLICATES):
        totals=defaultdict(int)
        for split in splits:
            groups=session_maps[split]; sessions=sorted({r["session"] for r in rows_by_split[split]})
            sampled=rng.choice(sessions,size=len(sessions),replace=True)
            for sess in sampled:
                for r in groups.get(sess,[]):
                    for k,v in r.items():
                        if k in ("ref","raw_s","raw_d","raw_i","gate_s","gate_d","gate_i"): totals[k]+=v
        _,_,delta=values(totals)
        if delta is not None: draws.append(delta)
    return [float(np.quantile(draws,.025)),float(np.quantile(draws,.975))] if draws else [None,None]

def main():
    by_split={}; metadata={}; inputs={}
    for split in ("Eval1","Eval2"):
        rows,meta,hashes=load_split(split); by_split[split]=rows; metadata[split]=meta
        inputs[split]={"tasks_sha256":hashes[0],"paired_task_results_sha256":hashes[1]}
    selectors={
      "all":lambda r:True,
      "low_target_activity_Q1":lambda r:r["low_activity_q1"],
      "high_target_activity_Q4":lambda r:r["high_activity_q4"],
      "any_annotated_overlap":lambda r:r["overlap_any"],
      "no_annotated_overlap":lambda r:not r["overlap_any"],
      "low_target_nearfield_energy_Q1":lambda r:r["low_energy_q1"],
      "high_target_nearfield_energy_Q4":lambda r:r["high_energy_q4"],
    }
    rng=np.random.default_rng(SEED); out=[]
    sets={"Eval1":by_split["Eval1"],"Eval2":by_split["Eval2"],"Eval1+Eval2":by_split["Eval1"]+by_split["Eval2"]}
    for set_name,rows in sets.items():
        for label,selector in selectors.items():
            selected=[r for r in rows if selector(r)]; c=counts(selected); raw,gate,delta=values(c)
            if set_name=="Eval1+Eval2": ci=bootstrap_delta(by_split,selector,rng)
            else: ci=bootstrap_delta({set_name:rows},selector,rng)
            out.append({"set":set_name,"stratum":label,"tasks":len(selected),"sessions":len({(r["split"],r["session"]) for r in selected}),
             "reference_characters":c["ref"],"raw_fallback_CER_percent":round(raw,3) if raw is not None else None,
             "activity_gate_CER_percent":round(gate,3) if gate is not None else None,"gate_minus_fallback_pp":round(delta,3) if delta is not None else None,
             "session_bootstrap_CI95_low_pp":round(ci[0],3) if ci[0] is not None else None,
             "session_bootstrap_CI95_high_pp":round(ci[1],3) if ci[1] is not None else None})
    OUT.mkdir(parents=True,exist_ok=True)
    csv_path=OUT/"gate_stratified_activity_audit.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    payload={"analysis":"post-hoc paired target-present CER strata using frozen per-task ASR counts; no model inference",
      "enrollment":"same-session only","duration_strata":"within each split, lower and upper quartiles of total annotated target-speech seconds per task",
      "energy_strata":"within each split, lower and upper quartiles of RMS over target-speaker DA nearfield samples in annotated target intervals",
      "overlap_rule":"any annotated target/competitor interval intersection greater than 50 ms",
      "uncertainty":"20,000 percentile bootstrap replicates, sessions resampled with replacement within each split",
      "seed":SEED,"split_metadata":metadata,"input_sha256":inputs,"results":out,
      "scope":"Window-level descriptive effect-modifier audit. The strata are post-hoc and do not identify word-level causality or a calibrated low-energy threshold.",
      "public_output":csv_path.name}
    json_path=OUT/"gate_stratified_activity_audit.json"
    json_path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(payload,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
