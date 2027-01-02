"""Score pair and threshold probes. Reference strings and predictions stay local."""
from __future__ import annotations
import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.target_benchmark.stage7_pair_probe import LOCAL, ST, jobs, REGS
from scripts.target_benchmark.stage7_group_analysis import write, OUT, natural, group
from scripts.target_benchmark.protocol import canonical, load_json, dump_json, file_hash, fingerprint, edit_alignment
from scripts.evaluate import edit_counts

EDGES = (0,.2,.4,.6,.8,1,1.5,2,3,float("inf"))


def checked(mode):
    d=LOCAL/mode
    man=load_json(d/"manifest.json")
    route=load_json(d/"routes.json")
    data=load_json(d/"decode.json")
    if route["manifest"]!=fingerprint(man) or data["routes"]!=fingerprint(route):
        raise ValueError("Stale route or decode cache")
    all_jobs=list(jobs(mode,man["tasks"]))
    if {k for t,reg,k in all_jobs} != set(route["records"]):
        raise ValueError("Job list mismatch")
    waves={w for row in route["records"].values() for w in row["waves"].values()}
    if waves | {"silent"} != set(data["records"]):
        raise ValueError("Decoded waveform mismatch")
    report=dict(protocol=mode,manifest_sha256=file_hash(d/"manifest.json"),base_config=man["config"],
                hard_config=man["hard"],selection=man["selection"],cutoffs=man["cutoffs"],tasks=len(man["tasks"]),
                route_jobs=len(all_jobs),distinct_nonzero_decodes=len(waves-{"silent"}),token_cap_hits=len(data["caps"]),
                route_peak_allocated_mib=route["peak_allocated_mib"],route_peak_reserved_mib=route["peak_reserved_mib"],
                decode_peak_allocated_mib=data["peak_allocated_mib"],decode_peak_reserved_mib=data["peak_reserved_mib"])
    return man,all_jobs,route["records"],data["records"],report


def extra():
    man,all_jobs,routes,pred,report=checked("pair_extension")
    pairs=defaultdict(dict)
    output=[]
    for t,reg,key in all_jobs:
        r=routes[key]
        pair=t["pair"]
        tid=pairs[pair].setdefault(t["source_id"],len(pairs[pair])+1)
        ref=canonical(t["reference"])
        row=dict(split="Extra",session=pair,pair=pair,task=tid,window=t["index"]+1 if t["kind"]=="conversation" else "",
                 kind=t["kind"],registration=reg,chars=len(ref))
        for m,name in (("hard","hard"),("fallback","c30"),("gate","c30")):
            h=pred[r["waves"][name]]
            if m=="gate" and r["activity"]<.1:
                h=""
            c=edit_counts(ref,h)
            for k in ("substitutions","deletions","insertions"):
                row[m+"_"+k[0]]=c[k]
            row[m+"_output_units"]=len(h)
        output.append(row)
    report.update(used_pairs=len(pairs),prior_ids_excluded=18,distinct_participants=len({r["speaker"] for r in man["tasks"]}),
                  screening=man["screening"],common_decode_for_identical_waves=True)
    if report["screening"][2]["reason"]=="missing_audio_or_labels":
        # The original pre-decode log combined extra DA channels and missing channels.
        from scripts.target_benchmark.stage7_prepare import labels_for_session
        loc=LOCAL/"pair_extension"
        n=len(labels_for_session(loc/"audio"/load_json(loc/"order.json")[2])[-1])
        if n!=4:
            raise ValueError("Screening annotation mismatch")
        report["screening"][2]=dict(position=3,reason="speaker_roster",speakers=n)
        report["audit_note"]="Archive position 3 contained four occupants. This corrects a channel-count exclusion label. The retained roster and outcomes are unchanged."
    write("extra_edits",output)
    dump_json(OUT/"extra_report.json",report)
    natural(True)
    print(report)


def utterance_rows(t,h):
    """Reference-side S and D only. Do not localize insertions by arbitrary boundaries."""
    ref=canonical(t["reference"])
    turns=[x for x in sorted(t["intervals"],key=lambda r:r["start"]) if x["speaker"]==t["speaker"] and canonical(x["text"])]
    lengths=[len(canonical(x["text"])) for x in turns]
    if "".join(canonical(x["text"]) for x in turns)!=ref:
        raise ValueError("Canonical reference boundaries changed")
    stats=[dict(duration=round(x["end"]-x["start"],6),chars=n,s=0,d=0) for x,n in zip(turns,lengths)]
    lookup=[i for i,n in enumerate(lengths) for _ in range(n)]
    for op,i,_ in edit_alignment(ref,h):
        if op in ("substitution","deletion"):
            stats[lookup[i]][op[0]]+=1
    c=edit_counts(ref,h)
    if sum(r["s"] for r in stats)!=c["substitutions"] or sum(r["d"] for r in stats)!=c["deletions"]:
        raise ValueError("Edit path differs")
    return stats


def turn_summary(rows):
    n=sum(x["chars"] for x in rows)
    s=sum(x["s"] for x in rows)
    d=sum(x["d"] for x in rows)
    return dict(turns=len(rows),chars=n,s=s,d=d,sd_pct=100*(s+d)/n if n else None,
                deletion_pct=100*d/n if n else None,any_correct=sum(x["s"]+x["d"]<x["chars"] for x in rows))


def by_duration(rows):
    for a,b in zip(EDGES,EDGES[1:]):
        yield f"{a}-{b}",[x for x in rows if a<=x["duration"]<b]
    yield "short",[x for x in rows if x["duration"]<1]
    yield "long",[x for x in rows if x["duration"]>=1]


def replay():
    man,all_jobs,routes,pred,report=checked("cutoff_replay")
    old={}
    for k in ("eval1","eval2"):
        for r in load_json(LOCAL/"stage7"/k/f"results_{k}.json")["rows"]:
            old[r["source_id"],r["registration"],r["method"]]=r
    records=[]
    turn_records=[]
    for t,reg,key in all_jobs:
        r=routes[key]
        ref=canonical(t["reference"])
        prior=10**8
        for m,w in r["waves"].items():
            h=pred[w]
            counts=edit_counts(ref,h)
            if m!="hard":
                if r["added"][m]>prior:
                    raise ValueError("Nonmonotonic support")
                prior=r["added"][m]
            name={"hard":"hard_025","c30":"raw_all_03"}.get(m)
            a=old[t["source_id"],reg,name] if name else None
            if a and counts["reference_units"]!=a["reference_units"]:
                raise ValueError("Reference changed")
            base=dict(split=t["split"],pair=t["pair"],method=m)
            records.append(dict(base,kind=t["kind"],registration=reg,units=len(h),changed=int(w!=r["waves"]["hard"]),
                                archive_errors=a["errors"] if a else None,**counts))
            if t["kind"]=="conversation":
                turn_records.extend(dict(base,**v) for v in utterance_rows(t,h))
    curve=[]
    turns=[]
    for label,rows in [("Pooled",records),*group(records,"split").items(),*group(records,"pair").items()]:
        tt=[r for r in turn_records if label in ("Pooled",r["split"],r["pair"])]
        for method,rr in group(rows,"method").items():
            pp=[r for r in rr if r["kind"]=="conversation"]
            n=sum(r["reference_units"] for r in pp)
            err=sum(r["errors"] for r in pp)
            compare=pp[0]["archive_errors"] is not None
            row=dict(group=label,method=method,tasks=len(pp),chars=n,errors=err,cer_pct=100*err/n,
                     changed_waveforms=sum(r["changed"] for r in pp),
                     archived_errors=sum(r["archive_errors"] for r in pp) if compare else None,
                     different_edit_totals=sum(r["archive_errors"]!=r["errors"] for r in pp) if compare else None)
            for k in ("substitutions","deletions","insertions"):
                row[k]=sum(r[k] for r in pp)
            for reg in REGS:
                ab=[r for r in rr if r["kind"]=="target_absent" and r["registration"]==reg]
                row[reg+"_controls"]=len(ab)
                row[reg+"_nonempty"]=sum(r["units"]>0 for r in ab)
                row[reg+"_units"]=sum(r["units"] for r in ab)
            curve.append(row)
            tt_m=[t for t in tt if t["method"]==method]
            if turn_summary(tt_m)["chars"]!=n:
                raise ValueError("Lost characters")
            for duration,ss in by_duration(tt_m):
                turns.append(dict(group=label,method=method,duration_bin=duration,**turn_summary(ss)))
    write("cutoff_summary",curve)
    write("turn_errors",turns)
    dump_json(OUT/"cutoff_report.json",report)
    print(report)


if __name__=="__main__":
    if sys.argv[1]=="extra":
        extra()
    elif sys.argv[1]=="replay":
        replay()
    else:
        raise ValueError("Expected extra or replay")
