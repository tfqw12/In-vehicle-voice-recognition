"""Public, text-free group sensitivity estimates for natural and remixed speech."""
from __future__ import annotations

import csv
import itertools
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ST = ROOT / "results/public/target_speaker_v1/stage7"
OUT = ST / "groups"
REGS = ("same_session", "wrong_speaker")
SEED = 271226


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def group(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r[key]].append(r)
    return dict(sorted(d.items()))


def counts(rows):
    """Count all windows of a pair, keeping both directions together."""
    p = [r for r in rows if r["kind"]=="conversation"]
    a = [r for r in rows if r["kind"]=="target_absent"]
    n = sum(int(r["chars"]) for r in p)
    if not n or not a or any(int(r["chars"]) for r in a):
        raise ValueError("Invalid denominator")
    d = dict(sessions=len(group(rows,"session")), conversations=len(p), chars=n, controls=len(a))
    for m in ("hard","fallback","gate"):
        for op in "sdi":
            d[m+"_"+op] = sum(int(r[m+"_"+op]) for r in p)
        d[m+"_errors"] = sum(d[m+"_"+op] for op in "sdi")
        d[m+"_nonempty"] = sum(int(r[m+"_output_units"])>0 for r in a)
        d[m+"_absent_units"] = sum(int(r[m+"_output_units"]) for r in a)
    return d


ENDPOINTS = {
    "fallback_cer":("hard_errors","fallback_errors","chars"),
    "release_cer":("fallback_errors","gate_errors","chars"),
    "fallback_absent":("hard_nonempty","fallback_nonempty","controls"),
    "release_absent":("fallback_nonempty","gate_nonempty","controls"),
}


def measures(d):
    out = dict(d)
    for name,(a,b,n) in ENDPOINTS.items():
        out[name+"_pp"] = 100*(d[b]-d[a])/d[n]
    return out


def merge(blocks):
    return {k:sum(x[k] for x in blocks) for k in blocks[0]}


def indices(label, pairs):
    if label=="Extra":
        return np.random.default_rng(SEED).integers(len(pairs),size=(50000,len(pairs)))
    if len(pairs) not in (3,6):
        raise ValueError("Unexpected Eval group count")
    draws = np.array(list(itertools.product(range(3),repeat=3)))
    if len(pairs)==3:
        return draws
    if not all(key.startswith("Eval1-") for key in pairs[:3]):
        raise ValueError("Stratification order changed")
    return np.array([np.concatenate((a,b+3)) for a in draws for b in draws])


def natural(extra=False):
    orig = read(ST/"revision/paired_edits.csv")
    groups = {**group(orig,"split"),"Pooled":orig}
    if extra:
        groups["Extra"] = read(OUT/"extra_edits.csv")
    indiv, leave, summary = [], [], []
    for label, rows in groups.items():
        trial_keys = {(r["session"],r["task"],r["registration"]) for r in rows}
        if len(rows)!=len(trial_keys) or any((r["session"],r["task"],reg) not in trial_keys for r in rows for reg in REGS):
            raise ValueError("Missing or duplicate paired trial")
        for reg in REGS:
            by_pair=group([r for r in rows if r["registration"]==reg],"pair")
            blocks = [counts(v) for v in by_pair.values()]
            draws = indices(label,list(by_pair))
            for j,(pair,block) in enumerate(zip(by_pair,blocks)):
                if label!="Pooled":
                    indiv.append(dict(split=label,registration=reg,pair=pair,**measures(block)))
                rest = blocks[:j]+blocks[j+1:]
                row = dict(split=label,registration=reg,omitted=pair,remaining_pairs=len(rest),
                           **measures(merge(rest)))
                for name in ENDPOINTS:
                    row[name+"_macro_pp"]=np.mean([measures(v)[name+"_pp"] for v in rest])
                leave.append(row)
            for name,(a,b,n) in ENDPOINTS.items():
                x=np.array([[d[a],d[b],d[n]] for d in blocks])
                per=100*(x[:,1]-x[:,0])/x[:,2]
                before,after,den=x.sum(0)
                sample=x[draws].sum(1)
                rep=100*(sample[:,1]-sample[:,0])/sample[:,2]
                macro=per[draws].mean(1)
                lopo=[r[name+"_pp"] for r in leave if r["split"]==label and r["registration"]==reg]
                ml=[r[name+"_macro_pp"] for r in leave if r["split"]==label and r["registration"]==reg]
                summary.append(dict(split=label,registration=reg,contrast=name,pairs=len(x),draws=len(draws),
                                    before=before,after=after,denominator=den,
                                    before_pct=100*before/den,after_pct=100*after/den,
                                    delta_pp=100*(after-before)/den,low=np.quantile(rep,.025,method="inverted_cdf"),high=np.quantile(rep,.975,method="inverted_cdf"),
                                    lopo_min=min(lopo),lopo_max=max(lopo),macro_pp=np.mean(per),
                                    macro_low=np.quantile(macro,.025,method="inverted_cdf"),macro_high=np.quantile(macro,.975,method="inverted_cdf"),
                                    macro_lopo_min=min(ml),macro_lopo_max=max(ml),
                                    negative=int((per<0).sum()),zero=int((per==0).sum()),positive=int((per>0).sum())))
    write("pair_effects",indiv)
    write("pair_omissions",leave)
    write("pair_summary",summary)
    return summary


def mixtures(filename):
    rows = read(ST/filename/"controlled_source_task_metrics.csv")
    out = {}
    for r in rows:
        if not r["condition"].startswith("overlap"):
            continue
        key = r["pair_id"],r["condition"]
        d = out.setdefault(key, {})
        if r["method"] in d:
            raise ValueError("Duplicate remix row")
        d[r["method"]] = r
    result=[]
    for (key,level),d in sorted(out.items()):
        f,h=d["fallback"],d["hard_025"]
        added=int(f["added_samples"])>0
        if not added and int(f["text_changed_vs_hard"]):
            raise ValueError("Changed text without an addition")
        if added and (int(d["repeat_hard"]["text_changed_vs_hard"]) or int(d["repeat_fallback"]["text_changed_vs_fallback"])):
            raise ValueError("Unstable re-decode")
        rec=dict(pair=key,level=level,split=f["split"],session=f["session_id_hash"],n=int(f["reference_units"]),
                 added=int(added),seconds=float(f["added_seconds"]),u=float(f["added_target_component_energy"]),
                 v=float(f["added_competitor_component_energy"]),t_si=f["added_target_si_sdr_db"],
                 c_si=f["added_competitor_si_sdr_db"])
        for m in ("hard_025","fallback","add_target","add_competitor"):
            r = d[m] if m in d else h
            if int(r["reference_units"])!=rec["n"] or (added and m not in d):
                raise ValueError("Invalid intervention")
            for k in ("errors","substitutions","deletions","insertions"):
                rec[m+"_"+k] = int(r[k])
        result.append(rec)
    if any(len(s)!=4 for s in group(result,"pair").values()):
        raise ValueError("Missing gain levels")
    return result


def cluster_totals(rows):
    summed = ("n","u","v","added","seconds","hard_025_errors","fallback_errors","add_target_errors","add_competitor_errors")
    return {key:{k:sum(r[k] for r in subset) for k in summed} for key,subset in group(rows,"pair").items()}


def resample_ids(records):
    """All four levels travel together. Preserve Eval1/Eval2 counts."""
    rng = np.random.default_rng(SEED)
    keys = list(records)
    return np.column_stack([rng.choice(idx,size=(20000,len(idx))) for split in ("eval1","eval2")
                            for idx in [[i for i,k in enumerate(keys) if k.startswith(split)]]])


def describe(label,rows):
    blocks=cluster_totals(rows)
    draw=resample_ids(blocks)
    def values(k):
        return np.array([v[k] for v in blocks.values()])
    def qs(x):
        return np.quantile(x,[.025,.975])
    def estimate(num,den):
        v=den[draw].sum(1)
        if np.any(v<=0):
            raise ValueError("Undefined cluster resample")
        return 100*num[draw].sum(1)/v
    share=estimate(values("v"),values("u")+values("v"))
    delta=estimate(values("fallback_errors")-values("hard_025_errors"),values("n"))
    omitted = []
    for key in blocks:
        rest=[b for k,b in blocks.items() if k!=key]
        d=merge(rest)
        omitted.append(dict(condition=label,omitted=key,remaining=len(rest),added=d["added"],
                            competitor_pct=100*d["v"]/(d["u"]+d["v"]),
                            delta_pp=100*(d["fallback_errors"]-d["hard_025_errors"])/d["n"]))
    results=[]
    for subset, rr in (("all",rows),("added",[r for r in rows if r["added"]])):
        b=merge(list(cluster_totals(rr).values()))
        row=dict(condition=label,subset=subset,clips=len(rr),utterance_pairs=len(group(rr,"pair")),
                 target_sessions=len(group(rr,"session")),chars=b["n"],added=b["added"],added_s=b["seconds"],
                 competitor_dominant=sum(r["v"]>r["u"] for r in rr),competitor_pct=100*b["v"]/(b["u"]+b["v"]),
                 target_si=np.median([float(r["t_si"]) for r in rr if r["t_si"]]),
                 competitor_si=np.median([float(r["c_si"]) for r in rr if r["c_si"]]),
                 share_low=qs(share)[0],share_high=qs(share)[1],
                 all_delta_low=qs(delta)[0],all_delta_high=qs(delta)[1])
        for m in ("hard_025","fallback","add_target","add_competitor"):
            row[m+"_cer"]=100*b[m+"_errors"]/b["n"]
            for k in ("errors","substitutions","deletions","insertions"):
                row[m+"_"+k] = sum(r[m+"_"+k] for r in rr)
        results.append(row)
    return results,omitted,delta


def controlled():
    near=mixtures("controlled_source_mixture")
    far=mixtures("controlled_far_field")
    far_ids=set(group(far,"pair"))
    matched=[r for r in near if r["pair"] in far_ids]
    if [(r["pair"],r["level"],r["n"],r["session"]) for r in matched]!=[(r["pair"],r["level"],r["n"],r["session"]) for r in far]:
        raise ValueError("Matched source panel changed")
    rows,leave,est=[],[],{}
    for name,rr in (("near_all",near),("near_matched",matched),("far_matched",far)):
        stats,omissions,delta=describe(name,rr)
        rows+=stats
        leave+=omissions
        est[name]=delta
    gap=est["far_matched"]-est["near_matched"]
    d=[r["fallback_cer"]-r["hard_025_cer"] for r in rows if r["subset"]=="all"]
    write("remix_summary",rows)
    write("remix_omissions",leave)
    write("matched_remix_difference",[dict(contrast="far_minus_near_change",draws=len(gap),delta_pp=d[2]-d[1],
           low_pp=np.quantile(gap,.025),high_pp=np.quantile(gap,.975),
           both_added=sum(a["added"]*b["added"] for a,b in zip(matched,far)))])
    return rows


if __name__=="__main__":
    natural((OUT/"extra_edits.csv").exists())
    controlled()
