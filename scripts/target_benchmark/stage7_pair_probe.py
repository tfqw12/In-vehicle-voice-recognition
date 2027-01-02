"""Separate evaluation on previously unused pairs and a paired cutoff replay.

The pair probe selects by archive position, labels and enrollment only. The
cutoff replay uses the original Eval1/2 tasks. No outcome informs routing.
Only aggregate counts, anonymous identifiers and protocol hashes leave LOCAL.
"""
from __future__ import annotations

import argparse
import tarfile
import re
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.target_benchmark.protocol import canonical, dump_json, file_hash, load_json, fingerprint
from scripts.target_benchmark.stage7_prepare import labels_for_session, build_tasks
from scripts.target_benchmark.stage7_inventory import speaker_stats
from scripts.target_benchmark.stage5_raw import config as raw_config, raw_wave
from scripts.target_benchmark.stage7_benchmark import route_pair, patch_silero_jit_loader_for_windows_paths

LOCAL = ROOT / "results/local/target_speaker_v1"
ST = ROOT / "results/public/target_speaker_v1/stage7"
CONTROL = ROOT / "configs/target_speaker_pair_extension.json"
REGS = ("same_session", "wrong_speaker")
BASE = ROOT / "configs/target_speaker_v1.json"
HARD = ROOT / "configs/target_speaker_stage4.json"
CUTOFFS = (.20, .25, .30, .35, .40)


def read_archive(archive):
    """Recreate the same archive prefix locally from the official download."""
    local = LOCAL/"pair_extension"
    order=[]
    with tarfile.open(archive,mode="r|gz") as tar:
        for entry in tar:
            parts=entry.name.split("/")
            if not entry.isfile() or len(parts)<3 or not re.fullmatch(r"[0-9]{3}",parts[1]):
                continue
            sid=parts[1]
            if not order or sid!=order[-1]:
                if sid in order:
                    raise ValueError("Non-contiguous session")
                if len(order)>=load_json(CONTROL)["limit_sessions"]:
                    break
                order.append(sid)
            name=parts[-1]
            if not re.fullmatch(r"(DA[0-9]+|DX01C01)\.(wav|TextGrid)",name):
                continue
            path=local/"audio"/sid/name
            path.parent.mkdir(parents=True,exist_ok=True)
            data=tar.extractfile(entry).read()
            if len(data)!=entry.size:
                raise ValueError("Short member")
            if path.exists() and path.read_bytes()!=data:
                raise ValueError("Local source differs")
            path.write_bytes(data)
    dump_json(local/"order.json",order)


def identity_set():
    used = {r["target_speaker"] for r in load_json(ROOT/"data/target_speaker_benchmark_v1/examples.json")}
    for split in ("eval1", "eval2"):
        inventory = load_json(ST/f"{split}_inventory.json")["sessions"]
        used.update(s for row in inventory for s in row["speakers"])
    if len(used) != 18:
        raise ValueError("Incomplete identity exclusion set")
    return used


def prepare_extra():
    c = load_json(CONTROL)
    local = LOCAL/"pair_extension"
    ids = load_json(local/"order.json")[:c["limit_sessions"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated archive session")
    used = identity_set()
    selected, audit, tasks = set(), [], []
    for position, sid in enumerate(ids, 1):
        path = local/"audio"/sid
        near, far, people = labels_for_session(path)
        reason = "included"
        if not far or len(near) != 2 or any(not (path/(ch+".wav")).exists() for ch in (*near, "DX01C01")):
            reason = "missing_audio_or_labels"
        elif len(people) != 2 or {r["speaker"] for r in far} != set(people):
            reason = "speaker_roster"
        elif set(people) & used:
            reason = "previous_partition"
        elif set(people) & selected:
            reason = "repeated_identity"
        elif not all(s["registration_1s_available"] for s in speaker_stats(near)):
            reason = "insufficient_enrollment"
        else:
            items, _, _ = build_tasks(None, "Extra", sid, local, pre_extracted=True)
            if any(row["registrations"]["same_session"]["seconds"] != 1.0 for row in items):
                reason = "short_enrollment"
            elif any(sum(x["kind"]=="conversation" and x["speaker"]==s for x in items) != 8 for s in people):
                reason = "incomplete_conversation"
            elif any(not any(x["kind"]=="target_absent" and x["speaker"]==s for x in items) for s in people):
                reason = "missing_controls"
            elif not sum(len(canonical(x["reference"])) for x in items):
                reason = "no_reference"
            else:
                selected.update(people)
                for x in items:
                    x["pair"] = f"Extra-P{len(selected)//2:02d}"
                    x["subset"] = "train_archive_unseen_pairs"
                    tasks.append(x)
        audit.append(dict(position=position, reason=reason))
        if len(selected)//2 == c["limit_pairs"]:
            break
    if len(selected)//2 < c["limit_pairs"] and len(ids) < c["limit_sessions"]:
        raise RuntimeError("Archive prefix incomplete")
    if used & selected or len(selected) != 2*len({t["pair"] for t in tasks}):
        raise RuntimeError("Speaker overlap")
    return tasks, audit


def eval_tasks():
    tasks = []
    for name in ("eval1", "eval2"):
        rows = load_json(LOCAL/"stage7"/name/"tasks.json")
        pairs = {}
        for sid in sorted({t["session"] for t in rows}):
            group = [t for t in rows if t["session"]==sid]
            people = tuple(sorted({t["speaker"] for t in group}))
            pair = pairs.setdefault(people, f'{group[0]["split"]}-P{len(pairs)+1}')
            for t in group:
                t["pair"] = pair
                tasks.append(t)
    return tasks, []


def prepare(mode):
    dst = LOCAL/mode
    tasks, audit = prepare_extra() if mode == "pair_extension" else eval_tasks()
    protocol = dict(mode=mode, config=file_hash(BASE), hard=file_hash(HARD),
                    fallback=raw_config(), cutoffs=list(CUTOFFS) if mode=="cutoff_replay" else [.3],
                    selection=file_hash(CONTROL) if mode=="pair_extension" else None,
                    tasks=tasks, screening=audit)
    p = dst/"manifest.json"
    if p.exists() and load_json(p) != protocol:
        raise ValueError("Manifest changed")
    dump_json(p, protocol)
    print(mode, len(tasks), len({r["pair"] for r in tasks}), file_hash(p), audit, flush=True)


def jobs(mode, tasks):
    for t in tasks:
        for reg in REGS:
            if mode == "cutoff_replay" and t["kind"] == "conversation" and reg != REGS[0]:
                continue
            yield t, reg, t["source_id"]+"__"+reg


def route(mode):
    import torch
    from scripts.target_benchmark.frontends import LocalFrontends

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    patch_silero_jit_loader_for_windows_paths()
    dst = LOCAL/mode
    (dst/"waves").mkdir(parents=True, exist_ok=True)
    manifest = load_json(dst/"manifest.json")
    route_path = dst/"routes.json"
    saved = load_json(route_path) if route_path.exists() else dict(records={}, manifest=fingerprint(manifest))
    if saved["manifest"] != fingerprint(manifest):
        raise RuntimeError("Stale routes")
    front = LocalFrontends(load_json(BASE))
    c, hardc = raw_config(), load_json(HARD)
    if c != manifest["fallback"] or file_hash(BASE)!=manifest["config"] or file_hash(HARD)!=manifest["hard"]:
        raise ValueError("Routing settings changed")
    jobs_list = list(jobs(mode,manifest["tasks"]))
    start = time.perf_counter()
    for i, (t, reg, key) in enumerate(jobs_list, 1):
        if key in saved["records"]:
            continue
        meta = t["registrations"][reg]
        if file_hash(ROOT/t["audio"])!=t["audio_sha256"] or file_hash(ROOT/meta["audio"])!=meta["sha256"]:
            raise ValueError("Changed audio")
        x, rate = sf.read(ROOT/t["audio"], dtype="float32")
        if rate!=16000 or x.ndim!=1:
            raise ValueError("Channel mismatch")
        details = {}
        h, f, activity = route_pair(front, x, ROOT/meta["audio"], c, hardc, details=details)
        waves = {"hard":h}
        v = next(v for v in c["variants"] if v["name"]=="raw_all_03")
        for cutoff in manifest["cutoffs"]:
            y, _ = raw_wave(x, h, details["extracted"], details["islands"], dict(v,threshold=cutoff), c)
            if cutoff==.3 and not np.array_equal(f,y):
                raise ValueError("Frozen route mismatch")
            waves[f"c{round(100*cutoff)}"] = y
        keys, added = {}, {}
        for name,wave in waves.items():
            ident = hashlib.sha256(wave.tobytes()).hexdigest() if np.any(wave) else "silent"
            p = dst/"waves"/(ident+".wav")
            if ident!="silent" and not p.exists():
                sf.write(p,wave,rate,subtype="FLOAT")
            keys[name] = ident
            added[name] = int(np.sum((h==0)&(wave!=0)))
        saved["records"][key] = dict(waves=keys, added=added, activity=activity, vad=details["vad"],
                                     energy=float(10*np.log10(1e-12 + np.mean(x.astype(float)**2))))
        if i%10==0 or i==len(jobs_list) or i==1:
            saved["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
            saved["peak_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20
            dump_json(route_path,saved)
            print(i,len(jobs_list),round(time.perf_counter()-start,2),saved["peak_allocated_mib"],flush=True)


def decode(mode):
    from deployment.asr_engine import ASREngine
    dst = LOCAL/mode
    manifest = load_json(dst/"manifest.json")
    routed = load_json(dst/"routes.json")
    if routed["manifest"]!=fingerprint(manifest) or set(routed["records"])!={k for t,r,k in jobs(mode,manifest["tasks"])}:
        raise ValueError("Incomplete or stale routing")
    base = load_json(BASE)["asr"]
    engine = ASREngine(root=ROOT,attention=base["attention"],max_new_tokens=base["max_new_tokens"],
                       chunk_mode=base["chunk_mode"],chunk_seconds=base["chunk_seconds"],
                       chunk_overlap_seconds=base["chunk_overlap_seconds"])
    path = dst/"decode.json"
    data = load_json(path) if path.exists() else dict(routes=fingerprint(routed), records={"silent":""}, caps=[])
    if data["routes"]!=fingerprint(routed):
        raise ValueError("Stale decode")
    ordered = dict.fromkeys(w for v in routed["records"].values() for w in v["waves"].values())
    pending = [w for w in ordered if w not in data["records"]]
    start = time.perf_counter()
    for i in range(0,len(pending),4):
        group = pending[i:i+4]
        waves = [sf.read(dst/"waves"/(w+".wav"),dtype="float32")[0] for w in group]
        if any(hashlib.sha256(x.tobytes()).hexdigest()!=w for x,w in zip(waves,group)):
            raise ValueError("Wave hash mismatch")
        pred = engine.transcribe_batch(waves,["Chinese"]*len(group),[""]*len(group))
        for ident,item in zip(group,pred,strict=True):
            data["records"][ident] = canonical(item["text"])
            if item.get("token_cap_hit"):
                data["caps"].append(ident)
        if i%40==0 or i+4>=len(pending):
            data["peak_allocated_mib"] = engine.torch.cuda.max_memory_allocated()/2**20
            data["peak_reserved_mib"] = engine.torch.cuda.max_memory_reserved()/2**20
            dump_json(path,data)
            print(i+len(group),len(pending),round(time.perf_counter()-start,2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Official train.tar.gz, used by pair_extension prepare")
    parser.add_argument("mode",choices=["pair_extension","cutoff_replay"])
    parser.add_argument("phase",choices=["prepare","route","decode"])
    args = parser.parse_args()
    if args.archive:
        if (args.mode,args.phase)!=("pair_extension","prepare"):
            parser.error("--archive is only for extra pair preparation")
        read_archive(args.archive)
    {"prepare":prepare,"route":route,"decode":decode}[args.phase](args.mode)
