"""Inventory the authorized local archive and freeze a speaker-disjoint protocol."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.prepare_aishell5_car import parse_textgrid
from scripts.target_benchmark.protocol import (assign_splits, canonical, conversation_windows, dump_json,
    evenly_select, file_hash, fingerprint, intersection_seconds, load_json, relative)


def extract_sources(archive, output):
    inventory = []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            match = re.fullmatch(r"Dev/(\d{3})/((?:DA\d+|DX01C01)\.(?:wav|TextGrid))", member.name)
            inventory.append({"member": member.name, "bytes": member.size, "selected": bool(match)})
            if not match:
                continue
            session, name = match.groups()
            path = output / session / name
            if path.exists() and path.stat().st_size == member.size:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, path.open("wb") as destination:
                shutil.copyfileobj(source, destination)
    return inventory


def read_labels(path):
    return [x for x in parse_textgrid(path.read_text(encoding="utf-8-sig")) if canonical(x["text"])]


def make_enrollment(labels, speaker, nearfield, reserve, seconds, output):
    wave, rate = sf.read(nearfield, dtype="float32")
    others = [(x["start"], x["end"]) for x in labels if x["speaker"] != speaker]
    candidates = [x for x in labels if x["speaker"] == speaker and x["end"] <= reserve
                  and x["end"]-x["start"] >= .5
                  and intersection_seconds(others, max(0, x["start"]-.1), x["end"]+.1) == 0]
    parts, spans, remaining = [], [], round(seconds * rate)
    for row in sorted(candidates, key=lambda x: x["start"]):
        if remaining <= 0:
            break
        a = round(row["start"] * rate)
        b = min(round(row["end"] * rate), a + remaining)
        if b <= a:
            continue
        parts.append(wave[a:b]); spans.append([a/rate,b/rate]); remaining -= b-a
    if not parts or sum(map(len, parts))/rate < .5:
        raise ValueError(f"Insufficient reserved solo enrollment for {nearfield} {speaker}")
    result = np.concatenate(parts)
    sf.write(output, result, rate, subtype="FLOAT")
    return {"audio": relative(output), "seconds": len(result)/rate, "source_spans": spans,
            "speaker": speaker, "source_session": nearfield.parent.name, "sha256": file_hash(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/target_speaker_v1.json")
    args = parser.parse_args()
    config = load_json(args.config)
    data, public = ROOT/config["data_dir"], ROOT/config["public_dir"]
    data.mkdir(parents=True, exist_ok=True)
    protocol_path = data/"protocol.json"
    if protocol_path.exists():
        old = load_json(protocol_path)
        if old["config_sha256"] != fingerprint(config):
            raise ValueError("Frozen protocol differs from config, choose a new version")
        print("Existing frozen protocol", protocol_path, flush=True)
        return
    archive = ROOT/config["source_archive"]
    members = extract_sources(archive, data/"raw")
    sessions, labels_by_session, enrollment = [], {}, {}
    reserve_by_session = {}
    (data/"enrollment").mkdir(exist_ok=True)
    for folder in sorted((data/"raw").iterdir()):
        if not folder.is_dir():
            continue
        farfield_labels = read_labels(folder/"DX01C01.TextGrid")
        labels = sorted([row for label_path in sorted(folder.glob("DA*.TextGrid")) for row in read_labels(label_path)], key=lambda x:(x["start"],x["speaker"]))
        labels_by_session[folder.name] = labels
        channels, checks = {}, []
        reserve = float(config["enrollment_reserve_seconds"])
        for sp in sorted({x["speaker"] for x in labels}):
            other = [(x["start"],x["end"]) for x in labels if x["speaker"] != sp]
            total = 0.
            for x in sorted(labels, key=lambda x:x["start"]):
                if x["speaker"] != sp or x["end"]-x["start"] < .5 or intersection_seconds(other,max(0,x["start"]-.1),x["end"]+.1)>0:
                    continue
                total += x["end"]-x["start"]
                if total >= config["enrollment_seconds"]:
                    reserve = max(reserve,x["end"]+.2)
                    break
            else:
                raise ValueError(f"Insufficient solo enrollment in session {folder.name} speaker {sp}")
        reserve_by_session[folder.name] = reserve
        for path in sorted(folder.glob("DA*.TextGrid")):
            near_labels = read_labels(path)
            speakers = sorted({x["speaker"] for x in near_labels})
            if len(speakers) != 1:
                raise ValueError(f"Expected one nearfield speaker in {path}")
            speaker = speakers[0]
            channels[speaker] = path.stem
            far = {(round(x["start"],3), round(x["end"],3), x["text"]) for x in farfield_labels if x["speaker"] == speaker}
            matched = sum((round(x["start"],3),round(x["end"],3),x["text"]) in far for x in near_labels)
            checks.append({"channel": path.stem,"speaker":speaker,"nearfield_utterances":len(near_labels),"farfield_matches":matched})
            enrollment[(folder.name,speaker)] = make_enrollment(labels,speaker,folder/f"{path.stem}.wav",
                reserve,config["enrollment_seconds"],data/"enrollment"/f"{folder.name}_{speaker}.wav")
        if set(channels) != {x["speaker"] for x in labels}:
            raise ValueError(f"Incomplete nearfield mapping in {folder}")
        info = sf.info(folder/"DX01C01.wav")
        if info.samplerate != config["sample_rate"] or info.channels != 1:
            raise ValueError("Expected mono 16 kHz source")
        sessions.append({"session":folder.name,"speakers":sorted(channels),"nearfield_channels":channels,
                         "duration_seconds":info.duration,"label_crosscheck":checks})
    splits = assign_splits(sessions,config["development_speakers"])
    examples = []
    audio_dir = data/"audio"; audio_dir.mkdir(exist_ok=True)
    for session in sessions:
        sid = session["session"]; labels = labels_by_session[sid]
        folder = data/"raw"/sid
        wave, rate = sf.read(folder/"DX01C01.wav",dtype="float32")
        nearfields = {sp:sf.read(folder/f"{ch}.wav",dtype="float32")[0] for sp,ch in session["nearfield_channels"].items()}
        windows = evenly_select(conversation_windows(labels,len(wave)/rate,reserve_by_session[sid],config["conversation_seconds"]),config["windows_per_session"])
        for speaker,channel in sorted(session["nearfield_channels"].items()):
            same = enrollment[(sid,speaker)]
            cross_key = next(k for k in sorted(enrollment) if k[1] == speaker and k[0] != sid)
            wrong_key = next(k for k in sorted(enrollment) if k[0] == sid and k[1] != speaker)
            conditions = [("conversation",i,a,b) for i,(a,b) in enumerate(windows)]
            target_times = [(x["start"],x["end"]) for x in labels if x["speaker"] == speaker]
            absent = [x for x in labels if x["speaker"] != speaker and x["start"] >= reserve_by_session[sid]+.1
                      and .8 <= x["end"]-x["start"] <= 10
                      and intersection_seconds(target_times,x["start"]-.1,x["end"]+.1) == 0]
            conditions.extend(("target_absent",i,x["start"]-.05,x["end"]+.05) for i,x in enumerate(evenly_select(absent,config["absent_per_target"])))
            conditions.append(("synthetic_silence",0,0.,config["silence_seconds"]))
            for kind,index,start,end in conditions:
                start,end = round(start*rate)/rate,round(end*rate)/rate
                synthetic = kind == "synthetic_silence"
                selected = [] if synthetic else [dict(x,start=x["start"]-start,end=x["end"]-start) for x in labels if x["start"] >= start-1e-6 and x["end"] <= end+1e-6]
                # Reject accidental reference truncation.
                if not synthetic:
                    for x in labels:
                        if min(x["end"],end)-max(x["start"],start)>1e-5 and not (x["start"]>=start-1e-6 and x["end"]<=end+1e-6):
                            raise ValueError(f"Truncated annotation {sid} {start} {end}")
                identifier=f"s{sid}_{speaker}_{kind}_{index:02d}"
                audio=audio_dir/f"{identifier}.wav"
                near=audio_dir/f"{identifier}_near.wav"
                crop=np.zeros(round((end-start)*rate),np.float32) if synthetic else wave[round(start*rate):round(end*rate)]
                n=crop.copy() if synthetic else nearfields[speaker][round(start*rate):round(end*rate)]
                sf.write(audio,crop,rate,subtype="FLOAT");sf.write(near,n,rate,subtype="FLOAT")
                target=[x for x in selected if x["speaker"]==speaker]
                reference="".join(x["text"] for x in sorted(target,key=lambda x:x["start"]))
                if kind=="target_absent" and canonical(reference):
                    raise ValueError("Absent control includes target reference")
                examples.append({"id":identifier,"session":sid,"target_speaker":speaker,"target_channel":channel,
                    "split":splits[sid],"kind":kind,"index":index,"start":start,"end":end,"duration":len(crop)/rate,
                    "audio":relative(audio),"nearfield":relative(near),"audio_sha256":file_hash(audio),"reference":reference,
                    "competitor_reference":"".join(x["text"] for x in selected if x["speaker"]!=speaker),
                    "intervals":selected,"enrollment":same,"cross_session_enrollment":enrollment[cross_key],"wrong_enrollment":enrollment[wrong_key]})
        print("Prepared session",sid,"split",splits[sid],flush=True)
    inventory={"archive":archive.name,"archive_sha256":file_hash(archive),"archive_bytes":archive.stat().st_size,
               "members":members,"sessions":sessions,"session_count":len(sessions),
               "unique_speakers":sorted({s for x in sessions for s in x["speakers"]}),
               "unique_farfield_seconds":sum(x["duration_seconds"] for x in sessions)}
    protocol={"version":config["version"],"config_sha256":fingerprint(config),"source_archive_sha256":inventory["archive_sha256"],
              "splits":splits,"split_scope":"Internal speaker-disjoint development/evaluation subsets of official Dev",
              "threshold_policy":"Select simple cosine thresholds on development labels only, freeze before evaluation ASR",
              "registration_policy":"Reserve at least 90 seconds, extending to obtain 6 seconds of solo speech for every session speaker; assessment starts afterwards",
              "reserve_end_by_session":reserve_by_session,
              "sampling_policy":"Evenly spaced complete-annotation conversation windows, per-target absent controls, synthetic zero silence",
              "reference_source":"Combined original nearfield TextGrids, mapped by speaker ID. Farfield labels retained for crosschecks only.",
              "example_counts":dict(Counter(f"{x['split']}/{x['kind']}" for x in examples)),"manifest_sha256":fingerprint(examples)}
    dump_json(data/"inventory.json",inventory)
    dump_json(data/"examples.json",examples)
    dump_json(protocol_path,protocol)
    dump_json(public/"inventory.json",inventory)
    dump_json(public/"protocol.json",protocol)
    print(json.dumps(protocol,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
