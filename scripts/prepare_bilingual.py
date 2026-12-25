"""Prepare a pinned 100-Chinese/100-English FLEURS interference evaluation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import tarfile
import time

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import normalize

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
ASSETS = {
    "cmn_hans_cn": ("cmn", "Chinese", "09d19ad18f5d7e91076880807e866cd16abd924c7052b55f71cdae91714fc166"),
    "en_us": ("en", "English", "d9c2e37b41aacd41bc283554a0a82b5476b36887049774ecb2819dcaaa55a356"),
}


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(url, destination, expected_hash, workers=4):
    destination = Path(destination)
    if destination.exists() and sha256(destination) == expected_hash:
        print("CACHE_VERIFIED", destination, flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, params={"download": "true", "range_start": 0},
                            headers={"Range": "bytes=0-0"}, stream=True, timeout=(20, 45))
    with response:
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError("Expected a resumable HTTP Range response")
        size = int(response.headers["Content-Range"].split("/")[-1])
    chunk = 8 * 1024 * 1024
    count = (size + chunk - 1) // chunk
    parts = destination.with_suffix(destination.suffix + ".parts")
    parts.mkdir(exist_ok=True)

    def fetch(index):
        low, high = index * chunk, min((index + 1) * chunk, size) - 1
        path = parts / f"{index:04d}"
        if path.exists() and path.stat().st_size == high - low + 1:
            return
        for attempt in range(5):
            try:
                with requests.get(url, params={"download": "true", "range_start": low},
                                  headers={"Range": f"bytes={low}-{high}"},
                                  stream=True, timeout=(20, 60)) as r:
                    r.raise_for_status()
                    if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {low}-{high}/{size}":
                        raise RuntimeError("Unexpected Content-Range")
                    with path.open("wb") as out:
                        for block in r.iter_content(1024 * 1024):
                            out.write(block)
                if path.stat().st_size != high - low + 1:
                    raise RuntimeError("Incomplete HTTP range")
                return
            except Exception as exc:
                print("DOWNLOAD_RETRY", index, attempt + 1, str(exc), flush=True)
                if attempt == 4:
                    raise
                time.sleep(attempt + 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, future in enumerate(as_completed([pool.submit(fetch, i) for i in range(count)]), 1):
            future.result()
            if n % 5 == 0 or n == count:
                print("DOWNLOAD", destination.name, n, count, flush=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    with partial.open("wb") as out:
        for index in range(count):
            with (parts / f"{index:04d}").open("rb") as source:
                while block := source.read(8 * 1024 * 1024):
                    out.write(block)
    if sha256(partial) != expected_hash:
        raise RuntimeError("Downloaded archive SHA256 mismatch")
    partial.replace(destination)


def select_rows(text, count, seed, excluded=(), minimum=6, maximum=16):
    candidates = []
    seen = set(str(x) for x in excluded)
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 7:
            raise ValueError("FLEURS TSV requires seven columns")
        source_id, filename, raw, official, _, samples, gender = fields
        seconds = int(samples) / 16000
        # Avoid parenthetical orthography requiring an audio/reference audit.
        if source_id in seen or any(c in raw for c in "()（）") or not minimum <= seconds <= maximum:
            continue
        seen.add(source_id)
        candidates.append(dict(source_id=source_id, source_filename=filename,
                               text=raw, official_transcription=official,
                               samples=int(samples), gender=gender))
    random.Random(seed).shuffle(candidates)
    if len(candidates) < count:
        raise ValueError(f"Only {len(candidates)} eligible unique texts for {count} requested")
    return candidates[:count]


def power(wave):
    return float(np.mean(np.square(wave, dtype=np.float64)))


def mix_conditions(target, interferences, sir_db, peak=0.95):
    if not np.isfinite(target).all() or power(target) <= 0:
        raise ValueError("Target audio must have finite nonzero power")
    scaled = {}
    for name, noise in interferences.items():
        if len(noise) != len(target) or not np.isfinite(noise).all() or power(noise) <= 0:
            raise ValueError("Interference requires matching length and finite nonzero power")
        scale = np.sqrt(power(target) / power(noise)) * 10 ** (-sir_db / 20)
        scaled[name] = noise * scale
    max_peak = max([float(np.max(np.abs(target)))] +
                   [float(np.max(np.abs(target + noise))) for noise in scaled.values()])
    gain = min(1.0, peak / max_peak)
    variants = {"clean": np.asarray(target * gain, dtype=np.float32)}
    details = {"common_gain": gain, "sir_definition": "whole-waveform mean-square including silence", "interferences": {}}
    for name, noise in scaled.items():
        variants[name] = np.asarray((target + noise) * gain, dtype=np.float32)
        actual_sir = 10 * np.log10(power(target * gain) / power(noise * gain))
        if abs(actual_sir - sir_db) > 1e-6:
            raise RuntimeError("SIR validation failed")
        details["interferences"][name] = dict(measured_component_sir_db=float(actual_sir))
    return variants, details


def read_audio(path):
    import soundfile as sf
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if rate != 16000:
        import librosa
        wave = librosa.resample(wave, orig_sr=rate, target_sr=16000)
    return np.asarray(wave, dtype=np.float64)


def prepare(args):
    import soundfile as sf
    cache = ROOT / "data"
    output = args.output.resolve()
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    english, chinese = read_audio(args.english), read_audio(args.chinese)
    rng = random.Random(args.seed)
    metadata, manifest = [], []
    old = json.loads((cache / "fleurs_cmn_subset_metadata.json").read_text(encoding="utf8"))
    excluded = [x["source_id"] for x in old["items"]]
    for config, (short, language, digest) in ASSETS.items():
        base = f"{args.endpoint.rstrip('/')}/datasets/google/fleurs/resolve/{REVISION}/data/{config}"
        tsv = cache / f"fleurs_{short}_test.tsv"
        if not tsv.exists():
            response = requests.get(base + "/test.tsv", timeout=60)
            response.raise_for_status()
            tsv.write_bytes(response.content)
        archive = cache / f"fleurs_{short}_test.tar.gz"
        download(base + "/audio/test.tar.gz", archive, digest, args.workers)
        selected = select_rows(tsv.read_text(encoding="utf8"), args.per_language,
                               args.seed, excluded if short == "cmn" else ())
        wanted = {x["source_filename"]: x for x in selected}
        extracted = {}
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                filename = Path(member.name).name
                if filename in wanted:
                    if not member.isfile():
                        raise ValueError("Selected archive entry must be a regular file")
                    extracted[filename] = tar.extractfile(member).read()
        for index, row in enumerate(selected, 1):
            raw, rate = sf.read(io.BytesIO(extracted[row["source_filename"]]), dtype="float32", always_2d=True)
            target = raw.mean(axis=1).astype(np.float64)
            if rate != 16000 or len(target) != row["samples"]:
                raise ValueError("Archive audio and TSV duration differ")
            sid = f"fleurs_{short}_{index:03d}"
            interferences, offsets = {}, {}
            for name, wave in [("english_sir5", english), ("chinese_sir5", chinese)]:
                if len(wave) < len(target):
                    raise ValueError("Interference audio is shorter than target")
                offset = rng.randrange(len(wave) - len(target) + 1)
                offsets[name] = offset / 16000
                interferences[name] = wave[offset:offset + len(target)]
            variants, details = mix_conditions(target, interferences, args.sir)
            for condition, wave in variants.items():
                path = audio_dir / f"{sid}_{condition}.wav"
                sf.write(path, wave, 16000, subtype="FLOAT")
                stored, sr = sf.read(path, dtype="float32")
                if sr != 16000 or not np.array_equal(stored, wave) or np.max(np.abs(stored)) > .95001:
                    raise RuntimeError("Saved waveform validation failed")
                manifest.append(dict(id=f"{sid}_{condition}", source_id=sid,
                                     source_text_id=row["source_id"], audio=f"audio/{path.name}",
                                     language=language, text=row["text"], context="",
                                     condition=condition, audio_sha256=sha256(path),
                                     reference_policy="original-raw-without-parenthetical-records-v1"))
            metadata.append(dict(id=sid, language=language, **row, seconds=len(target)/16000,
                                 offsets_seconds=offsets, **details))
        print("PREPARED_LANGUAGE", language, len(selected), flush=True)
    (output / "manifest.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in manifest) + "\n", encoding="utf8")
    meta = dict(dataset="google/fleurs", revision=REVISION, split="test", license="CC BY 4.0",
                per_language=args.per_language, seed=args.seed, sir_db=args.sir,
                selection="unique text IDs; 6-16 seconds; exclude parenthetical raw transcripts; prior 15 Chinese text IDs excluded",
                reference_policy="Keep original raw reference and existing NFKC/casefold/punctuation scoring; no semantic number normalization",
                context_policy="empty context in all 600 requests; domain-term annotations not supplied",
                interference_sources={"English": dict(path=str(args.english.resolve()), sha256=sha256(args.english)),
                                      "Chinese": dict(path=str(args.chinese.resolve()), sha256=sha256(args.chinese))},
                interference_note="One source recording per language with randomized fixed offsets; speaker and recording effects remain coupled to language",
                tsv_sha256={x: sha256(cache / f"fleurs_{v[0]}_test.tsv") for x, v in ASSETS.items()},
                archive_sha256={x: v[2] for x, v in ASSETS.items()},
                gender_counts=dict(Counter(x["language"] + "/" + x["gender"] for x in metadata)),
                items=metadata)
    (output / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    print("MANIFEST", output / "manifest.jsonl", "REQUESTS", len(manifest), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "data/fleurs_bilingual_200")
    p.add_argument("--per-language", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sir", type=float, default=5)
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--english", type=Path, default=ROOT / "英文干扰.mp3")
    p.add_argument("--chinese", type=Path, default=ROOT / "天气预报原声干扰.mp3")
    args = p.parse_args()
    if args.sir != 5 or args.per_language < 1:
        p.error("This version implements SIR 5 dB with a positive sample count")
    prepare(args)


if __name__ == "__main__":
    main()
