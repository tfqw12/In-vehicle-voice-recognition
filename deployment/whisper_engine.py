"""Evaluation-only multilingual Whisper backend for the Stage 7 robustness check."""
from __future__ import annotations
import os
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL_ID = "openai/whisper-large-v3-turbo"
MODEL_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"


class WhisperEngine:
    def __init__(self, root=None, max_new_tokens=256, num_beams=1,
                 chunk_seconds=19, overlap_seconds=1):
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("The Whisper robustness check requires CUDA")
        torch.set_num_threads(4)
        self.torch = torch
        self.max_new_tokens = int(max_new_tokens)
        self.num_beams = int(num_beams)
        self.chunk_seconds = float(chunk_seconds)
        self.overlap_seconds = float(overlap_seconds)
        if self.num_beams < 1:
            raise ValueError("num_beams must be at least one")
        if not 2 <= self.chunk_seconds <= 20:
            raise ValueError("chunk_seconds must be between 2 and 20")
        if not 0 <= self.overlap_seconds < self.chunk_seconds:
            raise ValueError("overlap_seconds must be nonnegative and shorter than each chunk")
        self.root = Path(root) if root else Path(__file__).resolve().parents[1]
        location = self.root / "models/whisper-large-v3-turbo"
        self.processor = AutoProcessor.from_pretrained(str(location), local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            str(location), dtype=torch.float16, low_cpu_mem_usage=True,
            attn_implementation="sdpa", local_files_only=True,
        ).cuda().eval()
        self.model.generation_config.forced_decoder_ids = None
        self.prompt_token_count = 4
        self.model.generation_config.max_length = self.max_new_tokens + self.prompt_token_count
        self.model.generation_config.max_new_tokens = None

    def transcribe_batch(self, waves, languages, contexts):
        if not (len(waves) == len(languages) == len(contexts)) or not waves:
            raise ValueError("Provide matching nonempty waveform, language, and context lists")
        if any(language.lower() not in {"chinese", "zh", "zh-cn"} for language in languages):
            raise ValueError("This robustness run is configured for Mandarin Chinese")
        if any(context for context in contexts):
            raise ValueError("The robustness run uses empty ASR context")
        arrays = [np.asarray(wave, dtype=np.float32) for wave in waves]
        if any(wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all() for wave in arrays):
            raise ValueError("Each waveform requires finite nonempty mono audio")
        from deployment.chunking import merge_overlapping_texts, plan_chunks

        spans = [plan_chunks(
            wave, seconds=self.chunk_seconds, mode="overlap",
            overlap_seconds=self.overlap_seconds,
        ) for wave in arrays]
        chunk_texts = [[] for _ in arrays]
        token_cap_hits = [False for _ in arrays]
        allocated_seconds = [0.0 for _ in arrays]
        max_positions = max(len(row) for row in spans)
        for position in range(max_positions):
            indices = [i for i, row in enumerate(spans) if position < len(row)]
            chunks = [arrays[i][spans[i][position][0]:spans[i][position][1]] for i in indices]
            if any(len(chunk) > 30 * 16000 for chunk in chunks):
                raise RuntimeError("Whisper chunk exceeded the 30-second input limit")
            inputs = self.processor(
                chunks, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
            )
            features = inputs.input_features.to(device="cuda", dtype=self.torch.float16)
            attention_mask = inputs.attention_mask.to(device="cuda")
            self.torch.cuda.synchronize()
            started = time.perf_counter()
            with self.torch.inference_mode():
                generated = self.model.generate(
                    input_features=features,
                    attention_mask=attention_mask,
                    language="chinese",
                    task="transcribe",
                    max_length=self.max_new_tokens + self.prompt_token_count,
                    num_beams=self.num_beams,
                    do_sample=False,
                )
            self.torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            texts = self.processor.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            share = elapsed / len(indices)
            for i, text, sequence in zip(indices, texts, generated):
                chunk_texts[i].append(text.strip())
                token_cap_hits[i] |= int(sequence.shape[-1]) >= self.max_new_tokens + self.prompt_token_count
                allocated_seconds[i] += share

        results = []
        for texts, capped, seconds in zip(chunk_texts, token_cap_hits, allocated_seconds):
            merged, _ = merge_overlapping_texts(texts, "chinese")
            results.append({
                "text": merged,
                "token_cap_hit": bool(capped),
                "batch_inference_seconds": seconds,
            })
        return results
