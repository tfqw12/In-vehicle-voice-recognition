"""Shared eager-FP16 inference for direct and Triton Python-backend comparisons."""
import os
from pathlib import Path
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np


def split_wave(wave, seconds=15):
    from scripts.compare_audio import split_audio
    return split_audio(wave, seconds)


class ASREngine:
    def __init__(self, root=None, attention="eager", max_new_tokens=256, chunk_seconds=None, chunk_mode=None, chunk_overlap_seconds=None):
        self.chunk_seconds = float(chunk_seconds if chunk_seconds is not None else os.environ.get("ASR_CHUNK_SECONDS", "15"))
        self.chunk_mode = chunk_mode or os.environ.get("ASR_CHUNK_MODE", "fixed")
        self.chunk_overlap_seconds = float(chunk_overlap_seconds if chunk_overlap_seconds is not None else os.environ.get('ASR_CHUNK_OVERLAP_SECONDS', '1'))
        from deployment.chunking import plan_chunks
        plan_chunks(np.zeros(1, dtype=np.float32), self.chunk_seconds, self.chunk_mode, overlap_seconds=self.chunk_overlap_seconds)
        print("ASR_ENGINE_IMPORT_TORCH", flush=True)
        import torch
        print("ASR_ENGINE_IMPORT_TRANSFORMERS", flush=True)
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        self.torch = torch
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.root = Path(root) if root else Path(__file__).resolve().parents[1]
        location = str(self.root / "models/qwen3-asr-0.6b-hf")
        print("ASR_ENGINE_LOAD_PROCESSOR", flush=True)
        self.processor = AutoProcessor.from_pretrained(location, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        print("ASR_ENGINE_LOAD_MODEL", flush=True)
        self.model = AutoModelForMultimodalLM.from_pretrained(location, dtype=torch.float16,
                     attn_implementation=attention, local_files_only=True).cuda().eval()
        self.max_new_tokens = max_new_tokens
        eos = self.model.generation_config.eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos or [])

    def transcribe_batch(self, waves, languages, contexts):
        from scripts.compare_audio import build_qwen_prompt, merge_text
        if not (len(waves) == len(languages) == len(contexts)) or not waves:
            raise ValueError("Provide matching nonempty waveform, language, and context lists")
        waves = [np.asarray(w, dtype=np.float32) for w in waves]
        if any(w.ndim != 1 or not len(w) or not np.isfinite(w).all() for w in waves):
            raise ValueError("Each waveform requires finite nonempty mono audio")
        torch = self.torch
        from deployment.chunking import plan_chunks
        spans = [plan_chunks(w, self.chunk_seconds, self.chunk_mode, overlap_seconds=self.chunk_overlap_seconds) for w in waves]
        chunks = [[w[a:b] for a, b in positions] for w, positions in zip(waves, spans)]
        results = [[] for _ in waves]
        prompts = [build_qwen_prompt(self.processor, c, lang) for c, lang in zip(contexts, languages)]
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            for position in range(max(map(len, chunks))):
                chunk_started = time.perf_counter()
                indices = [i for i in range(len(waves)) if position < len(chunks[i])]
                inputs = self.processor(text=[prompts[i] for i in indices],
                                        audio=[chunks[i][position] for i in indices],
                                        sampling_rate=16000, return_tensors="pt", padding=True)
                inputs = inputs.to("cuda", torch.float16)
                ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
                generated = ids[:, inputs["input_ids"].shape[1]:]
                parsed = self.processor.decode(generated, return_format="parsed", skip_special_tokens=True)
                torch.cuda.synchronize()
                chunk_elapsed = time.perf_counter()-chunk_started
                for row, index in enumerate(indices):
                    tokens = generated[row].tolist()
                    results[index].append(dict(text=parsed[row]["transcription"],
                                               token_cap_hit=not any(t in self.eos for t in tokens),
                                               generated_tokens=len(tokens),
                                               start_seconds=spans[index][position][0]/16000,
                                               end_seconds=spans[index][position][1]/16000,
                                               active_batch_size=len(indices),
                                               batch_chunk_seconds=chunk_elapsed))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        output = []
        from deployment.chunking import merge_overlapping_texts
        for rows, lang in zip(results, languages):
            texts = [c['text'] for c in rows]
            if self.chunk_mode == 'overlap':
                text, edits = merge_overlapping_texts(texts, lang)
            else:
                text, edits = merge_text(texts, lang), []
            output.append(dict(text=text, chunks=rows,
                               token_cap_hit=any(c['token_cap_hit'] for c in rows),
                               batch_inference_seconds=elapsed, batch_size=len(waves),
                               chunk_seconds=self.chunk_seconds, chunk_mode=self.chunk_mode,
                               chunk_overlap_seconds=self.chunk_overlap_seconds if self.chunk_mode == 'overlap' else 0,
                               merge_edits=edits))
        return output
