"""Compare custom audio across PyTorch, ORT CUDA, and TensorRT ASR pipelines."""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
import time
from types import MethodType

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.evaluate import score
from deployment.validation import configure_utf8_output


def load_items(audio=None, manifest=None, reference=None, language=None):
    if manifest:
        source = Path(manifest).resolve()
        items = [json.loads(line) for line in source.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        base = source.parent
    else:
        base = Path.cwd()
        items = [dict(id=f'audio_{i + 1:03}', audio=str(p)) for i, p in enumerate(audio or [])]
        if reference is not None:
            if len(items) != 1:
                raise ValueError('--reference requires exactly one audio file.')
            items[0]['text'] = reference
    if not items:
        raise ValueError('At least one audio item is required.')
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Every manifest row must be a JSON object.')
        if not isinstance(item.get('id'), str) or not item['id'] or item['id'] in seen:
            raise ValueError('Every manifest item requires a unique nonempty string id.')
        seen.add(item['id'])
        if not isinstance(item.get('audio'), str) or not item['audio'].strip():
            raise ValueError('Every item requires a nonempty audio path.')
        path = (base / item['audio']).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        item['audio'] = str(path)
        item['language'] = language or item.get('language')
        if item['language'] is not None:
            if not isinstance(item['language'], str) or not item['language'].strip():
                raise ValueError('Language must be a nonempty string or null for automatic detection.')
            value = item['language'].strip()
            item['language'] = {'zh': 'Chinese', 'zh-cn': 'Chinese', 'chinese': 'Chinese',
                                'en': 'English', 'english': 'English'}.get(value.lower(), value)
        if 'text' in item and not isinstance(item['text'], str):
            raise ValueError('Reference text must be a string, including an empty string for silence.')
        if 'text' in item and not item['language']:
            raise ValueError('Provide language with reference text, for example Chinese or English.')
        if not isinstance(item.get('context', ''), str):
            raise ValueError('Manifest context must be a string.')
    return items


def build_qwen_prompt(processor, context, language):
    # Match Qwen3-ASR's _build_text_prompt, including for the empty control.
    messages = [dict(role='system', content=context),
                dict(role='user', content=[dict(type='audio', audio='')])]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return prompt + (f'language {language}<asr_text>' if language else '')


def split_audio(waveform, chunk_seconds, sample_rate=16000):
    size = int(chunk_seconds * sample_rate)
    if sample_rate <= 0 or size < 1 or len(waveform) < 1:
        raise ValueError('Audio and chunk size must be nonempty.')
    chunks = [waveform[i:i + size] for i in range(0, len(waveform), size)]
    # Merge a sub-second tail backward when the combined request remains within
    # the TensorRT profile's 16-second maximum feature window.
    if len(chunks) > 1 and len(chunks[-1]) < sample_rate:
        chunks[-2] = np.concatenate((chunks[-2], chunks[-1]))
        chunks.pop()
    return chunks


def merge_text(texts, language):
    separator = '' if str(language).lower() in ('zh', 'chinese') else ' '
    return separator.join(t.strip() for t in texts if t.strip())


def summarize(runs, items, repeats):
    if repeats < 1 or not items or not runs:
        raise ValueError('A nonempty paired comparison and positive repeat count are required.')
    backends = list(dict.fromkeys(r['backend'] for r in runs))
    if 'pytorch' not in backends:
        raise ValueError('The PyTorch baseline is required.')
    expected = {(item['id'], repeat) for item in items for repeat in range(repeats)}
    for backend in backends:
        keys = [(r['id'], r['repeat']) for r in runs if r['backend'] == backend]
        if set(keys) != expected or len(keys) != len(expected):
            raise ValueError('Every backend must cover every audio ID and repeat exactly once.')
    references = {x['id']: dict(text=x['text'], language=x['language']) for x in items if 'text' in x}
    result = {}
    for backend in backends:
        rows = [r for r in runs if r['backend'] == backend]
        latencies = [r['e2e_seconds'] for r in rows]
        elapsed = sum(latencies)
        seconds = sum(r['audio_seconds'] for r in rows)
        quality = []
        for repeat in range(repeats):
            predictions = {r['id']: dict(text=r['text']) for r in rows
                           if r['repeat'] == repeat and r['id'] in references}
            if references:
                quality.append(score(references, predictions))
        result[backend] = dict(requests=len(rows), median_ms=float(np.median(latencies)) * 1000,
                               p95_ms=float(np.percentile(latencies, 95)) * 1000,
                               corpus_rtf=elapsed / seconds, audio_seconds_per_second=seconds / elapsed,
                               total_seconds=elapsed, quality_by_repeat=quality,
                               any_token_cap_hit=any(r['token_cap_hit'] for r in rows),
                               stable_across_repeats=all(len({r['text'] for r in rows if r['id'] == x['id']}) == 1 for x in items))
    baseline = result['pytorch']['total_seconds']
    for backend, value in result.items():
        value['speedup_vs_pytorch'] = baseline / value['total_seconds']
        value['error_rate_delta_pp_by_repeat'] = []
        for index, quality in enumerate(value['quality_by_repeat']):
            base = result['pytorch']['quality_by_repeat'][index]['summary']
            value['error_rate_delta_pp_by_repeat'].append({
                metric: (counts['rate'] - base[metric]['rate']) * 100
                if counts['rate'] is not None and base[metric]['rate'] is not None else None
                for metric, counts in quality['summary'].items()})
    return result


def write_report(report, output):
    dest = Path(output).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# 自定义音频 ASR 对比', '',
             '端到端从预加载的 16 kHz 单声道音频开始，涵盖分段、特征提取、布局构造、H2D、生成、文本解码与合并。模型加载、音频读取与重采样单独排除。', '',
             f"每条音频预热 {report['config']['warmup']} 次，正式测量 {report['config']['repeats']} 次，后端顺序交替。", '',
             '| 后端 | 请求中位 ms | P95 ms | 语料 RTF | 音频秒/秒 | 总耗时加速比 | 重复文本稳定 | 触及 token 上限 |',
             '|---|---:|---:|---:|---:|---:|---|---|']
    for backend, s in report['summary'].items():
        lines.append(f"| {backend} | {s['median_ms']:.2f} | {s['p95_ms']:.2f} | {s['corpus_rtf']:.4f} | {s['audio_seconds_per_second']:.2f} | {s['speedup_vs_pytorch']:.3f}× | {s['stable_across_repeats']} | {s['any_token_cap_hit']} |")
    lines += ['', '## 参考文本质量评测', '',
              f"共 {len(report['items'])} 条音频，其中 {sum('text' in x for x in report['items'])} 条具有参考文本。中文采用 CER，英文采用 WER。按参考字符或单词数量进行语料级加权。", '',
              '| 后端 | 轮次 | 指标 | 错误数/参考单位数 | 错误率 | 相对 PyTorch 变化百分点 |',
              '|---|---:|---|---|---:|---:|']
    has_quality = False
    for backend, s in report['summary'].items():
        for repeat, quality in enumerate(s['quality_by_repeat']):
            for metric, counts in quality['summary'].items():
                has_quality = True
                rate = f"{counts['rate'] * 100:.2f}%" if counts['rate'] is not None else '参考为空，查看插入数'
                delta = s['error_rate_delta_pp_by_repeat'][repeat][metric]
                delta_text = f'{delta:+.2f}' if delta is not None else '—'
                lines.append(f"| {backend} | {repeat + 1} | {metric.upper()} | {counts['errors']}/{counts['reference_units']} | {rate} | {delta_text} |")
    if not has_quality:
        lines += ['', '本轮记录转写及后端一致性。添加人工参考文本后，将自动计算 CER/WER。']
    lines += ['', '## 逐条转写', '']
    for item in report['items']:
        lines += [f"### {item['id']}", '', f"音频文件 `{item['audio']}`，时长 {item['audio_seconds']:.3f} 秒，共 {item['chunks']} 段。", '']
        if 'qwen_prompt' in item:
            lines += [f"Qwen 上下文 `{item.get('context') or '（空）'}`，指定语言 `{item['language'] or '自动'}`。", '']
        if 'text' in item:
            lines += ['人工参考文本', '', item['text'] or '（静音）', '']
        lines += ['| 后端 | 该音频中位 ms | RTF 中位数 |', '|---|---:|---:|']
        for backend in report['summary']:
            measured = [r for r in report['runs'] if r['backend'] == backend and r['id'] == item['id']]
            lines.append(f"| {backend} | {np.median([r['e2e_seconds'] for r in measured]) * 1000:.2f} | {np.median([r['rtf'] for r in measured]):.4f} |")
        lines.append('')
        for backend in report['summary']:
            rows = [r for r in report['runs'] if r['backend'] == backend and r['id'] == item['id']]
            text = rows[0]['text']
            base = next(r['text'] for r in report['runs'] if r['backend'] == 'pytorch' and r['id'] == item['id'])
            lines += [f"**{backend}**，与首轮 PyTorch 文本一致 `{text == base}`", '', text or '（空文本）', '']
            for row in rows[1:]:
                if row['text'] != text:
                    lines += [f"第 {row['repeat'] + 1} 轮转写变化", '', row['text'], '']
    lines += ['## 实验说明', ''] + [f'- {note}' for note in report['notes']]
    (dest / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    for backend in report['summary']:
        predictions = [dict(id=r['id'], text=r['text']) for r in report['runs'] if r['backend'] == backend and r['repeat'] == 0]
        (dest / f'predictions_{backend}.jsonl').write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in predictions) + '\n', encoding='utf-8')
    print('REPORT', str(dest / 'report.md'), flush=True)


def main():
    configure_utf8_output()
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--audio', nargs='+')
    source.add_argument('--manifest', help='UTF-8 JSONL with id, audio, optional text and language. Paths are relative to the manifest.')
    p.add_argument('--reference', help='Manually verified transcript for exactly one --audio file.')
    p.add_argument('--language', help='Chinese or English. Default is automatic detection, or manifest language.')
    p.add_argument('--prompt-mode', choices=['native', 'qwen'], default='native',
                   help='qwen uses manifest context as system text and language as a generation prefix.')
    p.add_argument('--backends', nargs='+', choices=['pytorch', 'ort', 'trt'], default=['pytorch', 'ort', 'trt'])
    p.add_argument('--chunk-seconds', type=float, default=15)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--output', default='results/custom_audio')
    args = p.parse_args()
    if args.repeats < 1 or args.warmup < 0 or args.max_new_tokens < 1 or not np.isfinite(args.chunk_seconds) or args.chunk_seconds <= 0:
        p.error('Use positive repeats, token limit and chunk duration, with nonnegative warmup.')
    if args.manifest and args.reference is not None:
        p.error('Provide reference text in manifest text fields.')
    backends = list(dict.fromkeys(['pytorch'] + args.backends))
    if 'trt' in backends and args.chunk_seconds > 15:
        p.error('Use --chunk-seconds up to 15 with the current TensorRT profile.')
    items = load_items(args.audio, args.manifest, args.reference, args.language)
    if args.prompt_mode == 'native' and any('context' in item for item in items):
        p.error('Use --prompt-mode qwen for manifests with context.')
    import soundfile as sf
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from deployment.encoder import prepare_layout
    from deployment.runtime import ORTAudioRunner, TRTAudioRunner
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required.')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    waves = {}
    for item in items:
        wave, rate = sf.read(item['audio'], dtype='float32', always_2d=True)
        wave = wave.mean(axis=1)
        if rate != 16000:
            import librosa
            wave = librosa.resample(wave, orig_sr=rate, target_sr=16000)
        if not np.isfinite(wave).all():
            raise ValueError(f"Audio contains nonfinite values {item['audio']}")
        chunks = split_audio(wave, args.chunk_seconds)
        item.update(audio_seconds=len(wave) / 16000, chunks=len(chunks), input_sample_rate=rate)
        waves[item['id']] = wave
    location = str(ROOT / 'models/qwen3-asr-0.6b-hf')
    processor = AutoProcessor.from_pretrained(location, local_files_only=True)
    if args.prompt_mode == 'qwen':
        for item in items:
            item['qwen_prompt'] = build_qwen_prompt(processor, item.get('context', ''), item['language'])
    model = AutoModelForMultimodalLM.from_pretrained(location, dtype=torch.float16,
                attn_implementation='eager', local_files_only=True).cuda().eval()
    original_method = model.model.get_audio_features
    runners = {}
    if 'ort' in backends:
        runners['ort'] = ORTAudioRunner()
    if 'trt' in backends:
        runners['trt'] = TRTAudioRunner()
    active = None

    def hybrid_audio_features(self, input_features, input_features_mask, **kwargs):
        layout = prepare_layout(input_features_mask.detach().cpu().numpy())
        result = runners[active](input_features.float(), torch.from_numpy(layout.valid_indices).cuda(),
                                 torch.from_numpy(layout.attention_bias).cuda())
        return BaseModelOutputWithPooling(pooler_output=result.to(input_features.dtype))

    hybrid_method = MethodType(hybrid_audio_features, model.model)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])

    @torch.inference_mode()
    def transcribe(backend, item):
        nonlocal active
        active = backend
        model.model.get_audio_features = original_method if backend == 'pytorch' else hybrid_method
        torch.cuda.synchronize()
        started = time.perf_counter()
        texts, chunk_rows = [], []
        for wave in split_audio(waves[item['id']], args.chunk_seconds):
            if args.prompt_mode == 'qwen':
                inputs = processor(text=[item['qwen_prompt']], audio=[wave], sampling_rate=16000,
                                   return_tensors='pt', padding=True)
            else:
                inputs = processor.apply_transcription_request(audio=[wave], language=item['language'],
                             return_tensors='pt', processor_kwargs={'padding': True})
            inputs = inputs.to('cuda', torch.float16)
            ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            generated = ids[:, inputs['input_ids'].shape[1]:]
            parsed = processor.decode(generated, return_format='parsed', skip_special_tokens=True)[0]
            token_ids = generated[0].tolist()
            texts.append(parsed['transcription'])
            forced_language = item['language'] if args.prompt_mode == 'qwen' else None
            chunk_rows.append(dict(language=forced_language or parsed.get('language'),
                                   text=parsed['transcription'], input_tokens=inputs['input_ids'].shape[1],
                                   feature_shape=list(inputs['input_features'].shape),
                                   generated_tokens=len(token_ids), token_cap_hit=not any(t in eos for t in token_ids)))
        language = item['language'] or chunk_rows[0]['language']
        text = merge_text(texts, language)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        return dict(id=item['id'], backend=backend, text=text, audio_seconds=item['audio_seconds'],
                    e2e_seconds=elapsed, rtf=elapsed / item['audio_seconds'], chunks=chunk_rows,
                    token_cap_hit=any(r['token_cap_hit'] for r in chunk_rows))

    runs, cold = [], []
    try:
        for backend in backends:
            row = transcribe(backend, items[0])
            cold.append(row)
            print('FIRST_CALL', backend, json.dumps(row, ensure_ascii=False), flush=True)
        for item in items:
            for _ in range(args.warmup):
                for backend in backends:
                    transcribe(backend, item)
            for repeat in range(args.repeats):
                order = backends[repeat % len(backends):] + backends[:repeat % len(backends)]
                for backend in order:
                    row = transcribe(backend, item)
                    row['repeat'] = repeat
                    runs.append(row)
                    print('RUN', json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        model.model.get_audio_features = original_method
    report = dict(created_at=datetime.datetime.now().astimezone().isoformat(), config=vars(args),
                  environment=dict(torch=torch.__version__, gpu=torch.cuda.get_device_name()),
                  items=items, first_calls=cold, runs=runs, summary=summarize(runs, items, args.repeats),
                  notes=[
                      'PyTorch 基线采用 eager FP16。ORT encoder 使用 FP32 ONNX。TensorRT encoder 使用混合 FP16，并将指定算子保留 FP32。三种方案的文本解码器都使用 PyTorch FP16。',
                      '仅替换 encoder 与 projector。本报告测量所列精度配置下的完整识别耗时。',
                      '音频预加载并完成重采样后再计时。计时涵盖 processor、host layout、数据传递、生成、解码、切片与文本合并。',
                      'RTF 为测量总耗时除以含重复轮次的音频总时长，越低表示越快。加速比以配对语料总耗时计算。',
                      'CER/WER 使用单独提供的参考文本，并按 NFKC、大小写折叠及 Unicode 标点清理进行规范化。每轮质量指标均保留。',
                      'Nonoverlapping chunks can split words or sentences. A final tail shorter than one second is merged with the preceding chunk when the total stays within the TensorRT 16-second feature profile. All backends share chunks. VAD and overlap merging are future experiments.',
                      '每次处理一条音频。长录音分片顺序识别。当前 TensorRT profile 每片最多支持 1600 个 padded mel 帧。',
                      '判断质量时请一并检查 token 上限提示和重复转写稳定性。空参考文本仍会统计插入数。',
                      '参与对比的 encoder runtime 常驻于显存。各后端依次执行并共享同一组 decoder 权重。',
                      '首次请求统计使用预加载音频，并排除模型与 runtime 初始化。样本量较小时，时延分位数仅作描述。',
                  ])
    write_report(report, args.output)
    for backend, summary in report['summary'].items():
        print('SUMMARY', backend, json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
