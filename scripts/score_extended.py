"""Rescore stored ASR predictions with CER/WER and explicit vocabulary metrics."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import POLICY, edit_counts, normalize


def english(language):
    return str(language).lower() in ("english", "en", "en-us", "en_us")


def canonical(term, language):
    text = normalize(term)
    return text if english(language) else text.replace(" ", "")


def term_count(text, term, language):
    text, term = canonical(text, language), canonical(term, language)
    if not term:
        return 0
    if english(language):
        return len(re.findall(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text))
    return text.count(term)


def unique_terms(terms, language):
    result, seen = [], set()
    for term in terms:
        key = canonical(term, language)
        if key and key not in seen:
            seen.add(key)
            result.append(term)
    return result


def vocabulary_metrics(reference, hypothesis, terms, candidates, language, baseline=None):
    terms = unique_terms(terms, language)
    candidates = unique_terms(candidates, language)
    reference_terms = [t for t in terms if term_count(reference, t, language)]
    recovered = [t for t in reference_terms if term_count(hypothesis, t, language)]
    absent = [t for t in candidates if not term_count(reference, t, language)]
    inserted = [t for t in absent if term_count(hypothesis, t, language)]
    new = None if baseline is None else [t for t in inserted if not term_count(baseline, t, language)]
    excess = {t: max(0, term_count(hypothesis, t, language) - term_count(reference, t, language)) for t in candidates}
    reference_occurrences = sum(term_count(reference, t, language) for t in reference_terms)
    recovered_occurrences = sum(min(term_count(reference, t, language), term_count(hypothesis, t, language)) for t in reference_terms)
    return dict(domain_terms=terms, reference_terms=reference_terms, recovered_terms=recovered,
                domain_recalled=len(recovered), domain_eligible=len(reference_terms),
                domain_term_recall=len(recovered)/len(reference_terms) if reference_terms else None,
                domain_recovered_occurrences=recovered_occurrences,
                domain_reference_occurrences=reference_occurrences,
                context_candidates=candidates, absent_candidates=absent, inserted_candidates=inserted,
                context_false_inserted=len(inserted), context_eligible=len(absent),
                context_false_insertion_rate=len(inserted)/len(absent) if absent else None,
                new_inserted_candidates=new,
                context_new_false_inserted=len(new) if new is not None else None,
                context_new_eligible=len(absent) if baseline is not None else 0,
                context_new_false_insertion_rate=len(new)/len(absent) if new is not None and absent else None,
                context_excess_occurrences=sum(excess.values()),
                excess_occurrences={k:v for k,v in excess.items() if v})


def quality(reference, hypothesis, language):
    ref, hyp = normalize(reference), normalize(hypothesis)
    cer = edit_counts(ref.replace(" ", ""), hyp.replace(" ", ""))
    cer["rate"] = cer["errors"] / cer["reference_units"] if cer["reference_units"] else None
    result = dict(cer=cer)
    if english(language):
        wer = edit_counts(ref.split(), hyp.split())
        wer["rate"] = wer["errors"] / wer["reference_units"] if wer["reference_units"] else None
        result["wer"] = wer
    return result


def load_reports(paths):
    loaded = []
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        items = {x["id"]: x for x in data["items"]}
        if len(items) != len(data["items"]):
            raise ValueError("Duplicate item IDs in report")
        seen = set()
        for run in data["runs"]:
            key = (run["id"], run["backend"], run["repeat"])
            if key in seen or run["id"] not in items:
                raise ValueError("Duplicate runs or unknown item ID")
            seen.add(key)
            loaded.append((str(path), items[run["id"]], run))
    return loaded


def audio_key(item):
    return str(item["audio"]).replace("\\", "/").casefold()


def analyze(paths, reference_override=None, terms_override=None):
    loaded = load_reports(paths)
    inventories = defaultdict(list)
    baselines = {}
    for _, item, run in loaded:
        inventories[item.get("source_id") or audio_key(item)].extend(item.get("context_terms", item.get("context", "").split()))
        if not item.get("context", "").strip():
            key = (audio_key(item), run["backend"], run["repeat"])
            if key in baselines and baselines[key] != run["text"]:
                raise ValueError("Conflicting empty-context baselines for identical audio/backend/repeat")
            baselines[key] = run["text"]
    rows = []
    for path, item, run in loaded:
        reference = item.get("text", reference_override)
        if reference is None:
            raise ValueError(f"Reference required for {path} / {item['id']}")
        language = item.get("language", "Chinese")
        terms = terms_override if terms_override is not None else item.get("domain_terms", inventories[item.get("source_id") or audio_key(item)])
        candidates = item.get("context_terms", item.get("context", "").split())
        baseline = baselines.get((audio_key(item), run["backend"], run["repeat"]))
        metrics = vocabulary_metrics(reference, run["text"], terms, candidates, language, baseline)
        rows.append(dict(report=path, id=item["id"], source_id=item.get("source_id", item["id"]),
                         condition=item.get("condition", item["id"]), backend=run["backend"],
                         language=language, repeat=run["repeat"], reference=reference,
                         prediction=run["text"], context=item.get("context", ""),
                         e2e_seconds=run["e2e_seconds"], audio_seconds=run["audio_seconds"],
                         token_cap_hit=run.get("token_cap_hit", False),
                         **quality(reference, run["text"], language), **metrics))
    groups = []
    keys = list(dict.fromkeys((x["report"], x["backend"], x["language"], x["condition"]) for x in rows))
    for report, backend, language, condition in keys:
        selected = [x for x in rows if (x["report"], x["backend"], x["language"], x["condition"]) == (report, backend, language, condition)]
        group = dict(report=report, backend=backend, language=language, condition=condition,
                     requests=len(selected), utterances=len({x['source_id'] for x in selected}))
        for metric in ("cer", "wer"):
            if metric not in selected[0]:
                continue
            counts = {k:sum(x[metric][k] for x in selected) for k in ("errors", "substitutions", "deletions", "insertions", "reference_units")}
            counts["rate"] = counts["errors"] / counts["reference_units"] if counts["reference_units"] else None
            group[metric] = counts
        for numerator, denominator, name in [
            ("domain_recalled", "domain_eligible", "domain_term_recall"),
            ("domain_recovered_occurrences", "domain_reference_occurrences", "domain_occurrence_recall"),
            ("context_false_inserted", "context_eligible", "context_false_insertion_rate"),
            ("context_new_false_inserted", "context_new_eligible", "context_new_false_insertion_rate"),
        ]:
            group[numerator] = sum(x[numerator] or 0 for x in selected)
            group[denominator] = sum(x[denominator] for x in selected)
            group[name] = group[numerator] / group[denominator] if group[denominator] else None
        group["context_excess_occurrences"] = sum(x["context_excess_occurrences"] for x in selected)
        group["total_seconds"] = sum(x["e2e_seconds"] for x in selected)
        group["audio_seconds"] = sum(x["audio_seconds"] for x in selected)
        group["rtf"] = group["total_seconds"]/group["audio_seconds"]
        group["token_cap_hits"] = sum(x["token_cap_hit"] for x in selected)
        groups.append(group)
    return dict(normalization=POLICY, policies={
        "domain_recall":"reference-present term types recovered / reference-present term types; micro over requests",
        "context_false_insertion":"candidate term types absent from reference but present in output / candidate term types absent from reference",
        "new_context_false_insertion":"same numerator with terms already in matched empty-context prediction excluded; matched by audio/backend/repeat",
        "zero_denominator":"null / NA",
        "matching":"NFKC/casefold/punctuation cleanup; English complete token/phrase boundaries; Chinese complete compact string; nonoverlapping occurrences",
        "term_inventory":"explicit fixed terms when supplied; otherwise union of existing contexts for each source; reference-informed inventories remain exploratory",
        "scope":"Exact phrase metrics require separate CER/error inspection for partial-word substitutions, including Python to 海思",
        "reference_audit":"Original stored references retained; parenthetical spellings and numbers may contribute formatting errors",
        "repetitions":"Deterministic repeated predictions contribute repeated counts; they do not add independent utterances",
    }, groups=groups, rows=rows)


def rate(value):
    return "NA" if value is None else f"{value:.2%}"


def write_report(data, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    lines = ["# ASR 扩展评分", "", "中文报告 CER，英文同时报告 CER 和 WER。按参考字符、单词及候选词分母分别汇总。NA 表示该指标缺少有效分母。", "",
             "领域词召回采用固定词表中实际出现在参考文本里的完整词。上下文误插入统计参考中缺失、转写中出现的提示词。新增误插入进一步与同音频、同后端、同轮次的空上下文结果配对。", "",
             "词串指标需结合 CER 和逐条错误分析使用，例如 Python→海思这类部分词替换。历史公开集保留原始参考文本，括号拼写与数字格式仍需核验。", "",
             "| 实验 | 后端 | 语言 | 条件 | 请求 | CER | WER | 领域词召回 | 上下文误插入 | 新增误插入 | 多余词出现次数 | RTF |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in data["groups"]:
        label = Path(g['report']).parent.name
        lines.append(f"| {label} | {g['backend']} | {g['language']} | {g['condition']} | {g['requests']} | {rate(g['cer']['rate'])} | {rate(g.get('wer', {}).get('rate'))} | {rate(g['domain_term_recall'])} ({g['domain_recalled']}/{g['domain_eligible']}) | {rate(g['context_false_insertion_rate'])} ({g['context_false_inserted']}/{g['context_eligible']}) | {rate(g['context_new_false_insertion_rate'])} ({g['context_new_false_inserted']}/{g['context_new_eligible']}) | {g['context_excess_occurrences']} | {g['rtf']:.4f} |")
    lines += ["", "## 计分策略", ""]
    lines += [f"- `{k}`　{v}" for k,v in data['policies'].items()]
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, nargs="+", required=True)
    p.add_argument("--reference-file", type=Path)
    p.add_argument("--terms-file", type=Path, help="JSON list of complete terms shared across conditions")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    reference = args.reference_file.read_text(encoding="utf-8-sig").strip() if args.reference_file else None
    terms = json.loads(args.terms_file.read_text(encoding="utf-8-sig")) if args.terms_file else None
    if terms is not None and (not isinstance(terms,list) or not all(isinstance(x,str) for x in terms)):
        p.error("terms-file requires a JSON list of strings")
    data = analyze(args.reports, reference, terms)
    write_report(data, args.output)
    print("EXTENDED_REPORT", args.output.with_suffix(".md").resolve())


if __name__ == "__main__":
    main()
