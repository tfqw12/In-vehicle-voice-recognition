"""Corpus-micro CER/WER with an explicit, versioned normalization policy."""
import argparse
import json
from pathlib import Path
import unicodedata

POLICY = 'nfkc-casefold-remove-unicode-punctuation-v1'


def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(''.join(c for c in text if not unicodedata.category(c).startswith('P')).split())


def edit_counts(reference, hypothesis):
    # Cell stores (edit distance, substitutions, deletions, insertions).
    prev = [(i, 0, 0, i) for i in range(len(hypothesis) + 1)]
    for i, token in enumerate(reference, 1):
        curr = [(i, 0, i, 0)]
        for j, prediction in enumerate(hypothesis, 1):
            if token == prediction:
                curr.append(prev[j - 1])
            else:
                diag, delete, insert = prev[j - 1], prev[j], curr[j - 1]
                curr.append(min((
                    (diag[0] + 1, diag[1] + 1, diag[2], diag[3]),
                    (delete[0] + 1, delete[1], delete[2] + 1, delete[3]),
                    (insert[0] + 1, insert[1], insert[2], insert[3] + 1),
                ), key=lambda x: x[0]))
        prev = curr
    distance, substitutions, deletions, insertions = prev[-1]
    return dict(errors=distance, substitutions=substitutions,
                deletions=deletions, insertions=insertions, reference_units=len(reference))


def load_jsonl(path):
    result = {}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            row = json.loads(line)
            if row['id'] in result:
                raise ValueError(f"Duplicate id {row['id']}")
            result[row['id']] = row
    return result


def score(references, predictions):
    if set(references) != set(predictions):
        raise ValueError('Reference and prediction IDs must match exactly.')
    totals = {}
    items = []
    for key, ref in references.items():
        prediction = predictions[key]['text']
        language = ref.get('language', 'zh')
        metric = 'wer' if language.lower() in ('en', 'english') else 'cer'
        target, hyp = normalize(ref['text']), normalize(prediction)
        target, hyp = (target.split(), hyp.split()) if metric == 'wer' else (list(target.replace(' ', '')), list(hyp.replace(' ', '')))
        counts = edit_counts(target, hyp)
        total = totals.setdefault(metric, dict(errors=0, substitutions=0, deletions=0,
                                               insertions=0, reference_units=0))
        for name, value in counts.items():
            total[name] += value
        items.append(dict(id=key, metric=metric, **counts, reference=ref['text'], prediction=prediction))
    for total in totals.values():
        total['rate'] = total['errors'] / total['reference_units'] if total['reference_units'] else None
    return dict(normalization=POLICY, summary=totals, items=items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--references', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = score(load_jsonl(args.references), load_jsonl(args.predictions))
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
