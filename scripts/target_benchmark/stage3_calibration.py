"""Post-hoc calibration audit on frozen development-only router probabilities.

Calibration maps are fitted on the Stage-3 calibration partition. Metrics are
computed on the previously inspected internal development evaluation partition.
This script does not score, edit, or select policies for locked Eval1 or Eval2.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from scripts.target_benchmark.protocol import load_json
from scripts.target_benchmark.stage2 import probability_metrics, write_csv
from scripts.target_benchmark.stage3 import inputs, row_mask

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/target_speaker_stage3.json'
METHODS = ('raw', 'platt', 'isotonic')
METRICS = ('brier', 'nll', 'ece_10_equal_width', 'auroc')


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibrate_and_score(c, local: Path, public: Path, dataset, labels):
    rows = dataset['rows']
    calibration_mask = row_mask(rows, len(labels), 'calibration')
    evaluation_mask = row_mask(rows, len(labels), 'evaluation')
    if not calibration_mask.any() or not evaluation_mask.any():
        raise ValueError('Missing calibration or internal evaluation frames')

    archive_path = local / 'probabilities.npz'
    records = []
    with np.load(archive_path) as archive:
        for seed in (42, 43, 44):
            probability = np.asarray(archive[f'frame_{seed}'], dtype=np.float64)
            clipped = np.clip(probability, 1e-6, 1 - 1e-6)
            logit = np.log(clipped / (1 - clipped))
            platt = LogisticRegression(C=100, max_iter=2000, random_state=seed)
            platt.fit(logit[calibration_mask, None], labels[calibration_mask])
            platt_probability = platt.predict_proba(logit[evaluation_mask, None])[:, 1]
            isotonic = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1)
            isotonic.fit(probability[calibration_mask], labels[calibration_mask])
            isotonic_probability = isotonic.predict(probability[evaluation_mask])
            for method, adjusted in (
                ('raw', probability[evaluation_mask]),
                ('platt', platt_probability),
                ('isotonic', isotonic_probability),
            ):
                scores = probability_metrics(labels[evaluation_mask], adjusted)
                records.append({'seed': seed, 'method': method,
                                'calibration_frames': int(calibration_mask.sum()),
                                'evaluation_frames': int(evaluation_mask.sum()),
                                **scores})

    summary = []
    for method in METHODS:
        selected = [r for r in records if r['method'] == method]
        row = {'method': method, 'seeds': len(selected)}
        for metric in METRICS:
            values = np.asarray([r[metric] for r in selected], dtype=np.float64)
            row[f'{metric}_mean'] = float(np.mean(values))
            row[f'{metric}_sample_sd'] = float(np.std(values, ddof=1))
        summary.append(row)

    report = {
        'analysis': 'post-hoc frame-level calibration of frozen Stage-3 probabilities',
        'scope': 'AISHELL-5 development calibration and previously inspected internal evaluation partitions only',
        'locked_eval1_eval2_read': False,
        'router_probabilities_modified': False,
        'policy_thresholds_modified': False,
        'calibration_partition_frames': int(calibration_mask.sum()),
        'internal_evaluation_frames': int(evaluation_mask.sum()),
        'training_seeds': [42, 43, 44],
        'calibrators': {
            'platt': 'one-feature logistic regression on clipped probability logits, C=100',
            'isotonic': 'isotonic regression with out-of-bounds clipping'},
        'metrics': METRICS,
        'per_seed': records,
        'summary_mean_and_sample_sd_across_seeds': summary,
        'input_sha256': {
            'frozen_probabilities_npz': sha256(archive_path),
            'stage3_training_metadata': sha256(public / 'training.json')},
    }
    output_json = public / 'probability_calibration_summary.json'
    output_csv = public / 'probability_calibration_summary.csv'
    output_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    write_csv(output_csv, summary)
    return report, output_json, output_csv


def main():
    config = load_json(CONFIG)
    _, local, public, dataset, _, labels = inputs(config)
    report, output_json, output_csv = calibrate_and_score(
        config, local, public, dataset, labels)
    print(json.dumps(report['summary_mean_and_sample_sd_across_seeds'], indent=2))
    print(f'Wrote aggregate calibration audit to {output_json.relative_to(ROOT)}')
    print(f'Wrote table rows to {output_csv.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
