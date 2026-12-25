"""Diagnostic helpers shared by deployment validation and unit tests."""
import sys


def configure_utf8_output():
    """Keep Chinese readable in Windows consoles and redirected Python logs."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')


def transcript_differences(predictions, baseline_key='pytorch_full_fp16'):
    reference = predictions[baseline_key][0]
    differences = []
    for backend, repeats in predictions.items():
        for repeat, candidate in enumerate(repeats):
            if candidate != reference:
                differences.append(dict(backend=backend, repeat=repeat,
                                        reference=reference, candidate=candidate))
    return differences


def validation_failures(core_rows, hybrid_rows):
    failures = []
    for row in core_rows:
        if not row['passed']:
            failures.append(dict(stage='encoder_numerical', case=row['case'],
                                 threshold=row['relative_l2_threshold'],
                                 metrics=row['metrics'][row['candidate_backend']]))
    for row in hybrid_rows:
        if not row['predictions_equal']:
            failures.append(dict(stage='transcript_agreement', case=row['case'],
                                 differences=row['transcript_differences']))
    return failures
