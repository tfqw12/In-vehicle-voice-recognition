# Methodology corrections recorded on 2026-12-25

## Historical routing result

The Stage-1 gate reconstructed activity using window duration times target_activity_retained_fraction. This fraction depends on the annotated target activity. The resulting 60.86% evaluation CER is withdrawn.

The corrected implementation sums the union duration of predicted target-VAD retained intervals. Its evaluation conversation CER is 65.03%, compared with 64.11% for the original wesep_verify baseline. The selected development fallback margin changes to 0.10 seconds and yields 65.16% evaluation CER. Updated machine-readable Stage-1 route and summary files supersede the prior numbers. The original git revision preserves the historical record.

A synthetic regression test changes ground-truth retained fractions while holding predicted intervals fixed and requires identical routing results. Stage-2 inference feature and routing functions accept observable signals, probabilities and thresholds. Labels enter fitting and offline scoring.

## Acoustic measurements

Historical SI-SDR, SDR and segmental SNR compare nearfield and farfield paths without measured delay and channel correction. Nearfield channels also include crosstalk. These values are exploratory diagnostics.

Historical extraction energy changes combine routing with peak normalization. Their target and competitor region masks include overlap despite an exclusive-region description in the earlier protocol. Stage-2 energy tables use exclusive regions and an identical-gain parent WeSep waveform to isolate routing changes.

Historical Stage-1 SIR/overlap aggregate rows combined development and evaluation. Stage-2 stratum tables separate these partitions and use development-only quantile edges.

## Data and interpretation

internal_eval1 and internal_eval2 are project subsets of official AISHELL-5 Dev. They provide two disjoint evaluation speaker pairs. External official evaluation data remains a separate planned study.

The new model has only two fitting identities. Three training seeds describe fixed-budget activity-model sensitivity. New ASR routes use primary seed 42. Five bootstrap seeds describe resampling sensitivity. These counts and roles appear separately in public outputs.

## Identical-waveform inference audit

The initial Stage-2 rerun contained 410 unique waveforms identical to a frozen baseline input. Seventy-six of these independently generated hypotheses differed from their baseline counterpart despite matching model files, engine sources, runtime versions and nominal batch size. Batch grouping differed between runs.

The final evaluation shares the frozen baseline hypothesis for an identical waveform after asset and inference-configuration checks. Changed waveforms retain fresh ASR. Canonical quality batches are fixed before cache filtering so that resuming a run preserves batch composition. Public cache audits report both exact waveform reuse and observed prior output variation. Initial conversational progress numbers may change after this correction.

## Fixed-seed retraining audit

The feature dataset was rebuilt after the source audit and the same configured training seeds were refitted. Primary activity probabilities changed by at most about 0.0023 and pooled window probabilities by about 0.0061. Frozen thresholds remained 0.20 for the primary activity model and 0.50 for the window model. Final routing was rematerialized and changed waveforms were inferred. retraining_check.json records the observed differences. Bitwise stability across model loading and numerical execution remains a follow-up reproducibility study.
