# Stage 2 local presence and segment routing

## Purpose

Test whether lightweight enrollment-conditioned activity estimates reduce target speech damage and competitor insertions while remaining practical on one RTX 4060 Ti 8 GB. The local study supplies acoustic diagnostics, statistical comparisons and reproducible failure cases for the Applied Acoustics manuscript direction.

## Data partition

All recordings currently originate from official AISHELL-5 Dev. The names internal_eval1 and internal_eval2 identify project subsets.

| Role | Sessions | Identities |
|---|---|---|
| Fitting | 001, 011, 018 | P0247, P0248 |
| Calibration and threshold selection | 002, 012, 013 | P0247, P0248 |
| internal_eval1 | 003, 004, 005, 008, 014, 016 | P0181, P0182 |
| internal_eval2 | 006, 007, 009, 010, 015, 017 | P0111, P0112 |

Both target assignments from each farfield window remain in the same partition. The fit and calibration partitions are session-disjoint and share identities. Evaluation speakers are disjoint from development. The configured primary training seed is 42. Seeds 43 and 44 assess training sensitivity of probability metrics. ASR routes use the primary seed. Five separate bootstrap seeds assess resampling sensitivity.

Only same-session registrations enter fitting and calibration. Short, noisy, cross-session and wrong-speaker registrations enter stress evaluation. Frame labels follow the actual registered identity. Wrong-speaker transcription is scored against both the original target and registered identity. The wrong registration selects the other participant in the recording. This measures identity redirection with a present participant. Unrelated absent-speaker enrollment remains a future control.

## Frozen acoustic frontend

Use the existing WeSep and ECAPA checkpoints, the existing 6-second enrollment protocol and the frozen 0.1 cosine threshold for target-VAD and extraction verification. Frame embeddings use 2-second context and a 0.5-second center gate. Existing cached embeddings and extracted waveforms are reused. New routes retain the original time axis.

Observable features include raw and extracted enrollment cosine, raw-to-extracted embedding cosine, raw and extracted VAD occupancy, raw and extracted log power, local cosine context, valid-embedding indicators and enrollment duration. The extracted log-power feature follows the existing peak-normalized extractor output. Physical attenuation measurements use the identical-gain WeSep output as a parent.

The activity MLP has 12 inputs, 16 hidden units and one output, for 225 trainable parameters. Feature scaling is fitted on fitting sessions. Training uses a fixed budget of 250 optimizer epochs and alpha 0.01. Iteration counts and convergence warnings are retained. All three MLP seeds reached this budget in the initial local run. This is a preliminary fixed-budget model study.

A raw-cosine logistic model supplies a scalar baseline. The no_speaker_mlp ablation removes direct enrollment cosine features and their local averages. Its extracted audio still comes from enrollment-conditioned WeSep. Interpret this as an ablation of direct enrollment similarity evidence.

A logistic Platt mapping is fitted on calibration sessions. Report Brier score, NLL, 10-bin equal-width ECE, AUROC and average precision before and after calibration. Threshold-based columns in the uncalibrated rows reuse the selected calibrated threshold as descriptive operating-point diagnostics. Pooled activity and observable window features feed a separate 11-parameter window logistic classifier with its own Platt mapping.

## Threshold selection and routes

Frame labels use at least 25% target activity in the center gate. Window presence labels use more than 0.10 seconds of actual registered activity. These annotation-derived labels enter fitting and offline scoring.

Thresholds are selected on calibration sessions by maximizing specificity under at least 95% recall, followed by F2 and a lower threshold tie-break. The configuration records the candidate grid. If the recall condition has no feasible candidate, maximize recall followed by specificity. Calibration data also select thresholds, so its reported performance is descriptive.

| Method | Decision and output |
|---|---|
| wesep_verify | Frozen cosine verification mask after extraction |
| valid_simple_gate | Emit the cached wesep_verify output when predicted target-VAD interval union lasts at least 0.10 seconds |
| calibrated_window | Emit the cached wesep_verify output when calibrated window probability passes the frozen window threshold |
| segment_mlp | Retain extracted waveform only in center gates passing the frozen activity threshold |
| segment_router | Suppress low probability gates, use WeSep in the uncertainty band and use verified extraction in high probability gates |

The uncertainty band extends from the frame threshold to threshold plus 0.20, capped at 0.95. This width is fixed before evaluation. Segment routes run independently of the window classifier to isolate their effects. The full-window classifier presently uses extracted evidence and adds computation before rejection. It targets output filtering in this experiment.

Full-window alternatives reuse exact cached hypotheses. Segment routes receive new ASR on the actual changed waveforms. Exact waveform matches reuse frozen baseline hypotheses after model, source and inference-configuration checks. Quality batches are fixed before cache filtering to preserve padding and composition across resumes. The cache audit records prior independent-output variation for identical waveforms. ASR remains Qwen3-ASR-0.6B with empty context, fp16, eager attention, 15-second energy chunks, one-second overlap and quality batch size four.

## Evaluation

Report corpus CER, S/D/I, macro speaker CER, empty-reference nonempty output rate, characters per absent-target minute and registered-speaker CER. Same-session conversation summaries include the combined evaluation and each internal speaker pair.

Bootstrap resamples whole sessions and whole speaker pairs with paired candidate/baseline inputs. Five bootstrap seeds share fixed models and hypotheses. The evaluation has twelve sessions and two speaker pairs. Generalization uncertainty remains sensitive to the limited independent identities.

Failure strata cover low nearfield power relative to enrollment using both a fixed minus 10 dB threshold and a development-derived 25th percentile, utterances at most one second, overlap, competitor boundaries within 300 ms and registration stress. S/D attribution follows reference Levenshtein alignment. Insertions anchor to the next reference character, or the last character at the end. This is a reference-text attribution convention. Empty-reference output remains in per-window controls.

SIR strata use a farfield exclusive-region energy ratio with development quantile boundaries. Overlap strata use target-overlap union duration divided by target union duration. Every stratum table separates development, combined evaluation and the two internal subsets.

Routing energy retention uses output energy divided by energy in its identical-gain parent WeSep waveform. Target-only and competitor-only regions exclude overlap. Region labels support offline diagnosis. These quantities measure energy retained on activity regions with residual crosstalk. Historical nearfield SI-SDR/SDR/segmental SNR remain exploratory pending delay and acoustic channel validation.

## VAD mechanism check

A separate CPU-only sensitivity study compares the original waveform, fixed gains of two and four, and RMS normalization to 0.03 with gain capped at eight. Select the union-speech F1 setting on development. Report target-frame misses and nonspeech false positives on evaluation. This is a post-hoc diagnostic and remains separate from the frozen neural routes. A gain_target_vad follow-up applies the development-selected gain only to VAD, reuses or fills frozen ECAPA features on original-amplitude audio and applies the original 0.1 cosine threshold. Its output ASR uses the original farfield amplitude. This follow-up supplies a simple mechanism-based comparison.

## Exploratory guard combinations

After observing ASR hallucinations on all-zero signals, an additional analysis combines the frozen router with an exact-zero waveform guard and the frozen window classifier. Accepted signals reuse identical cached hypotheses, while rejected signals emit empty text. This post-hoc analysis is recorded separately from the fixed primary routes.

## Timing

The probability head is timed on CPU using cached features. This measurement excludes the encoder, extraction and ASR. New quality ASR records warm batch throughput and GPU allocated/reserved peaks.

A separate batch-one study loads ECAPA/WeSep and ASR together. It times fresh feature extraction, waveform routing and ASR on the same session workload with randomized method order. Report P50/P95, aggregate RTF and peak allocated/reserved memory. Enrollment embeddings and model loading are recorded separately. Offline embedding context and streaming lookahead should remain explicit in a future streaming study.

## Reproduction

Use the existing Linux or WSL inference environment and local assets. Preserve the existing base configuration and its content hashes.

```bash
python -m scripts.target_benchmark.stage2 all
python -m scripts.target_benchmark.stage2_diagnostics
python -m scripts.target_benchmark.stage2_timing --items 12
python -m scripts.target_benchmark.stage2_vad_sensitivity
python -m scripts.target_benchmark.stage2_gain_baseline all
python -m scripts.target_benchmark.stage2 report
python -m scripts.target_benchmark.stage2_diagnostics
python -m scripts.target_benchmark.stage2_combined_routes
python -m scripts.target_benchmark.stage2_figures
python -m scripts.target_benchmark.stage2_writeup
python -m scripts.target_benchmark.stage2_validate
python -m scripts.target_benchmark.stage2_manifest
python -m unittest discover -s tests -p 'test_target_benchmark*.py'
python -m scripts.target_benchmark.release
```

The complete local study can also be reproduced with bash scripts/run_target_stage2.sh and the PYTHON environment variable pointing to the existing inference environment.

The stage2 driver also accepts prepare, train, materialize, infer and report individually. Training can run on CPU after feature preparation. Inference supports exact-waveform content caches and checkpointed batches. Run all GPU workloads sequentially on the local 8 GB card.

Models, embeddings, waveforms, labels and transcripts remain in ignored local directories. The release includes configuration, source, tests, aggregate and text-free per-item diagnostics. scikit-learn and joblib are already present in the full benchmark inference lockfile. CPU unit tests use synthetic inputs and require the existing minimal test dependencies.

## Manuscript readiness

The local Stage-2 results are an engineering and hypothesis-testing checkpoint. Broader independent identities, externally sourced acoustic evaluation, a second extraction baseline, acoustically validated references and a documented novel contribution remain part of the manuscript work. Journal formatting, submission statements and the current author guide should be checked at manuscript preparation. GPU rental decisions should follow evidence of transferable improvement and a concrete memory-bound next experiment.
