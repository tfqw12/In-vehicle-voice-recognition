# Stage-1 reproducible target-speaker benchmark report

## Independent evaluation lists

- Eval1 uses speakers P0181/P0182 and sessions 003, 004, 005, 008, 014, 016. It contains 132 benchmark examples.
- Eval2 uses speakers P0111/P0112 and sessions 006, 007, 009, 010, 015, 017. It contains 132 benchmark examples.
- Thresholds remain frozen from development. The selected values are speaker_gate 0.0, target_vad 0.1 and wesep_verify 0.1.

## Main same-session CER

| subset | raw | target_vad | wesep | wesep_verify | nearfield | oracle_activity |
|---|---:|---:|---:|---:|---:|---:|
| eval1 | 1.1199 | 0.9187 | 1.0588 | 0.8253 | 0.4154 | 0.3601 |
| eval2 | 1.1610 | 0.7445 | 0.6137 | 0.4885 | 0.5409 | 0.3148 |
| evaluation | 1.1424 | 0.8234 | 0.8154 | 0.6411 | 0.4840 | 0.3353 |

## Time-extension ablation

| subset | 0 ms | 100 ms | 200 ms | 300 ms |
|---|---:|---:|---:|---:|
| development | 0.8453 | 0.8583 | 0.8639 | 0.8740 |
| eval1 | 0.9187 | 0.9142 | 0.9243 | 0.9333 |
| eval2 | 0.7445 | 0.7717 | 0.7964 | 0.8232 |
| evaluation | 0.8234 | 0.8363 | 0.8544 | 0.8731 |

The 0 ms setting is retained as the frozen baseline. The 100 ms extension improves Eval1 slightly and degrades Eval2. The 200 ms and 300 ms settings degrade the aggregate evaluation result. This indicates that boundary padding admits enough competing speech to offset recovered low-energy target speech.

## Gate routing

Corrected on 2026-12-25. The previous 60.86% evaluation CER is withdrawn. Routing previously used an annotation-dependent retained fraction. It now uses the union duration of predicted target-VAD intervals.

| route | development CER | evaluation CER |
|---|---:|---:|
| full_window_wesep_verify | 0.7040 | 0.6503 |
| segment_mask_target_vad | 0.8464 | 0.8238 |
| uncertain_fallback_margin_0.1 | 0.6943 | 0.6516 |

The corrected full-window gate reaches 65.03% evaluation CER. Its control-set behavior is reported in Stage 2. The fallback margin selected on development is 0.10 seconds.

## Timing and memory

See `stage1_timing_memory.csv`. The existing batch-1 timing workload reports P50/P95 end-to-end latency and peak allocated/reserved memory for all six frontends. The largest peak allocated value is about 6.66 GiB for speaker-gated and target-VAD paths, which fits the current RTX 4060 Ti 8 GB setup.


> Acoustic audit. Historical SI-SDR, SDR and segmental SNR use an unaligned nearfield proxy with channel mismatch. Historical extraction energy comparisons include peak normalization. Stage-2 routing attenuation uses the same-gain WeSep output as its parent and exclusive activity regions.

## Interpretation and limitations

- SI-SDR, SDR and segmental SNR use target nearfield audio as a reference proxy. Nearfield crosstalk can affect these values.
- SIR strata use a label-conditioned far-field energy ratio on target-only and competitor-only intervals. It is a diagnostic proxy for stratification.
- Bootstrap sensitivity uses five seeds and session-level resampling. The evaluation speaker-pair count is two, so confidence intervals should be read as sensitivity ranges.
- The time-extension ASR run used fresh inference for 864 new inputs. The 0 ms rows reuse the existing target-VAD cache.
