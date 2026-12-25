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

The full-window route uses `wesep_verify` when retained target activity is at least 0.10 s and emits empty text otherwise. The segment-mask candidate uses the cached 2 s / 0.5 s target-VAD transcript under the same activity threshold. The uncertainty fallback margin selected on development is 0.05 s and falls back to `wesep` inside the band.

| route | development CER | evaluation CER |
|---|---:|---:|
| full_window_wesep_verify | 0.6891 | 0.6086 |
| segment_mask_target_vad | 0.8311 | 0.7807 |
| uncertain_fallback_margin_0.05 | 0.6874 | 0.6086 |

The full-window route reduces evaluation CER from the un-gated `wesep_verify` value of about 0.6411 to 0.6086 while suppressing windows below the frozen activity threshold. The segment-mask candidate reaches 0.7807 on the same evaluation set. The fallback route matches full-window evaluation CER under this cache because few windows fall inside the selected uncertainty band.

## Timing and memory

See `stage1_timing_memory.csv`. The existing batch-1 timing workload reports P50/P95 end-to-end latency and peak allocated/reserved memory for all six frontends. The largest peak allocated value is about 6.66 GiB for speaker-gated and target-VAD paths, which fits the current RTX 4060 Ti 8 GB setup.

## Interpretation and limitations

- SI-SDR, SDR and segmental SNR use target nearfield audio as a reference proxy. Nearfield crosstalk can affect these values.
- SIR strata use a label-conditioned far-field energy ratio on target-only and competitor-only intervals. It is a diagnostic proxy for stratification.
- Bootstrap sensitivity uses five seeds and session-level resampling. The evaluation speaker-pair count is two, so confidence intervals should be read as sensitivity ranges.
- The time-extension ASR run used fresh inference for 864 new inputs. The 0 ms rows reuse the existing target-VAD cache.
