# Stage 7 Eval1 independent-session result

## Scope

The official AISHELL-5 Eval1 archive contains 18 sessions and six speaker IDs. None of the six speaker IDs overlaps the retained Dev target-speaker IDs. The fixed registration protocol uses the first 90 seconds, annotated solo segments of at least 0.5 seconds, a 100 ms competing-speaker exclusion margin, and a 1-second cumulative enrollment. Four sessions contain at least one speaker without enough eligible registration speech, so 14 sessions and 278 target tasks were evaluated. Eval2 was downloaded and audited separately, and remains untouched for final validation.

The benchmark includes 224 target-present conversation tasks and 54 target-absent tasks. Each task was evaluated with same-session registration and a controlled wrong-speaker registration. The frozen 0.1-second target-activity threshold was selected on the existing Dev calibration results before Eval1 decoding.

## Main observations

| Condition | Standard raw fallback | Presence-gated fallback |
|---|---:|---:|
| Target-present CER, same registration | 76.25% | 78.19% |
| Target-absent nonempty rate, same registration | 37.04% | 20.37% |
| Target-absent output characters, same registration | 130 | 108 |
| Target-absent nonempty rate, wrong registration | 51.85% | 31.48% |
| Target-absent output characters, wrong registration | 231 | 154 |

The gate reduced target-absent nonempty output by 16.67% points for same-session registration and 20.37% points for wrong registration. It also reduced output character volume from 130 to 108 and from 231 to 154. Target-present CER increased by 1.95 points. The rule suppressed 32 of 224 same-session conversation tasks, which explains the recall trade-off.

## Interpretation

The simple activity gate is useful as a false-output control. Its Eval1 behavior does not support replacing the standard fallback as the primary recognition method because it removes too many target-present windows and increases pooled CER. The result supports a conservative abstention or review path, while a later learned presence model or calibrated probability gate should be evaluated on the fixed protocol.

## Reproducibility and release boundary

Public files contain aggregate metrics, metadata-only inventory, archive hashes, protocol configuration and scripts. Recordings, TextGrid files, reference text, ASR hypotheses, embeddings, model weights and local caches remain excluded from Git. The raw Eval1 and Eval2 archives are kept locally under the ignored data directory.
