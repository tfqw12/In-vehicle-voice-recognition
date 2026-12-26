# Stage 7 Eval2 locked validation report

Eval2 was run after the Eval1 protocol and Dev threshold were frozen. The public report excludes recordings, text, hypotheses and embeddings.

- Tasks: 219
- Methods: hard 0.25 extraction, raw mixture fallback, and raw mixture fallback with the frozen 0.1 s target-presence gate.
- Registration: same-session enrollment and controlled wrong-speaker enrollment.
- Target-presence gate: target VAD threshold 0.1 and minimum activity 0.1 s.
- Task manifest SHA-256: `c80510a37aabea291719b59c8b9eb6d2fa95056192ddfa909dcd190caa46cd0d`

| Method | Condition | Registration | Tasks | CER | S/D/I | Target-absent nonempty | Output units on empty ref | P50/P95 route (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| hard_025 | conversation | same_session | 176 | 70.07% | 1271/4599/243 | — | — | 1.409/2.786 |
| hard_025 | conversation | wrong_speaker | 176 | 118.91% | 1807/6460/2107 | — | — | 1.116/2.333 |
| hard_025 | target_absent | same_session | 43 | NA | 0/0/19 | 18.60% | 19 | 0.512/0.915 |
| hard_025 | target_absent | wrong_speaker | 43 | NA | 0/0/200 | 69.77% | 200 | 0.188/0.433 |
| raw_all_03 | conversation | same_session | 176 | 66.54% | 1375/4128/302 | — | — | 1.409/2.786 |
| raw_all_03 | conversation | wrong_speaker | 176 | 121.91% | 1950/6254/2431 | — | — | 1.116/2.333 |
| raw_all_03 | target_absent | same_session | 43 | NA | 0/0/23 | 18.60% | 23 | 0.512/0.915 |
| raw_all_03 | target_absent | wrong_speaker | 43 | NA | 0/0/197 | 69.77% | 197 | 0.188/0.433 |
| raw_all_03_presence_gate | conversation | same_session | 176 | 67.10% | 1343/4210/301 | — | — | 1.409/2.786 |
| raw_all_03_presence_gate | conversation | wrong_speaker | 176 | 121.49% | 1917/6295/2387 | — | — | 1.116/2.333 |
| raw_all_03_presence_gate | target_absent | same_session | 43 | NA | 0/0/19 | 13.95% | 19 | 0.512/0.915 |
| raw_all_03_presence_gate | target_absent | wrong_speaker | 43 | NA | 0/0/159 | 55.81% | 159 | 0.188/0.433 |

## Interpretation

On target-present same-registration tasks, the raw mixture fallback reached 66.54% CER and the presence gate reached 67.10%. The gate reduced target-absent nonempty output from 18.60% to 13.95% with same-session registration and from 69.77% to 55.81% with wrong-speaker registration. Under wrong-speaker registration, the gate reduced output units on target-absent tasks from 197 to 159.

The Eval2 result confirms the direction observed on Eval1. The gate controls false output, while its target-present recall cost remains visible. The gate should therefore be reported as a safety-oriented control or abstention option, with the raw fallback retained as the accuracy-oriented reference path.

## Reproducibility

The archive hash and inventory are recorded in `eval2_inventory.json`. The benchmark command, configuration, task manifest hash and aggregate metrics are versioned with the repository. GPU memory observations are recorded in `eval2_compute_observation.json`.
