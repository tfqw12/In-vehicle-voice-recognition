# Final Eval1/Eval2 experiment table

Percentages are character error rate or target-absent nonempty-output rate. S/D/I are character substitutions, deletions and insertions. Eval1+Eval2 rows pool counts across the two independent sets.

| Split | Method | Condition | Registration | Tasks | Ref | S/D/I | CER | Nonempty on target-absent | Output units on empty ref | P50/P95 route (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Eval1 | raw_all_03 | conversation | same_session | 224 | 10025 | 1448/5467/729 | 76.25% | — | — | 1.698/6.511 |
| Eval1 | raw_all_03 | conversation | wrong_speaker | 224 | 10025 | 2260/6443/1703 | 103.80% | — | — | 1.266/5.689 |
| Eval1 | raw_all_03 | target_absent | same_session | 54 | 0 | 0/0/130 | NA | 37.04% | 130 | 0.550/1.403 |
| Eval1 | raw_all_03 | target_absent | wrong_speaker | 54 | 0 | 0/0/231 | NA | 51.85% | 231 | 0.206/0.458 |
| Eval1 | raw_all_03_presence_gate | conversation | same_session | 224 | 10025 | 1368/5746/725 | 78.19% | — | — | 1.698/6.511 |
| Eval1 | raw_all_03_presence_gate | conversation | wrong_speaker | 224 | 10025 | 2120/6631/1608 | 103.33% | — | — | 1.266/5.689 |
| Eval1 | raw_all_03_presence_gate | target_absent | same_session | 54 | 0 | 0/0/108 | NA | 20.37% | 108 | 0.550/1.403 |
| Eval1 | raw_all_03_presence_gate | target_absent | wrong_speaker | 54 | 0 | 0/0/154 | NA | 31.48% | 154 | 0.206/0.458 |
| Eval2 | raw_all_03 | conversation | same_session | 176 | 8724 | 1375/4128/302 | 66.54% | — | — | 1.409/2.786 |
| Eval2 | raw_all_03 | conversation | wrong_speaker | 176 | 8724 | 1950/6254/2431 | 121.91% | — | — | 1.116/2.333 |
| Eval2 | raw_all_03 | target_absent | same_session | 43 | 0 | 0/0/23 | NA | 18.60% | 23 | 0.512/0.915 |
| Eval2 | raw_all_03 | target_absent | wrong_speaker | 43 | 0 | 0/0/197 | NA | 69.77% | 197 | 0.188/0.433 |
| Eval2 | raw_all_03_presence_gate | conversation | same_session | 176 | 8724 | 1343/4210/301 | 67.10% | — | — | 1.409/2.786 |
| Eval2 | raw_all_03_presence_gate | conversation | wrong_speaker | 176 | 8724 | 1917/6295/2387 | 121.49% | — | — | 1.116/2.333 |
| Eval2 | raw_all_03_presence_gate | target_absent | same_session | 43 | 0 | 0/0/19 | NA | 13.95% | 19 | 0.512/0.915 |
| Eval2 | raw_all_03_presence_gate | target_absent | wrong_speaker | 43 | 0 | 0/0/159 | NA | 55.81% | 159 | 0.188/0.433 |
| Eval1+Eval2 | raw_all_03 | conversation | same_session | 400 | 18749 | 2823/9595/1031 | 71.73% | — | — | — |
| Eval1+Eval2 | raw_all_03 | conversation | wrong_speaker | 400 | 18749 | 4210/12697/4134 | 112.22% | — | — | — |
| Eval1+Eval2 | raw_all_03 | target_absent | same_session | 97 | 0 | 0/0/153 | — | 28.87% | 153 | — |
| Eval1+Eval2 | raw_all_03 | target_absent | wrong_speaker | 97 | 0 | 0/0/428 | — | 59.79% | 428 | — |
| Eval1+Eval2 | raw_all_03_presence_gate | conversation | same_session | 400 | 18749 | 2711/9956/1026 | 73.03% | — | — | — |
| Eval1+Eval2 | raw_all_03_presence_gate | conversation | wrong_speaker | 400 | 18749 | 4037/12926/3995 | 111.78% | — | — | — |
| Eval1+Eval2 | raw_all_03_presence_gate | target_absent | same_session | 97 | 0 | 0/0/127 | — | 17.53% | 127 | — |
| Eval1+Eval2 | raw_all_03_presence_gate | target_absent | wrong_speaker | 97 | 0 | 0/0/313 | — | 42.27% | 313 | — |

## Locked conclusions

- Eval1 and Eval2 use the same 90 s registration reserve, 1 s cumulative enrollment rule, 0.5 s eligible segment rule, 100 ms competing-speech margin, 20 s complete-window rule and frozen Dev gate threshold.
- Across both independent sets, the presence gate reduces target-absent nonempty output while preserving a measurable target-present deletion cost.
- Error rates remain high for this difficult natural in-car target-conditioned task. The results support a cautious safety-control interpretation and motivate calibrated probabilistic routing as future work.
