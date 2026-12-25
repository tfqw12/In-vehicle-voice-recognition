# Stage 6 — offline validation on a single RTX 4060 Ti

Standard fallback remains the main comparison. Union reduced short and low-energy deletion counts to 106 and 91, while increasing CER to 52.05% from 50.05%. The paired difference was +2.00 points (95% session interval −1.19 to +5.14). All three development combinations and both original controls are preserved. No inference defaults changed.

ELDA Eval1 session 001 has a distinct speaker pair. Six seconds of solo enrollment consumed 358.596 seconds, leaving seven characters. Both pipelines made 13 errors. The subsequent one-second sensitivity study excluded the original scoring interval. Eight physical windows yielded 697 characters and 529 versus 526 errors. All three fewer errors were on one participant. The original and short protocols have different scoring windows. No population inference or official leaderboard comparison is intended. The envelope lag magnitude of 80 ms warrants caution at activity boundaries. Eval2 is untouched. FLEURS produced text on 21 of 48 clips for both methods, with 317 and 326 output characters respectively. Treat these as cross-corpus proxy negatives only.

## Evidence under results/public/target_speaker_v1

| Claim | Source | Interpretation |
|---|---|---|
| Internal error budget and timing | stage5/experiment_table.csv, stage5/raw_followup/per_task_metrics.csv and stage5/low_vad_followup/per_task_metrics.csv | 192 tasks, 96 physical windows, two pairs, repeated internal inspection |
| CER and deletion intervals | stage5/raw_followup/paired_bootstrap.json and deletion_bootstrap.json | paired sessions, 2,000 draws, seed 42, four sensitivity seeds |
| Local recovery | stage5/raw_followup/stratum_recovery_audit.csv | text attribution, overlapping strata, context and alignment confounding |
| Competitor enrollment | stage5/raw_followup/summary.csv | compare original and registered target references separately |
| Three support combinations | stage6/development/screen.json, stage6/internal/results.json, scores.csv and union_strata.json | exploratory. No inference default changes |
| External Mandarin | stage6/fleurs/protocol.json and results.json | proxy negative test. Participant overlap unknown |
| Eval1 | stage6/pilot and stage6/sensitivity | single ELDA session, separate cohorts, output counts and timing audit |

The initial overlapping internal runs were quarantined after a bootstrap-direction check failed. The retained run started with an isolated cache seeded from Stage 5 and ran sequentially with the comparison direction checked against direct count differences. The earlier Stage 1 reference-activity leak is documented in the project corrections. Its withdrawn score is excluded.

## Local GPU reproduction after Stage 5

Use the existing WSL benchmark environment, one job at a time. Use the original FLEURS Mandarin test archive at `data/fleurs_cmn_test.tar.gz`. Obtain AISHELL-5 from [OpenSLR 159](https://www.openslr.org/159/) under CC BY-SA 4.0. The [ELDA mirror](https://openslr.elda.org/resources/159/Eval1.tar.gz) served 1,807,925,818 bytes with session 001 first. The first 27 MiB contained the six complete pilot members. The main mirror had a different size and order. Check all six extracted member digests in the pilot audit before comparing runs. `data/elda-pilot.tar.gz` here denotes this prefix or the same full ELDA archive. The prep step stops after six complete members. FLEURS and AISHELL-5 remain with their providers.

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python -m scripts.target_benchmark.stage6
python -m scripts.target_benchmark.stage6_internal
python -m scripts.target_benchmark.stage6_fleurs
python -m scripts.target_benchmark.stage6_pilot data/elda-pilot.tar.gz
python -m scripts.target_benchmark.stage6_pilot data/elda-pilot.tar.gz --short
```
