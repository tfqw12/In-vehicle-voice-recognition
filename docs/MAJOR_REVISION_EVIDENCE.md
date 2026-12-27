# Waveform routing and selective transcript release in AISHELL-5

This revision analyzes the existing hard-gated, fallback and release-rule outputs. No ASR weights, enrollment rules or external routing cutoffs were changed. All additional contrasts are exploratory. The main comparison for interpretation is the same-session Eval2 conversation CER change. That priority was specified retrospectively. The labeled [revision tables](../results/public/target_speaker_v1/stage7/revision/) cover only the original full-pair cohort.

## What the paired data show

| Enrollment | Eval1 change in CER, points | Eval2 change in CER, points | Pooled change, points |
|---|---|---|---|
| Same | −0.55 [−1.59, +0.46] | −3.53 [−7.17, −1.01] | −1.94 [−3.73, −0.60] |
| Wrong | −1.03 [−3.11, +0.36] | +2.99 [+0.54, +6.74] | +0.84 [−0.83, +2.80] |

Differences use fallback minus hard 0.25, with paired session-bootstrap percentile intervals. Each estimate divides summed error changes by summed normalized characters. Read [the direct comparison](../results/public/target_speaker_v1/stage7/external_core_comparison.csv) for the complete S/D/I counts. Eval1 includes pilot exposure. Eval2 used frozen routes and provides a separate check within this corpus. Pooling weights the two sets by their character counts.

Eval2's largest contributor was session 08, with 157 fewer errors out of the net reduction of 308. The corresponding speaker pair accounts for 218. Omitting the session gives −1.93 points and omitting the pair gives −1.50. In Eval1, omission of the largest contributing pair leaves zero net error change. Resampling the three observed pairs per set moves the interval for the same-enrollment difference between sets across zero. The small number of pairs limits inference about new speakers.

### Cohort definitions

* The original 25 full-pair sessions contributed 200 physical windows assigned to both occupants, giving 400 conversation tasks. Five Eval1 and six Eval2 conversation references have zero characters. Their insertions contribute to corpus CER. Dedicated absence controls comprise 54 Eval1 and 43 Eval2 clips selected from competitor turns. Each task has two enrollment conditions. Wrong enrollment supplies the voice of the other occupant while the requested identity stays fixed.
* [The extension](../results/public/target_speaker_v1/stage7/enrollment_challenge_summary.csv) uses one individually eligible target from each of the 11 excluded sessions. It contributes 88 conversation tasks and 20 controls in a separate same-enrollment analysis. Its CERs are 69.47% hard, 66.91% fallback and 68.71% released. Eleven participant-sessions remain enrollment-unavailable. The earlier combined coverage files describe availability under a different selection rule.

### Evidence index

All filenames below are relative to `results/public/target_speaker_v1/stage7/revision/`.

| Files | Unit and use |
|---|---|
| `analysis.json`, `paired_edits.csv` | Input hashes and 994 paired task/enrollment rows. Group by split, session and task. Physical windows are indexed within session. Each method has substitutions, deletions, insertions and output length. Public labels are pseudonyms. |
| `sessions.csv`, `speaker_pairs.csv` | Each effect is a ratio of sums. The per-session intervals resample eight physical windows 20,000 times, retaining both target assignments. Omission columns recompute the split effect. |
| `interactions.csv`, `pair_sensitivity.csv` | Subtract Eval1 from Eval2, then subtract same-enrollment from wrong-enrollment differences. Use identical draws for both conditions. Resample sessions 50,000 times within set, then separately enumerate 729 ordered combinations of three pair draws per set. The latter are descriptive sensitivity ranges. |
| `strata.csv` | Window-level effects by total target duration, near-channel target-interval RMS and annotated overlap. Quartiles are split-specific. Energy is missing when no target interval exists. |
| `verification_curve.csv` | Both registration trials per chunk. Original unpadded support duration, padded scoring crop for labels. Bins are left inclusive. The upper bound 3.01 includes 3 s. Low energy denotes the bottom within-set quartile of mixture RMS among short enrolled-speaker trials. Score sweeps hold the archived ASR results fixed. |
| `absent_pairs.csv` | `fu` and `gu` denote output characters for fallback and the release rule. Means over all controls and nonempty controls use separate denominators. `other_sec` and `energy` split controls at their median competitor duration and whole-clip RMS. The low group includes ties. |
| `release_cost_curve.csv`, `release_budget.csv` | For each cutoff, reuse fallback errors on released windows and assign the reference length as the withheld error count. Energy uses whole-window dBFS and ordinary VAD uses total unconditioned speech duration in seconds. Match each comparison to the observed number of nonempty controls using the least restrictive tested cutoff meeting that budget. These matched cutoffs use evaluation outcomes and have no deployment status. |
| `replay.json`, `local_envelopes.csv`, `local_envelopes_all_replays.csv` | CPU replays, packed-mask digest, counts and local acoustic diagnostics. See the protocol below. |
| `addition_window_edits.csv` | Changes in whole-window S/D/I by archived timing composition of additions. The dominant category requires at least 80% of added samples in one annotation class. The no-addition group is retained to expose decoder variability. |

### How to interpret the scores

At the frozen cutoff, 93/794 short clean enrolled-speaker trials passed and 26/794 other-speaker trials passed. At 0.20 the counts rose to 321 and 96. These are dependent trials from both registrations. A score sweep does not supply decoded CER at new routing thresholds. Low-energy short trials passed in 14/200 cases. The release rule separately measures accumulated raw-mixture VAD support with qualifying frame cosine. The learned frame-model diagnostics concern separate Dev experiments.

The original release rule leaves nonempty text on 17/97 same-enrollment and 41/97 wrong-enrollment controls. In the latter arm the registered occupant is speaking. There are no intent or execution labels. At the 17-control budget the common-decode CER was 73.01% for conditioned duration, 73.66% for ordinary VAD and 80.27% for energy. Four aggregate edits separate the common-decode result from the archived 73.03% gate run. Both results are retained.

Among 65 windows with at least 80% of additions during target-only annotation, total errors decreased by 388. In 29 windows with at least 80% during competitor-only annotation, errors increased by 101. The 238 no-addition windows showed two fewer errors in aggregate. These are post-hoc groups selected by timing composition. All edits are whole-window counts.

## Local acoustic protocol

Use the archived four-way addition counts under same enrollment. Replay only the 162 tasks with additions. A sample enters the mask when the hard parent equals zero and the fallback sample is nonzero. The replay digest hashes the concatenation of `numpy.packbits` byte arrays in Eval1 then Eval2 manifest order. The main analysis requires matching target-only, competitor-only, overlap and unannotated counts in every included task. Agreement on counts leaves sample-level agreement unverified. The parallel sensitivity table uses every CPU replay.

Use nonoverlapping 10 ms frames on a task-relative grid. Keep contiguous runs of at least 20 frames with at least 90% added samples in every frame. On the same mask, compute natural log mean-square power plus a floor of 1e-12 inside the logarithm. Compare the far-field signal with both DA channels using Pearson correlation per run. Peak scaling is constant within task. Exclude incomplete or constant-envelope runs. The primary timing assumption is synchronous sampling. A separate sensitivity calculation uses the lag maximizing envelope correlation on the first 90 s of annotated solo speech for each participant, from −40 to +40 ms in 10 ms steps. Positive shifts read later DA samples. Use zero when calibration support has fewer than 50 frames or zero variance. The evaluation audio never selects a lag.

Each run has equal weight. For each run subtract competitor correlation from target correlation. The 95% percentile interval for the mean difference resamples contributing sessions 20,000 times within set. A run receives a timing class at 80% annotation purity, with a mixed class for the remainder. Cross-talk and microphone response can make both correlations high. The diagnostic estimates envelope correspondence. It leaves speaker energy shares and the source of each edit unresolved.

The four count mismatches excluded one Eval1 and three Eval2 tasks from the main acoustic comparison. The retained 158 tasks yielded 190 runs in 24 contributing sessions covering 185.97 s. Synchronous mean correlations were 0.443 with the target microphone and 0.473 with the competitor microphone. The mean difference was −0.030 [−0.081, +0.016]. Calibration-based shifts gave −0.022 [−0.072, +0.026]. Including all CPU replays yielded 197 runs and a synchronous contrast of −0.032 [−0.082, +0.014]. Even among 94 runs dominated by target-only annotations, the target microphone had the higher correlation in 47. This weak discrimination leaves source ownership unresolved.

## Reproduction

For a public, CPU-only consistency check from the repository root with `requirements-benchmark-cpu.txt` installed, run

```sh
python -m unittest discover -s tests -p 'test_target_benchmark_revision.py'
python scripts/target_benchmark/stage7_pair_sensitivity.py
```

The latter regenerates the pair sensitivity CSV from text-free session counts. Local reconstruction requires the authorized AISHELL-5 archives, frozen WeSep and ASR assets and the benchmark environment described in [the reproduction notes](REPRODUCIBILITY.md). Use a separate working copy for reruns. The existing Stage 7 inventory, preparation and benchmark commands supply the two `tasks.json` and `results_eval*.json` files. The archived GPU audits `stage7_cosine_transfer_audit.py` and `stage7_added_sample_source_audit.py` produce the local chunk records and timing counts. With these inputs in `results/local/target_speaker_v1/stage7/`, run

```sh
python scripts/target_benchmark/stage7_revision.py
python scripts/target_benchmark/stage7_release_edits.py
python scripts/target_benchmark/stage7_pair_sensitivity.py
python scripts/target_benchmark/stage7_replay_masks.py
python scripts/target_benchmark/stage7_local_envelopes.py
python scripts/target_benchmark/release.py
```

The CPU replay skips existing private masks. Start with a fresh local replay directory if the model, inputs or routing code change. The release utility writes a source-and-metrics ZIP, a manifest with hashes and a scan report under `artifacts/`. Local audio, raw references, transcripts, embeddings, route masks, model weights and manuscript files are excluded. Development candidates are documented in `configs/target_speaker_stage4*.json`, `configs/target_speaker_stage5*.json`, `scripts/target_benchmark/stage6.py`, `results/public/target_speaker_v1/candidate_screen_summary.csv` and `results/public/target_speaker_v1/stage3/selection_trials.csv`.

## Controlled source attribution extension

The [independent-session protocol](CONTROLLED_SOURCE_EXPERIMENT.md) pairs 290 annotated solo excerpts from separate AISHELL-5 recordings. The 145 pairs yield 580 dual-source mixtures at four relative levels, plus 290 single-source controls. Frozen fallback added samples to 36 dual-source clips across 22 source pairs. The competing component dominated in 26 instances and contributed 63.6% of the added component energy. The leave-one-target-session-out range was 47.7% to 75.9%. Each positive level had just four additions, all from Eval2.

The public [paired contrasts](../results/public/target_speaker_v1/stage7/controlled_source_mixture/controlled_source_paired.csv) distinguish all mixtures from those with additions. The latter include two further interventions retaining only one added component at fixed gain and support. These measurements link the input change to full-clip edit counts. Natural far-field source attribution remains unresolved.
