# Controlled mixtures of independent in-car recordings

## Question and scope

Which source supplies energy when the similarity screen adds samples at zeros of the hard route? What happens to the transcript if the same samples carry only one component? This post-hoc experiment reuses the Stage 7 roster, enrollment, routing settings and recognizer. All gains and interventions are descriptive. The original conversation endpoints and thresholds remain fixed.

A preliminary within-session pilot found annotated overlap in 31 of 52 selected target excerpts. That design also admitted an extra session from the local audio cache. We excluded the pilot from the source estimates below. Protocol v2 uses the locked task lists and pairs separately recorded, annotated solo excerpts from different sessions with disjoint speaker IDs. The components retain residual vehicle noise and possible unannotated leakage. They give exact digital references for the remix. Natural far-field source attribution remains uncertain.

## Design

1. Take both one-second registrations from each of the 14 Eval1 and 11 Eval2 full-pair sessions. Verify the registration digests. Source intervals must begin at or after 90 s, have nonempty normalized labels, last 0.4 to 6 s, and be free of other-speaker labels including 100 ms on either side. Exclude marked events from source utterances.
2. For each of 50 participant-sessions, select the closest duration to 0.7, 1.5 or 3.0 s in each occupied bin `[0.4,1)`, `[1,2)` or `[2,6]`. Resolve ties by onset. This gives 48 short, 47 medium and 50 long targets. Within split, match each to the closest unused duration in a separate session whose two speakers are disjoint from the target session. Exclude all chosen target excerpts from the donor pool. Each source excerpt is used in one pair. The 145 pairs comprise 81 Eval1 and 64 Eval2 pairs, with repeated speakers and sessions.
3. Align both near-field DA crops at sample zero at 16 kHz. Crop or zero-pad the competitor to the target length in the mixed conditions. Normalize each component to unit RMS over that support. For relative level `L`, apply competitor gain `10^(L/20)`, then scale both components by one factor to a mixture peak of 0.9. The levels −6, 0, +6 and +12 dB are competitor relative to target. A positive level indicates a louder competitor. Single-source controls retain the active source's original length.
4. Apply frozen `route_pair` to each mixture. Write hard 0.25 (`h`), fallback (`y`), raw mixture (`x = u + v`) and oracle target (`u`). The one-second enrollment belongs to the target session. Qwen3-ASR-0.6B uses the Chinese prompt, empty context, greedy FP16 decoding and batches of up to four. Silence maps to empty output. The subsequent transcript release rule is off. Competitor-only controls have an empty target reference and use nonempty rate and output length.
5. For each two-source mixture with an addition, decode two further waveforms. Preserve the hard waveform outside the added support and fill only that support with the gain-matched target or competitor. Hold extraction, support and gain fixed. Repeat the two original decodes in this second batch as a reproducibility check. These interventions measure changes in whole-clip edit counts. Local character attribution would require time-aligned reference and hypothesis labels.

## Measurements

- Use the exact support `M = (h == 0) & (y != 0)`. Verify that `h` and `y` coincide elsewhere and that `y[M] = g x[M]` for the common peak-matching gain `g`. Each mixture contributes one observation, including when its support is discontinuous.
- Let `Et` and `Ec` be sums of squared gain-scaled target and competitor samples within `M`. The pooled competitor share is `sum(Ec) / sum(Et + Ec)`. The overlap cross term `2 g² <u[M],v[M]>` is separately recorded and checked against the actual added signal energy. The fraction of clips with `Ec > Et` weights each affected clip equally.
- Restrict each vector to `M` before mean subtraction. Project the added waveform onto each centered reference. SI-SDR in dB is `10 log10(projected energy / residual energy)`. Report medians of finite scores in dual-source mixtures. Empty, silent and perfect-projection cases have no finite estimate and are blank. A silent hard baseline has no local SI-SDR contrast.
- CER is the sum of substitutions, deletions and insertions divided by the summed target reference length. Report all trials separately from the affected subset. Each gain reuses the same 145 pairs. The leave-one-out ranges omit a target session and all its assigned target clips across gains. They summarize sensitivity to target sessions. Donor sessions and speakers may recur, so these ranges are descriptive.

## Findings

The 870 stimuli included 580 two-source mixtures and 290 single-source controls. Forty-nine had additions, including 13 target-only controls and zero competitor-only controls. The 36 affected two-source mixtures span 22 source pairs and 13 target sessions. Their 9.557 s of added signal had a 63.6% competitor share, ranging from 47.7% to 75.9% when omitting one target session. Median local SI-SDR was −8.7 dB against the target and +9.1 dB against the competitor. Competitor energy exceeded target energy in 26 of 36 mixtures.

| Relative level | Added / 145 | Added seconds | Competitor dominant | Competitor energy | Median target SI-SDR | Median competitor SI-SDR |
|---|---:|---:|---:|---:|---:|---:|
| −6 dB | 19 | 6.755 | 13/19 | 36.1% | −7.9 dB | +8.3 dB |
| 0 dB | 9 | 1.263 | 6/9 | 82.8% | −12.0 dB | +9.9 dB |
| +6 dB | 4 | 0.320 | 3/4 | 92.7% | −8.8 dB | +7.1 dB |
| +12 dB | 4 | 1.220 | 4/4 | 99.0% | −6.0 dB | +7.6 dB |

At −6 dB the majority of affected clips favored the competitor, while higher-energy clips gave the target a larger total energy share. Both positive levels had just four additions each, all from Eval2. Different clips entered the conditional summaries at different levels. The experiment supports a risk analysis of selected mixture samples. Broader claims about source identity in natural sessions need independent validation.

### Recognition and component interventions

| Waveform | All 580 mixtures, 4,468 characters | 36 with additions, 420 characters | Change in S / D / I on these 36 vs hard |
|---|---:|---:|---:|
| Raw | 84.11% | 65.48% | — |
| Oracle target | 18.11% | 16.67% | — |
| Hard 0.25 | 54.14% | 29.05% | 0 / 0 / 0 |
| Fallback | 54.50% | 32.86% | +8 / −13 / +21 |
| Add target only | — | 26.90% | +6 / −15 / 0 |
| Add competitor only | — | 33.81% | +15 / −11 / +16 |

On the affected subset, fallback improved 3 clips, worsened 9 and left 24 edit totals unchanged. The two original routes produced identical normalized transcripts in all 72 repeated comparisons. Hard and fallback transcripts agreed on all 821 stimuli without additions. The leave-one-target-session-out range for the all-mixture CER change was +0.26 to +0.45 points. The competitor-only intervention removed 11 deletions while adding substitutions and insertions. Fewer deletions alone give ambiguous evidence of target character recovery. The acoustic measures are local and each recognition comparison scores the full clip.

Eval1 contributed 10 affected mixtures and Eval2 contributed 26. Competitor shares were 34.0% and 73.8%, respectively. Both splits had eight more errors under fallback on the dual-source test. The natural-session results address a different observation regime and are reported separately.

## Public files and independent checks

Files are under [the controlled mixture directory](../results/public/target_speaker_v1/stage7/controlled_source_mixture/).

| Filename | How to use it |
|---|---|
| `controlled_source_report.json` | Manifest digest, checks, hardware, timing, primary and intervention job counts |
| `controlled_source_task_metrics.csv` | Pseudonymous pair and task IDs, per-method edit counts, silent inputs and masked measurements. Select `method=fallback` before summing source energies. Mask metrics are repeated across methods for the same stimulus. |
| `controlled_source_summary.csv` | Split-specific and pooled gains. `add_target`, `add_competitor`, `repeat_hard` and `repeat_fallback` only cover affected two-source mixtures. |
| `controlled_source_paired.csv` | Compare `subset=all` and `subset=added`. `all_overlap` spans four levels. Edit changes are method minus hard. Empty strata have no conditional rows. |
| `controlled_source_omissions.csv` | Pooled contrasts recomputed after omitting each target session |
| `controlled_source_figure.svg` | Vector figure generated from the task metrics. A PNG preview is available on GitHub. |

The `pair_id` identifies a pair of source excerpts across all six conditions. `duration_bin` always describes the selected target. The oracle target uses the joint mixture gain. It may have a different peak from the target-only control. Audio, TextGrids, enrollment files, raw text, sample masks and weights stay local.

## Reproduction

Run from the repository root with the Stage 7 tasks, local source recordings, model assets and benchmark environment in place. The independent experiment uses `results/local/target_speaker_v1/controlled_source_mixture/independent_v2/`. Routes and predictions are checkpointed with a manifest digest. Use a fresh run directory if sources, model assets or routing code change. The plot needs only the public task CSV, NumPy and Matplotlib (3.10.0 used here).

```powershell
.\.venv\Scripts\python.exe scripts\target_benchmark\stage7_controlled_source_mixture.py --phase manifest
.\.venv\Scripts\python.exe scripts\target_benchmark\stage7_controlled_source_mixture.py --phase route
.\.venv\Scripts\python.exe scripts\target_benchmark\stage7_controlled_source_mixture.py --phase decode --batch-size 4
.\.venv\Scripts\python.exe scripts\target_benchmark\stage7_controlled_source_mixture.py --phase publish
.\.venv\Scripts\python.exe scripts\target_benchmark\stage7_controlled_source_plot.py
```

On an RTX 4060 Ti, routing took 285.8 s and decoding took 364.8 s. The separate processes reported PyTorch peak allocated/reserved memory of 6573.3/6592 MiB and 1685.3/2104 MiB, respectively. Timing covers the route loop including component construction and checkpoint writes and the decode loop including checkpoint writes. Model initialization, loading the decode queue, final exports and plotting are outside those timers. There were 3,624 waveform tasks, including 423 silent inputs assigned empty text and 3,201 nonzero inputs sent to ASR. No token cap was reached.

For a CPU-only audit of the published counts and energy closure, run `python -m unittest discover -s tests -p test_target_benchmark_controlled_source.py`.
