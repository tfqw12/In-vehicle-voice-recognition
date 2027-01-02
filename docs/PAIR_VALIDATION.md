# Speaker-pair sensitivity and additional evaluation

This update publishes analyses already computed during the December revision. It preserves the original Eval1 and Eval2 results and adds separate tables for the additional cohort and microphone-matched remixes. The work remains a feasibility and risk analysis.

## Natural conversations

The files in `results/public/target_speaker_v1/stage7/groups/` retain the speaker pair as a statistical group. All sessions, windows and target directions from a pair remain together during resampling. `pair_effects.csv` gives its task, control and character denominators, edit counts and method changes. `pair_omissions.csv` removes each pair in turn. `pair_summary.csv` gives character-weighted and equal-pair effects separately.

| Cohort | Pairs | Same-enrollment character-weighted CER change, pp | Equal-pair change, pp |
| --- | --- | --- | --- |
| Eval1 | 3 | −0.55 | −0.46 |
| Eval2 | 3 | −3.53 | −3.39 |
| Original pooled | 6 | −1.94 | −1.93 |
| Additional cohort | 12 | −2.35 | −2.34 |

Changes compare fallback with hard 0.25. Each original set has only three observed pairs. Its 27 ordered whole-pair resamples describe sensitivity to those pairs. The pooled draws preserve the Eval1/Eval2 strata. Session-bootstrap intervals are secondary and conditional on the recorded pairs. Eval2 prioritization was retrospective. One pair supplies 218 of its 308 net errors avoided.

The additional cohort uses archive-order selection from the AISHELL-5 training archive, one eligible session per pair, 192 conversation tasks, 47 absence controls and 8,968 reference characters. Corpus speaker identifiers are disjoint from all 18 prior speakers. Selection settings are in `configs/target_speaker_pair_extension.json`. Selection and the equal-pair endpoint were specified before this cohort's decoding, after inspecting the original evaluation sets. Eleven of 12 pairs improve. The equal-pair range from 50,000 bootstrap draws is −3.56 to −1.32 pp. This is an exploratory same-corpus extension. Pretrained-model speaker membership remains unknown. Wrong enrollment has an equal-pair change of +0.14 pp with a range spanning zero.

## Microphone-matched controlled mixtures

`controlled_far_field/` reports the DX01C01 remix replication. `groups/remix_summary.csv`, `remix_omissions.csv` and `matched_remix_difference.csv` compare the original near-field and matched far-field panels. There are 139 original utterance pairs and four relative levels per pair, giving 556 mixtures per microphone condition. Whole utterance pairs remain together across levels and microphone conditions in 20,000 stratified resamples. Speakers and sessions can recur across utterance pairs.

| Matched panel | Hard CER | Fallback CER | Change, pp |
| --- | --- | --- | --- |
| Near-field | 54.48% | 54.85% | +0.37 |
| Far-field | 86.86% | 86.23% | −0.63 |

Only five mixtures receive additions in both microphone conditions. The near-field and far-field affected subsets contain 36 and 17 mixtures respectively. Their pooled competitor energy shares are 63.6% and 46.0%. These constructed mixtures retain the acoustic paths of separately recorded excerpts and superpose their background tracks. Original excerpt alignment, gain normalization and residual leakage limit deployment interpretation. Full-clip character changes and source-specific additions are reported separately.

## Short speech and release controls

`cutoff_summary.csv` and `turn_errors.csv` replay cosine cutoffs from 0.20 through 0.40. The archived 0.30 cutoff remains frozen. Turn-level substitutions and deletions use reference-side alignment. Insertions remain in full-window CER. Re-decoding uses one transcript per distinct waveform. Small discrepancies with separately decoded archived runs are retained in the comparison columns. Use a common replay panel for cutoff comparisons.

`calibration.json` records Dev- and Eval1-selected ordinary VAD and energy thresholds. `release_transfer.csv` transfers each fixed threshold to Eval2 and the additional cohort. The earlier evaluation-budget-matched comparisons remain post-hoc. Both types are exploratory. Conditioned activity duration is a transcript release heuristic. Short target acceptance and remaining false output are central risks.

Some archived probe metadata report reserved-allocator counters above physical GPU capacity. Their relation to concurrent device and shared-memory use was not established. Raw counters remain available for provenance. Use the separately audited timing workload for hardware reporting and repeat synchronized device/shared-memory monitoring before capacity planning.

## Reconstruction

With the private local inputs restored, the scoring and group summaries can be rebuilt with these commands.

```bash
python scripts/target_benchmark/stage7_probe_scores.py extra
python scripts/target_benchmark/stage7_probe_scores.py replay
python scripts/target_benchmark/stage7_group_analysis.py
python scripts/target_benchmark/stage7_release_transfer.py
```

The last command also initializes the front end and checks local source audio. Model assets and a compatible inference environment are required. Original archive prefixes, task manifests, waveforms and decode caches are part of the private device-migration snapshot. Public files contain anonymized counts, numerical metrics and protocol hashes.
