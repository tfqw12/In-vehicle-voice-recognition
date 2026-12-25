# Manuscript evidence scaffold

Working venue is Applied Acoustics. This file contains measured methods and results for revision. Journal-specific formatting and current submission checklist await official-guide verification.

## Working title

Conservative Target-Speaker Activity Gating for In-Vehicle Speech Recognition under Competing Speech

## Study status

The study is an adaptive internal validation using official AISHELL-5 Dev. Earlier stages inspected both internal evaluation pairs. The current stage freezes all model fitting and selection on development sessions. Independent external confirmation is pending.

## Methods draft

Eighteen in-vehicle sessions cover six speaker identities in three pairs. Two identities supply development data. The other four identities form two internal evaluation subsets. Fit sessions 001, 011 and 018 and calibration sessions 002, 012 and 013 remain disjoint. Registration uses a reserved initial region and six seconds of solo speech. Short, cross-session, noisy and wrong-participant registrations test sensitivity.

The pipeline combines a frozen enrollment-conditioned WeSep extractor, ECAPA similarity verification and Qwen3-ASR-0.6B. A 16-unit activity MLP uses twelve observable audio and enrollment features. Three seeds train separately with stronger regularization and an expanded iteration budget. A logistic window classifier pools observable activity probabilities. All trainable parameters are fitted on development-fit sessions.

The conservative router starts from the verified extraction. It suppresses sustained low-probability runs with weak raw and extracted target similarity, available extracted embeddings and a minimum duration of one second. A 100 ms margin at both edges protects neighboring activity. Every output sample equals either its parent sample or zero. Whole-window and exact-zero guards can bypass ASR. Calibration ASR selects thresholds subject to a corpus-CER preservation constraint.

Quality comparisons use fixed hypotheses for byte-identical float32 waveforms after model and engine compatibility checks. Changed waveforms use fresh inference in canonical batches. The exact-zero comparator separates deterministic silence protection from learned gating. Corpus CER and substitution, deletion and insertion counts use target-only references. Target-absent controls use nonempty-output rates and characters per minute.

Three training seeds quantify model sensitivity. Five bootstrap seeds quantify Monte Carlo sensitivity of session-clustered paired CER intervals. Twelve evaluation sessions belong to two speaker pairs, which limits identity-level inference. Batch-one timing includes disk read, uncached feature extraction, extraction, routing and ASR, with registration preparation recorded separately.

## Measured results

All fits met their fixed stopping conditions and the training-seed CER spread was small. The predeclared efficacy screen remains unmet. The primary session-bootstrap interval includes zero and the primary seed improves only one internal speaker pair. For the trained routers, the observed reduction in absent nonempty output is fully reproduced by exact-zero protection.
The original verified-extraction CER is 64.11%. Adding exact-zero protection gives 64.13%. The three conservative-router seeds have mean CER 64.01%, sample standard deviation 0.054 percentage points and range 0.108 percentage points.

An exploratory deterministic cosine-run comparator reached CER 56.45%, with internal-pair CER 70.66% and 44.68%. Its CER difference from the original baseline was -7.654 percentage points with a session-bootstrap interval [-11.214, -4.383]. This comparator was added after the main results. Fresh independent confirmation remains pending.

The deterministic comparator reduced full-window insertions by 702 while increasing deletions by 233. Additional deletion on short and low-energy speech remains an important tradeoff. Its mean target-only energy retention relative to the identical-gain verified parent was 0.9658 over 143 valid windows, and mean competitor-only retention was 0.6419 over 130 valid windows.

The development objective selected segment threshold 0.3 and window threshold 0 for every seed. The combined and segment-only routes are consequently identical. The selected window-only ablation reduces to exact-zero protection. This documents a rejected component within the selected pipeline.

Use the linked result tables for all per-pair counts, target-absence behavior, registration controls, failure strata, uncertainty and runtime. Preserve negative findings and the zero-guard attribution when drafting the final abstract.

## Evidence-linked tables

- summary.csv contains corpus CER, S/D/I and both internal pairs for three seeds and ablations.
- zero_guard_summary.csv and learning_vs_zero_guard.json isolate the contribution of learned masking.
- matched_registration.csv contains matched-subset registration sensitivity.
- failure_strata.csv and sir_overlap_strata.csv contain diagnostic strata with sample counts.
- paired_bootstrap.json, training_seed_sensitivity.csv and retraining_check.json separate uncertainty sources.
- end_to_end_timing.csv contains paired-workload P50/P95, RTF and memory.

## Discussion and remaining evidence

The original restoration router reduced deletion while increasing competing-speaker insertion. Conservative suppression tests the complementary tradeoff. Low-energy target speech, short utterances and overlap boundaries are prespecified diagnostic conditions. A stable training process and a statistically supported transferable ASR gain are separate evidence questions.

The current dataset has two training identities, four internal evaluation identities and one extraction architecture. Wrong registration uses the other present participant. An unrelated absent enrollment identity remains a useful control. Nearfield SI-SDR, SDR and segmental SNR require delay and channel validation. Physical suppression comparisons should preserve gain. Fresh independent identities, a second extractor, a broader acoustic setting and a clearly supported methodological contribution remain priorities before final submission.

## Writing work that can proceed

Prepare the dataset protocol, reproducibility statement, implementation description, measured failure analysis and tables. Verify current journal instructions, complete related-work references and establish the contribution against closely related target-speaker detection, extraction and selective ASR studies before finalizing a submission claim. No external submission has been made.

## Stage-4 deterministic protection follow-up

Twelve development candidates tested negative-run duration, edge protection, cosine bounds, neighboring target evidence, short VAD islands and observable low-energy protection. All choices used calibration sessions 002, 012 and 013. The primary deletion-constrained choice was a 0.5-second neighborhood around cosine evidence of at least 0.3. A cosine bound of 0.25 was retained as the secondary efficacy choice.

The primary protection reached internal CER 57.02% against 56.45% for the original deterministic rule. It reduced total deletions by 11 and increased insertions by 51. Short-utterance deletion increased by one, and low-energy deletion was unchanged. Its restored samples covered approximately 2.47 seconds of exclusive target activity and 10.25 seconds of exclusive competing activity across target tasks. This supplies an interpretable negative result for neighborhood restoration.

The cosine-0.25 secondary reached internal CER 53.31%, with 1444 substitutions, 2341 deletions and 659 insertions over 8336 reference characters. Compared with the original cosine rule, the CER difference was -3.143 percentage points with a session-bootstrap interval of [-6.386, -0.652] for seed 42. Both internal pairs improved. Deletions increased by 226, including increases in short and low-energy strata. The lower CER therefore accompanies a measurable target-retention cost. Preserve both operating points in the manuscript.

Six development-only soft-attenuation candidates followed this analysis. Uniform and uncertainty-conditioned attenuation reduced some deletions while admitting more insertions. Short-VAD-island attenuation at gain 0.3 restored 22 development deletions relative to the stronger hard gate, including four short and four low-energy deletions. Target-absent nonempty output changed from 2/12 to 3/12 and exceeded the additional screening allowance. No new soft candidate advanced to frozen internal evaluation. The additional rescue-selection criterion was introduced after reading the development screen and is documented in selection_history.json.

The paired runtime study used twelve session windows and batch one. The stronger hard gate had P50 2.361 seconds, P95 6.057 seconds, RTF 0.122, allocated peak about 4.61 GiB and reserved peak about 6.85 GiB. Disk read, uncached features, extraction, routing and ASR were included, with enrollment prepared separately. Existing local 8-GB hardware remains adequate for these experiments.

These findings add a reproducible operating-point study and interpretable failure analysis. Submission validation should prioritize independent identities and acoustic conditions, upstream deletion, and a second extraction architecture. Author-guide access remains pending after repeated official-page HTTP 403 responses.


## Stage 5 原始音频回退与删除机制

本轮新增局部 VAD 岛声纹重算、有限支持修补、原始混合音频回退与低阈值 VAD 共四组开发筛选。候选扩展的顺序、负结果、选择规则及后续 S+D 与实际波形恢复约束均在配置和协议中保留。

冻结后的主表、配对统计、短语音与低能量误差、局部波形恢复、目标缺席、注册失配和本机成本统一见 [第五阶段研究决策](STAGE5_DECISION.md)。无文本公开实验总表位于 `results/public/target_speaker_v1/stage5/experiment_table.csv`。

本轮仍使用官方 AISHELL-5 Dev 内部划分，评测覆盖两个身份对，先前已多次查看。后续论文确认优先补充独立身份、独立环境或替代提取器。当前规则和局部特征实验沿用本机 8 GB 显卡，更多显存的租用决策随实际模型与测量成本重新评估。

Applied Acoustics、Digital Signal Processing、Speech Communication 官方作者指南的重试和更正记录见 [指南访问记录](JOURNAL_AUTHOR_GUIDES.md)。具体投稿格式与费用继续等待官方正文核验。
