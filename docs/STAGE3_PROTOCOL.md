# Stage 3 conservative target-presence routing

Specified on 2026-12-25 after Stage 2. The internal evaluation speaker pairs have already been observed. All new fitting and selection use development data. Subsequent scores describe adaptive internal validation. Fresh external confirmation remains pending.

## Fixed training and selection

Reuse frozen Stage-2 features and labels. Fit sessions are 001, 011 and 018. Calibration sessions are 002, 012 and 013. Train a 16-unit activity MLP for each seed 42, 43 and 44 on same-session registrations. Use alpha 1, Adam, at most 2000 iterations, tolerance 0.0001 and 30 non-improving iterations. Record termination and warnings. Use raw activity probabilities following the Stage-2 Platt calibration result.

For each seed train a logistic window classifier on fit-session pooled probabilities and observable features. Choose window thresholds on calibration labels at minimum recalls 0.95, 0.99 and 1.0. Include threshold zero.

Cross window thresholds with segment cuts 0, 0.1, 0.2 and 0.3. Suppress a segment when frame probability is below the cut, both target cosines are below 0.2, extracted embedding is available, and the contiguous negative run lasts at least 1 second. Protect 0.1 seconds at each negative-run edge. Output is a subset of wesep_verify. Whole-window rejection and an exact-zero waveform guard output an empty hypothesis. Unchanged signals share baseline transcriptions after asset checks. Changed signals receive fresh ASR with canonical batches.

Select one combination per seed using calibration ASR. Feasible candidates have conversation CER within 0.5 percentage points above baseline. Minimize conversation CER plus 0.05 times target-absent nonempty rate plus 0.01 times silence nonempty rate. Ties prefer less segment suppression and a lower window threshold. Fall back to the exact baseline if no candidate is feasible. Report every trial. Save selection and hashes before evaluation materialization.

## Evaluation and ablations

Evaluate three seeds on every internal-evaluation registration task. Report combined, window-only and segment-only routing, S/D/I, CER, nonempty controls, characters per minute, both speaker pairs and five session-bootstrap seeds. Score wrong registration against original and registered identities. Report convergence, seed spread and routing disagreement. Keep energy, duration and overlap-boundary diagnostics. Separate cached-feature CPU timing from fresh GPU end-to-end timing.

## Decision rule

The fixed local effectiveness screen requires convergence before the iteration cap without warnings, CER range at most 2 percentage points, mean CER improvement at least 1 percentage point, primary-seed improvement on both pairs, primary session-bootstrap upper bound below zero, at least 20 percent relative reduction in absent nonempty rate and no increase in silence false output. This guides the next experiment. Broader identities, a second extractor and validated acoustic references remain submission evidence gaps.

GPU rental is deferred. CPU fitting and sequential RTX 4060 Ti 8 GB inference cover this study. Prepare a manuscript evidence outline with measured findings regardless of the outcome.

## Reproduction

Run python -m scripts.target_benchmark.stage3 all in the existing WSL inference environment. Individual commands are train, materialize-calibration, infer-calibration, select, materialize-evaluation, infer-evaluation and report. Run timing and validation afterwards. Public outputs contain text-free metrics. Audio, embeddings, heads and transcripts stay local.

## Exploratory supplement recorded after the primary results

The learned seeds were stable and showed small CER changes. Add a deterministic component comparator that removes the frame-probability requirement and retains the frozen cosine bound 0.2, one-second negative-run duration, 100 ms protection and exact-zero guard. Thresholds are unchanged. Score 522 calibration and internal-evaluation registration tasks. Report the supplement separately from the primary seed screen. The paired bootstrap, exclusive-region retention and conditional probability diagnostics explain the component difference.

A separate 12-session paired runtime study compares the deterministic rule and exact-zero baseline. It disables cudnn benchmark and enables deterministic convolution selection. Keep this timing study separate from the original three-seed timing backend. Quality hypotheses remain frozen.

Cache replay now preserves every existing content-keyed ASR result. The comparison always shares the earlier main-study transcript for identical waveforms, independent of text quality. A regression test covers this correction. Earlier Stage-2 result artifacts remain unchanged.

Stage-3 manifest hashes normalize CRLF to LF for portable verification across Windows and Linux text checkouts. Local audio, model and feature hashes retain byte-level semantics.
