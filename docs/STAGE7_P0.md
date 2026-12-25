# Stage 7 P0 independent-session protocol

## Purpose

Stage 7 expands the target-speaker benchmark to the official AISHELL-5 Eval1 archive and reserves Eval2 for the final locked validation. The release contains metadata-only inventory and aggregate metrics. Audio, TextGrid, reference text, ASR hypotheses, embeddings, model weights and caches remain local.

## Frozen registration protocol

- Read the first 90 seconds of each session only for registration.
- Use non-empty target labels from the near-field TextGrid.
- Require each source registration segment to be at least 0.5 seconds.
- Exclude a segment when annotated competing speech intersects its 100 ms padded interval.
- Concatenate eligible segments until 1 second is reached.
- Mark a speaker unavailable when the cumulative eligible solo duration is below 1 second.
- Start assessment after the 90-second reserve.
- Keep complete annotation windows only and record truncation exclusions.
- Use the same protocol for Eval1 and Eval2.

## Eval1 result

The official Eval1 archive has 18 sessions and six speaker IDs. All six are disjoint from the retained Dev target IDs. Four sessions contain at least one unavailable registration speaker under the frozen protocol. The independent confirmation set therefore contains 14 sessions, 224 target-present conversation tasks and 54 target-absent tasks. Each task has same-session and wrong-speaker registration conditions.

The 0.1-second target-activity gate was selected from the existing Dev calibration output before Eval1 decoding. On Eval1, standard raw fallback produced 76.25% CER on target-present same-registration tasks. The gate reduced target-absent nonempty output from 37.04% to 20.37% for same-session registration and from 51.85% to 31.48% for wrong registration. Target-present CER increased to 78.19%.

## Eval2 status

The official Eval2 archive is downloaded and hashed. Its inventory is written to `results/public/target_speaker_v1/stage7/eval2_inventory.json`. No Eval2 audio has been prepared or decoded. Thresholds and method decisions must remain frozen after Eval1 review before running the final validation.

## Local commands

Use the project virtual environment. On Windows, map the Chinese workspace path to a temporary drive before invoking TorchScript-based VAD or WeSep.

```powershell
subst X: '<repo-path>'
Set-Location X:
.\.venv\Scripts\python.exe scripts/target_benchmark/stage7_inventory.py `
  --archive data/official_archives/Eval1.tar.gz `
  --name eval1 `
  --output results/public/target_speaker_v1/stage7/eval1_inventory.json
.\.venv\Scripts\python.exe scripts/target_benchmark/stage7_prepare.py `
  --archive data/official_archives/Eval1.tar.gz `
  --split Eval1 `
  --inventory results/public/target_speaker_v1/stage7/eval1_inventory.json
.\.venv\Scripts\python.exe scripts/target_benchmark/stage7_benchmark.py --split Eval1
```

The same inventory command can be used for Eval2. Run `stage7_prepare.py --split Eval2` and `stage7_benchmark.py --split Eval2` only after the Eval1 protocol and threshold review is complete.

