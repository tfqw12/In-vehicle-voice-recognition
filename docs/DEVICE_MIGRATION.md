# Continuing on another device

## Two recovery sources

GitHub carries the reviewed code, configurations, tests, documentation and anonymized aggregate or task-level metrics. A separate private device-migration snapshot preserves local recordings, corpus excerpts, source labels, model weights, routed waveforms, feature and decode caches, exploratory scripts, exported inference models and the working manuscript.

Keep the migration folder intact, including every ZIP volume, its manifest, the recovery scripts, environment reports and Git bundle. Each ZIP is independently extractable. All volumes use the same destination parent and reconstruct `asr_interview/` beneath it. The private folder includes personal speech and research material, so use a private transfer destination.

## Verification and restoration

The supplied recovery script uses Python's standard library. Run it from the migration folder to check volume hashes and individual file hashes. The extraction mode validates paths and refuses to overwrite differing files. Existing identical files are verified and kept. A full recovery preserves the project Git metadata and working-tree bytes. An additional bundle preserves the committed history independently.

Verify the restored files before editing them. Then inspect `git status`, recreate the Python environment and run the CPU tests in `README.md`. Reconfigure GitHub credentials on the new device. The private snapshot excludes SSH private keys and access-token stores.

## Environment and hardware

Virtual environments are rebuilt on the destination. Their absolute interpreter paths and native libraries depend on the original operating system. The migration environment folder records the Windows environment, both WSL environments, installed package versions, dependency checks, CUDA driver information and tool locations. These records describe the captured installation. The benchmark requirements and setup script provide the starting point for a clean installation.

The WSL benchmark environment passed its captured dependency check. The older Windows and WSL deployment environments contain documented dependency conflicts. Keep benchmark and deployment dependencies in separate environments and check each before using it. TensorRT engine files retain the original deployment artifacts. Rebuild engines for the destination GPU and runtime, then repeat output-equivalence and performance checks.

Frozen task and cache manifests may contain original relative separators or absolute source paths. Inspect the migration path report before rerunning experiments. Preserve frozen originals and their hashes. Place newly generated runs in separate directories when paths or environments change.

## Manuscript handoff

The snapshot retains both editable manuscript files and historical PDFs. Source modifications extend beyond the latest compiled PDF. The handoff notes identify the outstanding compilation issue, short-speech table generation and reference checks. Continue from those notes before treating a PDF as the current submission candidate.

The migration procedure preserves the original project. Source cleanup follows successful restoration, hash verification, environment setup and a representative experiment on the destination. Keep another verified backup of the private research inputs through that check.
