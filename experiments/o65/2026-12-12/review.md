# Code review and checks

Scope was bb2dbec8 through a1644131 and the paths involved in training, publication, resume and evaluation. Neon changed behavior as well as module boundaries. In particular, evaluation precision, double-KO scoring and opponent timing changed. The old-actor measurement control in [local.csv](local.csv) shows why exact historical win counts are a poor acceptance test.

## Defects fixed in the working tree

1. **A background checkpoint failure could disappear.** `CheckpointPublisher.check` used two calls to `done()` per future. A failure between those calls could leave the future in neither list. The publisher now inspects each future once, retains pending work and reports the first failure on check or wait. The focused test forces that transition.
2. **The refactor weakened a critic regression test.** The test changed a constant in the CLI after the trainer had imported its own copy. It effectively compared the same batch path twice. The trainer now takes an explicit chunk bound. The test compares full fitting with three-row chunks for both critics. The default remains 16,384.
3. **Cache handoff checked only trunk precision.** Mixed history precision could silently round decoder state on block restart. The guard now checks the history buffers too. The studied runs used matching buffers.
4. **O63 architecture validation had two problems.** The v5 reader accepted missing fields and rejected the actual dense offset sequence. It now checks the complete stored architecture and recognizes the two supported layouts with their respective queue lengths and delay ranges. Both real inputs passed. This matters for the long-delay comparisons.
5. **A simultaneous last-stock KO could abort an entire Dolphin grid.** In the first A672 attempt the prior game ended at frame 7360 with both stocks at zero. Dolphin immediately started a countdown at −123 and opened a second replay. The single-game worker stops on this transition. Both evaluation paths accept the original of two files only after checking the double KO, frame IDs, random seeds and stock histories. The captured first replay has 7,484 frames and a GAME end record. The partial second file fails parsing alone. I checked the first against the capture and reran the whole grid. The repeat did not contain another double KO. Restart mode is unchanged.

The new experimental controls expose the Fox matchup, delay, fixed KL coefficient and percentile, frozen-reference lanes and the O62 conversion. The sampler keeps a fixed coefficient through warmup. I removed unused CLI reexports while retaining the test-facing interface used elsewhere. One-off treatment matrices live in the recorded source snapshots. I did not change the game's reward or train on style measurements.

## Validation in the primary checkout

| Command | Result |
| --- | --- |
| `uv run ruff format --check .` | Failed on the pre-existing untracked notebook `notebooks/o65_delay_kl.py`. Left it alone. |
| `uv run ruff format --check . --exclude notebooks/o65_delay_kl.py` | 417 files passed. |
| `uv run ruff check .` | Passed. |
| `uv run ty check --python-version 3.14 --error-on-warning hal experiments/059_muon_action_sequence.py scripts` | Passed. |
| `uv run pytest -q -m "not integration"` | 2,858 passed, 9 skipped, 88 deselected, 28 warnings. |
| `HAL_REQUIRE_INTEGRATION=1 uv run pytest -q tests/test_roundtrip.py tests/test_session_cleanup.py -m integration` | 8 passed, 6 deselected, 7 warnings. |
| `HAL_O65_FIXED_GPU=1 uv run pytest -q tests/test_o65_fixed_layout.py -k short_gpu` | 1 passed, 14 deselected, 15 warnings. |

The nine skips comprise two production netplay hardware checks, the separate GPU test and six v7 subset checks for which the local data was unavailable. The type target follows AGENTS.md and does not cover all O65 research code. Exact export of O62 XY from the pinned source reproduced bb448d67 byte for byte. The FP32 decoder test compares sampled actions and distributions at both delays. A separate BF16 test checks invariance to conditioning. Mixing FP32 and BF16 did change sampled actions in an initial parity check.

## Operational exceptions

* D plain18 reached the call deadline after update 552, with 544 published. Its 512 actor was already durable. W&B initially showed it running and later marked it crashed. Deadlines for later calls account for the slower long-delay model.
* The first two G calls against Fox1 attempted to store frozen critic features of a different width. Neither reached a PPO step. The H snapshot skips unused opponent feature storage and preserves the learner rows, action distributions and value outputs. Tests covered the write boundary and restore through the next batch and update. G's O62 controls ran unchanged.
* The local evaluation driver initially lacked a multiprocessing entry guard. It failed before the first Dolphin games. The corrected evaluation ran from the start. The A672 abort above was a separate incident. No partial grid is treated as a completed result.
* Detached Modal clients sometimes timed out waiting for the final log stream. Check call outcomes, manifests and W&B individually. The study used separate reservation ledgers. Training estimates use the launcher rate times elapsed seconds plus 360 seconds, capped at the reservation. Game estimates apply the GPU, four CPU and 24 GiB rate to an entire app lifetime per call. They include idle time and can overestimate compute. Storage, transfer and image charges are outside the estimate.
