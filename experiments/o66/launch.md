# O66 launch on December 13, 2026

The treatment is the 102,206,077-parameter 5+4 student trained from seed 0 with online forward KL and detached value regression. The control for gameplay is the frozen O59 deployment. Both policies use the same decoder inputs in training. See [the protocol](plan.md) for the corpus, masks, architecture, optimization and match schedule. There is no human-label student arm.

## Launch record

- [Modal app](https://modal.com/apps/eric-yue-gu/main/ap-ptB1zCzaqzjKwuiWAozsFk), call `fc-01M9RC4MHNCE8ZQM33ZC9N0STQ`, container `ta-01M9RC4MSYTBS3KPXMG9TGRDMR`.
- Submitted 18:55:13 UTC. The container started at 18:55:21 UTC. The launcher started the training command at 18:55:36 UTC.
- Clean local source snapshot `7ed96104c2b5ff48efcbf920ac133a942ad1de82` under `outputs/o66/source`. This snapshot excludes unrelated edits. Modal image `im-FxyQmcWogmuuWZhjnL5KKi`.
- One B200. No automatic retry or resume. The program sets a 30-minute qualification timer and an eight-hour training timer. The outer job timeout is nine hours. The launcher's generic evaluator is unused.
- R2 prefix `s3://hal/runs/o66-261213-5x4-7ed96104/`. Qualification weights are local to the container and excluded from gameplay.
- Use deterministic kernels and `CUBLAS_WORKSPACE_CONFIG=:4096:8` to compare the next optimizer update byte for byte after restore.

```sh
uv run scripts/launch_modal.py --app-name hal-o66-5x4-7ed96104 \
  --gpu B200 --timeout-hours 9 --max-retries 0 --no-auto-resume \
  --no-gpu-memory-snapshot -- uv run python -u experiments/066_distillation.py o66-261213-5x4-7ed96104
```

## Local inference timing

The single-stream trials used the same 2,400 replay frames on a desktop RTX 3060 at a 170 W power limit. Discard the first 300 frames per trial. Use CUDA BF16 with the KV cache, H8, fixed prefix 3 and a four-frame replan interval. The following numbers include request and response transport through the inference process. They exclude Dolphin and controller submission. The initialized networks have no gameplay score. Other local checks overlapped the later trials, so treat the timing difference as preliminary.

| Trunk + decoder | Trial | p50 ms | p95 ms | p99 ms | Requests over 16.67 ms |
|---|---|---:|---:|---:|---:|
| 5 + 4 | a | 5.446 | 5.664 | 5.785 | 0 |
| 7 + 2 | a | 4.449 | 5.226 | 5.602 | 0 |
| 7 + 2 | b | 4.532 | 5.028 | 5.230 | 0 |
| 5 + 4 | b | 5.458 | 5.831 | 6.125 | 0 |
| 5 + 4 | c | 5.414 | 6.462 | 7.909 | 0 |
| 7 + 2 | c | 6.938 | 11.126 | 13.132 | 0 |

Replay SHA-256 `757f86171f29510715c1dff43463c42e9d885f960e858fad1e1c3c97ec86b83e`. Raw samples are in `outputs/o66/<trunk count><trial>/results.json`.

## Storage correction and second submission

The first function failed before the replay loader started. Free disk was 2,044.1 GiB and the loader required 2,044.8 GiB. No optimizer update or training artifact resulted. The next submission stages the bundle in temporary shared memory, releases it after loading, and uses on-demand shard reads during qualification. Training still uses the O59 background materializer. The reserve, data order, batch size, losses and model are unchanged.

- [Replacement Modal app](https://modal.com/apps/eric-yue-gu/main/ap-jPjlpvSTjAib5a0DmF4GIK). The call is `fc-01M9RCDC00MN73J3NQMKRESVYY` in container `ta-01M9RCDC5SN0WT13HX6E5DSDYR`. Its launch ID is `d51ef8c76d884ca28168cdd0b4a7c7a3`.
- Git `8b1c77f3b58a686e8f6419156eb610e46d13e46f`. Modal image `im-FW8lZhRBwQ0b2DWmh7F2C6`. The two launch commands differ only in the Git suffix in the app and run names. The replacement run name is `o66-261213-5x4-8b1c77f3`.
- The replacement qualification timer is 26 minutes. The command started at 19:00:15 UTC. The loader passed its disk check and began worker startup at 19:00:58 UTC.

## Interim evaluation

Use the first published update, 2,048, for a separate 24-game interim test on the local RTX 3060. Use one port-swapped pair per stage at each return. Use the planned model seed as the sampling stream ID under a common RNG base seed of zero. This keeps both streams with their respective models when ports swap. Dolphin supplies its own initial RNG state, recorded per game. Preserve replay hashes. The 180-frame two-worker smoke test with initialized student weights passed. It does not count toward match scores. One pair per cell cannot estimate variability within a cell. Reserve stratified bootstrap intervals for larger samples. Never select a checkpoint with this interim test.

## Qualification results

The real-data qualification completed 64 updates. Update 33 after restoring the snapshot at 32 reproduced both digests from uninterrupted training.

| Check | SHA-256 |
|---|---|
| Next batch including masks and sampled prefix positions | `e602739af9f88dd0d7663532f39a506b21331be0fd0a37056caa74afb3bb0ed5` |
| Model, optimizer and scheduler after update 33 | `63f9304a1de94d79e6dda6a16c80480471fc7a0d77c5b4b8a3c9d36a1cd21051` |

[W&B run 9ypaplav](https://wandb.ai/ericyuegu/hal/runs/9ypaplav) started after this comparison. The validation cache filled in 30 seconds. All 7,191 training shards were present after the remaining 6,430 downloaded in 709.9 seconds. Training restarted from seed zero and reproduced the qualification losses through step 64. Training throughput near update 75 was about 382 windows/s. At that rate 32,768 updates alone take about 12.2 hours. The eight-hour training timer includes data preparation. It will stop the run before the full schedule at this rate. The 384-game final evaluation requires the completed student.

The six-stage evaluator passed a 180-frame smoke with initialized weights, after relocating temporary files to workspace storage. Use this command from the repository root for the interim test, with a fresh output path on repeat runs.

```sh
xvfb-run -a uv run --env-file .env python -u experiments/o66/evaluate.py \
  outputs/o66/step2048 --parallel 6 --pairs 1 \
  --run o66-261213-5x4-8b1c77f3 --update 2048
```

## Local checks

| Command | Result |
|---|---|
| `uv run ruff format --check .` | One unrelated file needs formatting, `notebooks/o65_delay_kl.py`. All O66 files passed. |
| `uv run ruff check .` | Passed |
| `uv run ty check --python-version 3.14 --error-on-warning hal experiments/059_muon_action_sequence.py scripts` | Passed |
| `uv run ty check --python-version 3.14 --error-on-warning experiments/066_distillation.py experiments/o66/evaluate.py` | Passed |
| `uv run pytest -q tests/experiments/test_o66_evaluate.py tests/experiments/test_066_distillation.py` | Five passed after fixing the initial experiment import error |
| `uv run pytest -q -m "not integration" -rs --basetemp=outputs/o66/tests2` | 2,856 passed, 16 skipped, 88 deselected and 29 warnings. The first attempt ended during local temporary storage exhaustion with a closed-file error. |
| `HAL_REQUIRE_INTEGRATION=1 uv run pytest -q tests/test_roundtrip.py tests/test_session_cleanup.py -m integration -rs` | Eight passed, six deselected and seven fork deprecation warnings |

The skipped cases were two opt-in production GPU netplay checks, one opt-in O65 fixed GPU layout check, six O65 proxy checkpoint cases, one O65 dense checkpoint case and six tests requiring the local v7 subset. The first two-worker Dolphin smoke failed with a temporary storage quota error. Two-worker and six-worker runs passed with the workspace compiler cache.

## Follow-up at update 2,048

The first 24 matches finished with a single win. A separate replication was scheduled before seeing its outcomes, using pair indices 1–3, with no change to the checkpoint, ports, stages or return settings. Each block of 24 contains every stage and return in both port assignments. Include only complete blocks in interim reports. This replication was added after inspecting initial results and remains exploratory.

```sh
xvfb-run -a uv run --env-file .env python -u experiments/o66/evaluate.py \
  outputs/o66/replication --parallel 6 --pairs 3 --first-pair 1 \
  --run o66-261213-5x4-8b1c77f3 --update 2048 \
  --local-student outputs/o66/step2048/student.pt
```

All six focused tests passed after adding a disjoint schedule test. The local student file was checked again against R2 metadata. No additional Modal GPU was used. Batch timings in the raw summaries cover both policies across up to six parallel games. They cannot establish single-stream laptop latency.
