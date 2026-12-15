# O66 · Distill the deployed O59 policy

Proposed for review. No launch yet. The first run tests whether a smaller policy can meet a one-frame inference deadline on older consumer hardware and play competitively against its teacher at both deployed return settings. It cannot isolate the benefit of distillation over training a student on human labels.

## Fixed inputs

Use HAL base revision `eaa5d15a1cf7e77d4c228b104c3c4ef37358c1d6`. The references below specify behavior at this revision. Implement O66 separately using public HAL APIs. Freeze the implementation, resolved config, lockfile, image digest, data manifests and seeds before training.

| Input | Identity |
| --- | --- |
| Production teacher | O59 update 131072, 246,862,205 parameters, frozen in eval mode with gradients disabled |
| Local bundle | `runs/refactor-059/o59-capability-v2.hal` |
| Bundle SHA-256 | `0ff1daf80caa36a94a713c4ccba9223db8d7ba7c1379b5865bbc40b8a8c2f3ec` |
| Checkpoint SHA-256 | `52b5233ed506f59f514f7e90a6a6111206152db7413f451dc35be5c30d1e671b` |
| Bundled stats SHA-256 | `49b8299b93f6afdae28e876490065299959148e4389d12ac9190893ada39f775` |
| Player vocabulary SHA-256 | `c67c97c995ad033ea7f5b2223efce5b061394566439f091ff6e7aaa6a9d1cfd6` |
| Identity sidecar SHA-256 | `54ccf8a2497fe240313117297ca2ea31158e08db2cc53c67e7aa46853a8dac1c` |

Use all 44 `POLICY_WORLD_V8_SOURCES` from R2. These match the production bundle's source list. Use the O59 train/val split, schema checks and replay ring v2. Weight each source by its entry in `POLICY_WORLD_V8_TRAIN_REPLAYS` divided by 1,295,370. The six anonymized ranked sources contain 821,525 training replays and the 38 professional sources contain 473,845. Use the full sampling pool without filtering or resampling by character, identity or return. The fixed update budget does not guarantee a visit to every replay. Keep 8 windows per generation, minimum replay gap 200 batches, 24 workers and prefetch factor 4. Save ordered source index hashes. Fail on missing sources, schema, stats, vocabulary or artifact mismatch. Use identical normalized observations and action encoding for both networks.

## Student and supervision

Initialize from scratch with seed 0 and the O59 initialization rules. Use `hal.models.action_sequence.ActionSequenceConfig` defaults at the base revision with exactly these overrides.

```toml
d_model = 896
n_layers = 5
n_heads = 14
temporal_d_model = 896
temporal_layers = 4
temporal_heads = 14
temporal_ff_dim = 3584
group_head_dim = 896
```

The 102,206,077 parameters include the 512-wide value head. Keep 64 channels per head, history attention after decoder block one, both logit paths, 21,181 player entries, legacy65 and the 128-channel return embedding.

At horizon 8 with a forced prefix of 3, the decoder generates five actions serially. Four decoder layers give 20 block evaluations across those steps. At fixed width 896, moving two layers from the trunk to the decoder preserves nine total layers and increases decoder capacity. The decoder blocks contain 38,535,168 parameters. They run repeatedly, so the change may increase latency. Measure the complete inference path before training.

Each update uses 512 windows of 256 frames, one batch per step. Use the O59 sampler for 32 policy prefixes from the final 128 positions per window. Compute teacher targets online. Both networks see identical padding, prefixes, previous replay actions, within-frame groups, and conditioning. Teacher-force C-stick, main stick, triggers and buttons in that order. Apply the same trigger-dependent button mask before normalization.

Use O59 conditioning for every training window. Retain replay ego identities and naturally masked identities. Independently mask identity with probability 0.10 per window. Use the actual discounted next 60 frames at the sampled position with O59 reward, alignment, availability and gamma 0.99855. Independently mask available returns with probability 0.20 per context position. Share the resulting masks between networks. Use O59 RNG seeds `seed ^ 0x0501D` for identity, `seed ^ 0x059C0D` for return and `seed ^ 0x059A11` for prefix selection. Reserve fixed player and return overrides for gameplay evaluation.

## Loss

Use pure policy distillation at temperature 1. For each valid sampled prefix and offset, sum forward KL from teacher to student over the four conditional categorical distributions. Use FP32 log-softmax on legal classes only. Exclude masked classes from every product. Weight offsets 1, 2–6, 7–12, 16, 20, 24 and 28 by 0.50, 0.07 each, and 0.015 each from offset 7 onward. Divide the weighted sum by the valid sampled prefix count. No hard-label policy term, extra advantage weighting, feature matching or sampled rollouts.

Add weight 1 times mean squared student versus frozen teacher value error divided by 150 squared on valid eligible positions across the full 128-position suffix. Detach normalized student trunk features before the value head as in O59. This preserves the value display without changing policy gradients.

## Optimization and resources

- 32,768 updates, 16,777,216 windows, 2,147,483,648 suffix positions and 536,870,912 sampled policy prefixes before masks.
- Use O59 optimizer roles, matrix splits, initialization and decay exclusions. Muon peak 0.007, momentum 0.95. AdamW peak 0.000425 divided by sqrt(2), divided again by 7 for policy readouts and 4 for value readouts. Betas 0.95 and 0.975, epsilon 1e-12 times sqrt(2). Weight decay 0.0001 on eligible groups. Global gradient norm clip 1.
- Linear warmup from update 1 at 1/1024 of peak to peak at 1,024. Hold through 24,576. Decay linearly to 1/170 of peak at 32,768.
- One Modal B200, 32–48 CPUs, 128–384 GiB RAM, 2,048 GiB ephemeral disk. Torch 2.11.0, BF16 autocast, TF32 enabled, compiled trunk and decoder with reduce-overhead. Use the same GPU sequentially for training and Dolphin evaluation. No second GPU, automatic retries or deployment.
- Separate caps of 30 minutes for qualification, 8 hours for training including validation and 3 hours for gameplay. Maximum 11.5 B200-hours. Stop if a cap is reached. Report measured examples/s, peak memory and projected duration after qualification. Do not silently change batch size or shorten the schedule.

## Consumer hardware qualification

Before paid training, benchmark the proposed 896-wide 5+4 model against the 896-wide 7+2 timing control using initialized weights and identical recorded inputs. Use one stream, batch one, warm KV cache, the production inference process, fixed prefix 3, horizon 8 and replan interval 4. Alternate the order over three trials per model. Use 2,400 frames per trial and discard the first 300. Record hardware, power mode, precision, runtime versions, cold startup, peak VRAM, policy round-trip p50/p95/p99 and missed deadlines. Keep four decoder layers for training. Report the median trial p99 difference and stop for review if the 5+4 model misses the timing limits.

Use an RTX 3060 as the reference where available. Identify an actual older GPU and laptop for qualification. A desktop reference alone cannot qualify either target. The current HAL CUDA path expects BF16. Check support on each target and test any required alternative precision for policy parity before timing. No laptop or older GPU has been qualified yet.

Repeat with trained weights and Dolphin running on the same device. Require policy round-trip p95 ≤12 ms and p99 <16.67 ms in each trial. Include controller submission in a separate end-to-end measurement. Require sustained mean at least 59.9 emulator FPS during a 30-minute match/rematch soak and report late submissions, thermal throttling and frame pacing. Record results per device. A B200 training or gameplay result cannot establish client performance.

## Checks and recording

Before paid work, test teacher bundle parity, causal conditioning, masked KL against a direct reference, zero self-KL, frozen teacher, detached value gradients, exact parameter count and training/live parity. Run repository checks. On the B200 use real data for 64 updates, save at 32, compare the next batch and optimizer update after restore with uninterrupted execution, and check finite losses and gradients. Reset to seed 0 for training. Stop on failure.

Log W&B metrics every 25 steps. Save versioned checkpoints to a new R2 run prefix every 2,048 updates and at completion, including model, optimizer, scheduler, loader cursor, sampler, masks, calibration, all RNG states and teacher identity. Drain prefetch before saving. Record artifact hashes, environment, GPU, source SHA and resolved config. Never overwrite the teacher.

Every 4,096 updates use the same 2,048 validation windows, batch 128, seed 0. Use replay identities and returns with the same masking rules as training and fixed draws across checkpoints. Report KL by action group and offset, KL for deployed offsets 4–7, replay NLL, value RMSE and invalid probability mass. Use these metrics for diagnosis only.

## Gameplay decision

Evaluate the final student directly against the frozen production teacher. No checkpoint sweep. Both play Fox as IBDW#0 at temperature 1 with the same desired return per game. Use 2 frames of network delay plus 1 inference frame, fixed prefix 3, horizon 8 and replan interval 4. Play four stocks, eight minutes, no items. Score a timeout by stocks then lower percent, with an exact tie worth half a win. Log all failures and require complete pairs.

Use both returns 20 and 120, all six stages in HAL policy order, 16 seed pairs per stage per return, two games per pair with ports reversed. This gives 384 games. For zero-based return, stage and pair indices r, s, i, set k = 96r + 16s + i. Use seed 120647 + 2k for the student and the next seed for the teacher, keeping seeds with models across the port swap. Use the same starting setup within each pair. Cap concurrency at 32 games.

Report score, stock differential and frame latency p50/p95/p99 by return and pooled. Compute 95% percentile intervals from 10,000 paired bootstrap resamples within stage and return, seed 0. Target at least 45% observed score at each return. Treat this as a pilot threshold. A Fox mirror cannot establish parity against the full roster. No automatic promotion or further training.
