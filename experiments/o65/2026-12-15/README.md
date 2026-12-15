# O65 sync15 · 15 December 2026

**The penalty reduced Marth loop time in MSL self-play.** Against Phillip,
Marth looped more than the endpoint control. Across four characters the
penalty scored six more wins than the starting policy and ten more than
the endpoint control.

## Ledge penalty from U3072 to U3584

Both arms trained for 512 updates from the same state. The penalty transferred
0.6 reward units (0.005 stocks) to the opponent on a player's fourth or later
ledge catch in frames [t−240, t]. Only the charged catch required a vulnerable
opponent toward center on the preceding frame. Catch history started empty at
transfer, persisted across checkpoints and cleared on reset or any change in
stocks or percent.

Both arms used seed 165, two B200s, the same 193M BC reference, raw ranked
sampler, actor-only KL, damage weight 0.1 and 30 s discount half-life.
The control continued through U3072. A simulator failure after U3378 forced
a restart from U3360. We exclude the 18 discarded updates. Both arms reached
28,416 actor optimizer steps. Across all training matchups the control had
272 timeouts in 11,794 resets and the penalty had 179 in 12,531. Only the
penalty recorded charged catches (164,481 across both sides).

### Primary outcome · Marth in MSL

Loop time is the fraction of active frames covered by at least one 30 s
window with no stock or percent change and at least ten entries into edge
catch (action 252) by one player. Count overlapping windows once. MSL counts
either player. Dolphin counts only O65. This measure differs from the
four-catch training rule.

| Opponent | Update | Arm | Loop time | Games with loops / 48 | Timeouts / 48 |
| --- | ---: | --- | ---: | ---: | ---: |
| Self | 3072 | Start | 71.25% | 47 | 37 |
| Self | 3328 | Control | 47.78% | 46 | 13 |
| Self | 3328 | Penalty | 48.26% | 40 | 22 |
| Self | 3584 | Control | 55.17% | 46 | 24 |
| Self | 3584 | Penalty | 43.82% | 43 | 14 |
| Frozen U1536 | 3584 | Control | 73.93% | 46 | 38 |
| Frozen U1536 | 3584 | Penalty | 40.88% | 32 | 11 |

At the prespecified U3584 endpoint, loop time fell **11.35 percentage points**
relative to control [−16.13, −6.39]. Loops persisted in 43/48 games.
Against U1536 the difference was −33.05 points [−40.86, −26.21], yet net
stocks slipped from +25 to +21. Loops covered all 30 s periods of unchanged
stocks and percent in the four endpoint panels. U3328 was an interim check.

### Matched games against Phillip GM-v1

Each policy played 40 same-character games on Final Destination. All six
limits occurred with O65 ahead on stocks as Marth. Scored wins include them.

| Policy | KO W–L | Limits | Scored | Stocks taken–lost | Marth loop time | Marth games with loops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U3072 start | 12–24 | 4 | 16/40 | 112–131 | 59.61% | 7/8 |
| U3584 control | 11–28 | 1 | 12/40 | 104–143 | 24.30% | 4/8 |
| U3584 penalty | 21–18 | 1 | 22/40 | 124–132 | 28.85% | 7/8 |

* **Against the control**, the penalty gained 25 percentage points in
  scored wins [+7.5, +45]. Marth loop time rose 4.55 points [−12.88, +30.07].
  On offstage exits after a hit, O65 reached the ledge or landed before
  death in 203/291 cases versus 193/308. The situations differed by policy.
* **Against the start**, the penalty gained 15 points [−5, +40] in a
  retrospective comparison. Sheik gained four wins (1 to 5 of 8), Falco
  and Marth gained one each, and Fox stayed at 5/16. The control lost four
  wins. Both arms reduced Marth loop time from the start.

The start combines 16 archived Fox games with 24 games collected later on
RTX PRO 6000s. The archived Fox games and both endpoints used an RTX 3060.
One training seed, different restart points and uncontrolled Dolphin RNG
limit claims about lasting improvement.

## Separate U3712 ranked benchmark

The unpenalized `sync15-resume8192-1` actor decoded four actions at delay
18 with replan input 4 throughout. R4 executed all four. R1 executed the
first and decoded again next frame. Neither training nor opponent settings
changed. Each row uses the same 48 matchup draws with both port assignments.

| Opponent | O65 | KO W–L | Limits | Scored | Stocks taken–lost | Net/game | Loop time | FPS per container |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phillip GM-v1 | R4 | 36–56 | 4 | 37/96 | 278–326 | −0.500 | 13.74% | 301 |
| Phillip GM-v1 | R1 | 41–53 | 2 | 41/96 | 286–311 | −0.260 | 12.15% | 224 |
| Production O59 | R4 | 59–37 | 0 | 59/96 | 325–271 | +0.562 | 2.14% | 375 |
| Production O59 | R1 | 65–31 | 0 | 65/96 | 336–246 | +0.938 | 1.83% | 276 |

| R1 minus R4 | Scored win rate, percentage points | Net stocks/game |
| --- | ---: | ---: |
| Phillip | +4.17 [−4.17, +13.54] | +0.240 [−0.104, +0.562] |
| O59 | +6.25 [−5.21, +17.71] | +0.375 [−0.052, +0.812] |

All four intervals include zero. R1 reduced aggregate throughput by about
26% on eight-lane RTX PRO 6000 batches. Against opposing Fox, O65 scored
3 then 4 of 24 against Phillip and 8 then 7 against O59. This benchmark
cannot estimate the effect of the ledge penalty on the ranked roster.

## Reproduction and evidence

[Provenance](provenance.json) records the launch command, resolved training
options, environment, commits and SHA-256 digests. Paths below are relative
to `runs/sync15/`. Raw artifacts and run scripts are external to this record.

* **U3584 penalty actor** is at
  `ledge/penalty/u3584/6dd71e3aab3266bdccd1a32397a1ac9b164b2e997197432f0783c9514e765e09.actor.pt`.
  Both rank manifests reference this file. Loading it on CPU with
  `hal.eval.self_play_checkpoint.load_evaluation_checkpoint` gave policy SHA-256
  `926413a6480c233d410272e1c4436161ebb99cba617913f72f2da142cffba712`,
  matching both MSL and both Dolphin manifests. The launch field `actor`
  identifies the BC reference. Both ranks set `train.ledge_penalty` to 0.6.
* **Full resume** requires the group index and both ranks' shards. The
  recorded Modal volume is `hal-o65-profile`, mounted at `/o65-results`.
  Use `sync15-retry4096/update-00003072.json` for the split and
  `sync15-ledge3584/update-00003584.json` for the endpoint.
  The isolated treatment source is `ledge/source` at `39188aba` with
  `ledge/treatment.patch` relative to `f3419adc`. The launch used
  `runs/dec13/bc-results/u24576-rl.pt` from the repo root and `ranked.json`.
* **All games** used four stocks. O65 used player 0, λ 0.1, percentile 0.5
  and delay 18. MSL capped play at frame 28,800. Dolphin capped observations
  at 28,800 including countdown. W/L are stock finishes and T is a limit.
  Dolphin awards one point for a win and breaks limits by stocks, then
  lower percent, then half a point. Phillip used Master Player at delay 21.
* [MSL](msl.csv) gives one row per `field0/<game>.npz` in
  `ledge/{control,penalty}/u<update>/{marth<update>,cross3584v1536}/`.
  Start uses `control`. Run `eval/marth_play.py` with arguments
  `OUT ACTOR ACTOR 18,18 0.5 0.5 0.1 0.1 92701`. For `eval/cross_play.py`,
  replace the second actor with U1536. Use stages 25, 24, 6, 26 in order,
  seeds 92701–92706 and both ports. See `ledge/score_panel.py`.
* [Phillip](phillip.csv) combines `ledge/baseline/phillip.json` and both
  endpoint `phillip.json` files. Match by character, seed and O65 port.
  Use Fox seeds 81501–81508 (four lanes) and seeds 72201–72204 shared by
  Falco, Marth and Sheik (eight lanes). See `ledge/parent_score.py` and
  `ledge/three-panels.json`.
* [Ranked](ranked.csv) combines `gm.json` and `o59.json` under `bench/`
  (R4) and `bench/r1/` (R1). `bench/roster_plan.py` sampled raw matchup
  counts systematically with seed 12153712 and eight draws per stage.
  Swap policies within each pair, keeping characters on their ports and
  seeds with their policies. O59 U131072 used 2+2 timing, prefix 4, R4,
  horizon 8, IBDW#0 and return 120. Use `retry1/o59-07` for the failed
  R1 startup. Six Phillip replays lacked 4–11 final frames. Traces showed
  unchanged stocks and percent there. Loop time uses saved frames only.

For each panel divide total loop frames by total active frames from frame
zero. Brackets are descriptive 95% percentile intervals from 20,000 paired
bootstrap draws with replacement. Use NumPy `default_rng(165)` separately
for MSL (six seeds across stages and ports) and Phillip (four shared
non-Fox groups, then eight Fox pairs). The retrospective interval applies
the same draws to the start. For ranked, use `default_rng(12153712)` and
48 port pairs. These intervals omit training variation.
