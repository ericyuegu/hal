# O65 U8192 against Phillip GM-v1 · 16 December 2026

**Replanning every frame gained 8.42 percentage points on the five most
frequent ranked matchups** (95% interval +6.03 to +10.85). The smaller
ranked sample was inconclusive. The two samples answer different questions.
The larger one gives each character assignment equal weight.

See the [training handoff](handoff.md) for the recipe, checkpoints and
simulator results. [Provenance](provenance.json) records the launch,
per-rank settings, source revisions, artifact hashes and evaluation timing.

## What changed

We took the final 193M actor from the run without a ledge penalty. HAL
observed an 18-frame delay and decoded four actions with the replan input
fixed at four. R4 executed all four. R1 executed the first action and
replanned on the next frame. Both used player ID 0, percentile 0.5,
lambda 0.1 and temperature 1. Phillip used GM-v1 at delay 21 with the
Master Player identity.

We matched policy seeds, stages, characters, ports, lanes and software.
Dolphin's game RNG was uncontrolled. Replanning also changes the sequence
of policy samples. Each row below counts four-stock games, including
frame limits scored by remaining stocks then lower percent. No exact ties
occurred.

| Sample | HAL | Score | Rate | KO W–L | Limits | Stocks taken–lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Top five | U3584 R4 | 659/2304 | 28.6% | 652–1604 | 48 | 6121–8159 |
| Top five | U8192 R4 | 627/2304 | 27.2% | 619–1663 | 22 | 6048–8203 |
| Top five | U8192 R1 | 821/2304 | 35.6% | 803–1468 | 33 | 6579–7932 |
| Ranked | U3584 R4 | 38/96 | 39.6% | 38–58 | 0 | 273–328 |
| Ranked | U8192 R4 | 37/96 | 38.5% | 37–54 | 5 | 264–309 |
| Ranked | U8192 R1 | 34/96 | 35.4% | 34–59 | 3 | 275–312 |

The U3584 reference is the Mac v1.5.2 actor on these schedules. It branched
at U3072 with a ledge penalty. At R4 the U8192 difference on the top five
was −1.39 points [−3.82, +0.95]. This comparison changes both reward and
training duration. See the [matched U3584 branches](../2026-12-15/README.md)
for the earlier penalty experiment.

## Top five matchups

[focus.csv](focus.csv) has 288 games per assignment per setting, with 24
starts on each of six stages for each HAL port. Seed = 15358421 + game.
HAL comes first. A plus sign pools both assignments equally. Changes and
flips compare U8192 R1 with U8192 R4. Flips count losses turned into wins
and wins turned into losses.

| HAL vs Phillip | U3584 R4 | U8192 R4 | U8192 R1 | Change in pp [95% CI] | Net/game change [95% CI] | Flips W / L | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FOX vs FALCO | 30.6% | 29.9% | 42.7% | +12.8 [+5.2, +20.5] | +0.517 [+0.260, +0.774] | 85 / 48 | 0.01525 |
| FALCO vs FOX | 12.8% | 12.5% | 22.6% | +10.1 [+4.2, +15.6] | +0.566 [+0.330, +0.802] | 54 / 25 | 0.01466 |
| FOX vs MARTH | 56.9% | 54.9% | 66.0% | +11.1 [+2.8, +19.4] | +0.288 [+0.000, +0.576] | 92 / 60 | 0.06416 |
| MARTH vs FOX | 3.8% | 6.9% | 11.5% | +4.5 [+0.0, +9.0] | +0.326 [+0.104, +0.545] | 30 / 17 | 0.2368 |
| FOX vs FOX | 18.1% | 12.5% | 17.7% | +5.2 [-0.7, +10.8] | +0.240 [+0.010, +0.472] | 45 / 30 | 0.2368 |
| FALCO vs MARTH | 48.3% | 38.2% | 43.1% | +4.9 [-2.8, +12.2] | +0.104 [-0.149, +0.354] | 70 / 56 | 0.2467 |
| MARTH vs FALCO | 25.3% | 37.5% | 47.9% | +10.4 [+2.8, +18.1] | +0.368 [+0.080, +0.653] | 80 / 50 | 0.06416 |
| FALCO vs FALCO | 33.0% | 25.3% | 33.7% | +8.3 [+1.0, +15.6] | +0.375 [+0.108, +0.642] | 73 / 49 | 0.1475 |
| FOX + FALCO | 21.7% | 21.2% | 32.6% | +11.5 [+6.6, +16.3] | +0.542 [+0.368, +0.714] | 139 / 73 | 7.524e-05 |
| FOX + MARTH | 30.4% | 30.9% | 38.7% | +7.8 [+3.1, +12.5] | +0.307 [+0.130, +0.484] | 122 / 77 | 0.01525 |
| FALCO + MARTH | 36.8% | 37.8% | 45.5% | +7.6 [+2.3, +13.0] | +0.236 [+0.045, +0.424] | 150 / 106 | 0.04957 |

| HAL vs Phillip | U3584 R4 | U8192 R4 | U8192 R1 | Change in pp [95% CI] | Net/game change [95% CI] | Flips W / L | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FOX vs FALCO | 30.6% | 29.9% | 42.7% | -0.7 [-8.0, +6.6] | -0.059 [-0.312, +0.198] | 56 / 58 | 1 |
| FALCO vs FOX | 12.8% | 12.5% | 22.6% | -0.3 [-5.6, +4.9] | -0.028 [-0.264, +0.205] | 30 / 31 | 1 |
| FOX vs MARTH | 56.9% | 54.9% | 66.0% | -2.1 [-10.1, +5.9] | -0.007 [-0.278, +0.257] | 66 / 72 | 1 |
| MARTH vs FOX | 3.8% | 6.9% | 11.5% | +3.1 [-0.3, +6.9] | +0.076 [-0.111, +0.264] | 20 / 11 | 1 |
| FOX vs FOX | 18.1% | 12.5% | 17.7% | -5.6 [-11.1, +0.0] | -0.128 [-0.361, +0.101] | 27 / 43 | 0.5779 |
| FALCO vs MARTH | 48.3% | 38.2% | 43.1% | -10.1 [-18.1, -1.7] | -0.326 [-0.576, -0.069] | 63 / 92 | 0.242 |
| MARTH vs FALCO | 25.3% | 37.5% | 47.9% | +12.2 [+4.5, +19.8] | +0.399 [+0.122, +0.674] | 84 / 49 | 0.03354 |
| FALCO vs FALCO | 33.0% | 25.3% | 33.7% | -7.6 [-14.9, -0.3] | -0.333 [-0.594, -0.073] | 52 / 74 | 0.5484 |
| FOX + FALCO | 21.7% | 21.2% | 32.6% | -0.5 [-5.0, +4.0] | -0.043 [-0.214, +0.130] | 86 / 89 | 1 |
| FOX + MARTH | 30.4% | 30.9% | 38.7% | +0.5 [-3.8, +4.9] | +0.035 [-0.127, +0.196] | 86 / 83 | 1 |
| FALCO + MARTH | 36.8% | 37.8% | 45.5% | +1.0 [-4.5, +6.6] | +0.036 [-0.153, +0.224] | 147 / 141 | 1 |

R1 gained 529 wins and lost 335. Net stocks per game rose by 0.348
[+0.260, +0.437]. Against Phillip Fox, HAL won 149/864 at R1 and 92/864
at R4. Aggregate throughput fell from 336 to 254 match frames/s with
eight concurrent games per RTX PRO 6000. This measures offline evaluation.

We used two-sided exact McNemar tests on the discordant starts and applied
Holm correction across the eleven rows. Both Fox–Falco assignments and all
three pooled comparisons passed at 0.05. The intervals are individual 95%
paired percentile bootstrap intervals. We resampled within assignment,
stage and port, with 20,000 draws and NumPy seed 15358421. The overall,
Fox-only and sensitivity results are descriptive.

Resampling the 288 matched batches instead gave [+6.03, +10.81] points.
Excluding starts where either U8192 setting hit the limit left 792 vs 609
wins in 2,253 games per setting (+8.12 points). This exclusion depends on
the outcome. The primary comparison includes all starts.

## Ranked sample

[ranked.csv](ranked.csv) uses 48 systematic draws weighted by raw ranked
matchup counts. Each draw kept the stage and characters on each port and
swapped the policies. Seed = 12153712 + floor(game / 2). Resampling whole
port pairs gave an R1 change of −3.1 points [−14.6, +7.3] and +0.083 net
stocks per game [−0.375, +0.510]. These intervals are descriptive because
the sample used systematic draws. Keep this panel separate from the top five.

## Behavior and data checks

All 55 U8192 limits on the top five involved HAL Marth looping against
Phillip Falco. Phillip triggered the stationary laser screen in 52. No HAL
game triggered that screen. These flags describe behavior and cannot
establish intent.

* A loop requires at least ten HAL edge catches in 30 seconds with no stock
  or percent change on either side. A stationary laser window requires Fox
  or Falco to spend at least 240 of 600 frames in actions 341–346 within
  five horizontal units without losing a stock. Count overlapping windows
  once per screen.
* The limit was 28,800 steps including countdown. All 63 U8192 limits
  lacked the final 1–13 replay frames. Controller traces showed unchanged
  stocks and percent over those tails. Frame counts use recorded play
  from frame zero. The two percent columns give the last recorded values
  for limits only.
* After Dolphin disconnects we repeated entire eight-game batches on the
  same schedule. These were 77 and 245 for U3584, 179 for U8192 R4 and
  74 and 171 for U8192 R1, all on the top five. Each file contains one
  result per game and setting. All 7,200 replay hashes are distinct.

Join settings on `game` within each CSV. `commit` is actions executed per
plan. `character` and `port` belong to HAL. `result` is W or L by KO or
T at the limit. `point` includes the limit tiebreak. Net stocks equal
`taken` minus `lost`. `missing_tail` counts unrecorded frames and `batch`
identifies the eight games evaluated together.
