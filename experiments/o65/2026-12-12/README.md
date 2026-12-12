# Fox self-play from plain BC · December 12

**Try H672 first for human play. Keep F1280 as the stronger sparring partner.** Both started from O62 XY, a plain behavior clone. They learned through self-play without a style reward. H672 also faced frozen Fox1 in half its games. Both used delay 8, replan 4, a fixed KL penalty of 0.1 and actor learning rate 3e-5.

The cleanest result came from changing the cost of departing from the clone. At update 512 the low-penalty policy beat its same-seed high-penalty control **48–0 at each of two training seeds**. It also beat a stronger descendant of Fox1 by that score twice without ever training against Fox1. The same low penalty on dense O63 produced much weaker results. O62 was already stronger and is roughly three times larger, so these runs cannot isolate the effect of return conditioning.

## How strong is it?

I selected H672 before opening the two-stage holdout. Each cell used eight new seeds, both ports and two stages reserved from selection. I checked the 96 Dolphin results against the individual Slippi files, including final stocks and game-end placements.

| H672 opponent at the same delay | Dolphin wins | MSL wins | Dolphin net stocks/min |
| --- | ---: | ---: | ---: |
| Original O62 plain BC | 32/32 | 32/32 | +2.47 |
| Historical Fox1 | 32/32 | 32/32 | +2.02 |
| Stronger Fox1 from this study | 32/32 | 32/32 | +1.31 |

**Transfer is the open problem.** H672 split 12–12 on fresh seeds against Phillip gm-v1 on Final Destination. It took 78 stocks and lost 71. HAL had a 13-frame timing advantage. No humans played in this study. Delay 18 reduced that advantage to three frames and the best tested delay-18 learner won only 2/16.

**F1280 beat Phillip 22–2** on the same fresh schedule, taking 93 stocks and losing 46. It beat H672 **46–2** in MSL on fresh screening seeds. Its lead came with fewer aerials and shields and more straight approaches. I kept the single held-out HAL grid for H672. I checked the Slippi end placements and final stocks for all 490 games against Phillip.

| Fresh Phillip games | Win–loss | Smash frames | Straight runs/min | Shines/min | Aerials/min | Shields/min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H672 | 12–12 | 6.80% | 7.49 | 8.8 | 14.4 | 4.9 |
| F1280 | 22–2 | 9.05% | 8.63 | 8.2 | 9.4 | 2.1 |

## What changed in play?

![Moves per minute in Fox mirrors](mirrors.svg)

Compared with Fox1, H672 more often uses shine and aerials, and runs straight at the other player less often. It still smashes 1.86 times as often as ranked humans in mirrors. In the fresh Phillip games, 110 of 276 smashes were up smashes after up-throw damage. Opponent damage or stock loss came first within 30 frames in 107 of those 110 cases. A human who escapes the throw follow-up is a useful next test.

There is evidence of counters. Between updates 256 and 512, the standard low-penalty learner took damage first after 57% and then 44% of stronger Fox1's fresh smashes. Fox1 took damage first after 18% and then 30%. These are timing measures. Later checkpoints generally beat earlier ones. I found no strategy cycle at the sampled checkpoints.

## Next experiment

Continue the H schedule to 1,280 updates with a second seed and evaluate both policies against F1280 as an unseen opponent. At 672 updates H has taken only 3,840 actor steps, compared with F1280’s 9,984. Check whether H closes the gap without giving up shielding and aerials. Keep the reward unchanged. Use new stages or policy seeds for selection, then test both against human Fox players, especially players who can escape the up-throw follow-up.

## Files

* [Checkpoint paths, hashes and reproduction](artifacts.md) and [first wins and losses](replays.csv)
* [Results and two replay examples](findings.md) and [experimental design](methods.md)
* [Code review, failed runs and validation](review.md)
* [Training ledger](training.csv), [screening games](cells.csv), [held-out and legacy games](local.csv), [Phillip games](phillip.csv) and [mirror behavior](mirrors.csv)

The 26 Modal training calls produced 23 completed runs, one partial run and two failed startups. All 220 remote screening calls completed. Including the first local cell, the screen covered 10,608 MSL games. One stronger-Fox1 mirror timed out and remains unscored. Estimated Modal compute was **$372.29**, comprising $320.99 for training and $51.30 for screening. This is a reservation-based estimate with launch allowances. Actual billing, image costs, storage and transfer may differ.
