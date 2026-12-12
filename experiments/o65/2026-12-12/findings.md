# What changed the games

All screening comparisons here are Fox mirrors, except for the first table. Each MSL cell has 48 games. Each Phillip screen has 16 Dolphin games. The capital letters refer to the [study design](methods.md).

## The proxy still learned to smash more

The old checkpoint hashes and replay results support the broad pattern from November. Rerunning the same O63 bootstrap30 recipe on a1644131 still gave more wins and more time in smash animations. The numbers are sensitive to evaluation code. Even the archived actor went from 23 to 24 MSL wins when evaluated again.

| Learner against original proxy | MSL wins / 32 | Dolphin wins / 32 | Dolphin net stocks/min | Dolphin smash frames, learner / proxy |
| --- | ---: | ---: | ---: | ---: |
| Archived 512 | 23 | 25 | +0.50 | 8.04% / 4.81% |
| A 512 | 21 | 23 | +0.44 | 8.20% / 5.08% |
| A 672 | 20 | 26 | +0.63 | 8.12% / 4.13% |

These were reused selection games. See [local.csv](local.csv). I found no evidence that the branch fixes alone solve the behavior problem.

## Can self-play learn the counter?

Yes, in these matchups. The starting point matters. Fox2 and Fox3 had tried a frozen Fox1 opponent from the weaker O63 checkpoint. C started from Fox1 itself. Both C learners beat historical Fox1 47–1 at 672. At equal optimizer steps, the fixed learner won 47 and self-play won 44. But both still smashed frequently against Fox1 and each won just 2 of 16 against Phillip. Beating the parent is a weak test of transfer.

I used the new self-play learner at 672 as the stronger Fox1 test. Neither O62 learner below saw any Fox1 during training. Both used the same plain BC parent, seed, reward, opponents and optimizer. The KL coefficient sets how much the learner pays for departing from BC.

| D8, seed 165 at 512 | Wins vs BC | Wins vs historical Fox1 | Wins vs stronger Fox1 | Wins vs Phillip |
| --- | ---: | ---: | ---: | ---: |
| KL 10 | 40 | 24 | 1 | 1 |
| KL 1 | 48 | 47 | 30 | 4 |
| KL 0.1 | 48 | 48 | 48 | 9 |

The direct 0.1 versus 10 match went 48–0 at **both** training seeds. At seed 65 the margin was +1.90 stocks/min, with a six-seed interval of +1.69 to +2.10. At seed 165 it was +2.14, with +1.92 to +2.36. Each low-penalty learner also beat stronger Fox1 48–0. At 256, those two results were 30–18 and 26–22. Stopping at the first big improvement against BC would have missed most of the improvement against the stronger opponent.

At seed 65 I also applied the low penalty to dense O63. The fixed 0.5 and 0.95 percentile treatments won 7 and 12 times against stronger Fox1. Plain BC beat them 48–0 and 47–1. This favors O62 as a starting point. It cannot distinguish the effect of plain BC from differences in capacity, training history or initial strength. O62 has roughly 49M floating actor state elements against roughly 17M for Fox1, excluding the critic and percentile head.

### What the defender did

Against the same stronger Fox1, first consider only opposing smashes with no recent damage or stock loss. The following percentages refer to the ensuing damage race. Both fractions can be low because a tie or quiet exchange counts for neither.

| Defender | Opposing fresh smashes/min | Defender hurt first within 30 frames | Fox1 hurt first within 45 frames |
| --- | ---: | ---: | ---: |
| F 10 at 512 | 6.51 | 59.6% | 14.2% |
| F 0.1 at 256 | 4.81 | 57.1% | 17.6% |
| F 0.1 at 512 | 4.07 | 44.2% | 29.9% |
| F 0.1 at 1280 | 3.59 | 50.5% | 23.5% |
| H 0.1 at 672 | 4.14 | 45.9% | 26.0% |

Between F256 and F512, the fraction of attempts followed by Fox1 getting hurt first **12–45 frames** after onset rose from 13.2% to 24.6%. At 512, HAL was in an aerial for 13.0% of attempts when Fox1 got hurt first, in shine for 5.5% and in smash for 5.1%. The learner changed which situations arose, too. These are observational counts. We did not intervene on the incoming move, so they cannot identify an intentional response or the exploration steps that found it. [Counter measurements](counter.csv) give the denominators.

### What the attacker did

The C-stick explanation fits how Fox1 executes up smash. It had C-up one frame before 258 of 261 up smashes against Phillip. None of those holds lasted just one frame. The median was five frames. This leaves open whether one exploratory input originally discovered the reward. [Controller traces](up.csv) and [exchange counts](exchange.csv) separate the input from the outcome.

| HAL versus Phillip, per minute | All smashes | Fresh | Follow-up | Straight run into fresh smash |
| --- | ---: | ---: | ---: | ---: |
| Historical Fox1 | 9.27 | 7.69 | 1.22 | 1.78 |
| F512 | 6.13 | 2.74 | 3.17 | 0.60 |
| F896 | 6.36 | 2.66 | 3.57 | 0.36 |
| F1280 | 7.44 | 3.77 | 3.44 | 0.95 |
| H672 | 5.53 | 1.70 | 3.67 | 0.36 |
| Ranked humans versus humans | 1.89 | 1.23 | 0.57 | 0.20 |

The residual habit is specific. For H672, 90 of 182 smash starts against Phillip were up smashes after up-throw damage. In 81 of those 90, Phillip took damage or lost a stock first within 30 frames. The same sequence accounted for 107 of 418 focal smashes against another H672, compared with 298 of 2,356 in ranked games. The high rate depends on the opponent. Test against humans who vary their escape and directional influence before trusting it.

## Longer runs and opponents

In E, ordinary dense self-play won 4, 14, 32 and 28 of 48 against historical Fox1 at updates 512, 1280, 2048 and 2304. PFSP won 5, 11, 25 and 28. With either schedule each of the three later-versus-earlier matchups favored the later policy through 2048. Both 2048 policies went 3–45 against stronger Fox1. This supports continued improvement and shows no cycle at those snapshots. A cycle between snapshots or with a more diverse population remains possible. Only six of 64 lanes changed their opponent selection rule.

The low-penalty O62 run also kept gaining strength. F896 beat F512 44–4 on fresh seeds. F1280 beat F896 35–13, F512 45–3 and H672 46–2. Against Phillip, its shielding and aerials declined and fresh smashes increased from 896 to 1280. Longer training alone does not guarantee the style we want.

G and H changed half the opponents while keeping O62 as the learner and KL reference. H faced Fox1 and G faced O62. At 672, H beat G 31–17 on fresh seeds and was closer to the human rates on every movement and attack measure in the main mirror table. H went 21–27 against F512 at equal optimizer steps. Its margin of −0.05 stocks/min had a six-seed interval of −0.37 to +0.26. Evidence for a style benefit is stronger than evidence for a strength benefit. This comparison used one training seed.

## Delay and percentile

At delay 18 the plain learner with coefficient 0.1 beat 10 by 48–0 and 1 by 41–7 at update 512. The best of those three won just 2 of 16 against Phillip. Delay 8 gives HAL a much larger timing advantage. In matched mirrors at coefficient 0.1, delay 8 versus 18 yielded 5.59 versus 5.54 shines per minute and 3.86 versus 4.21 smashes. The predicted large shine shift did not appear. Aerials rose from 15.26 to 18.57 at the longer delay.

With dense O63, the inference percentile had a large effect. For B's high-prior D8 checkpoint at 672, moving from 0.55 to 0.95 changed smash occupancy against O62 from 2.84% to 10.34% and wins from 22 to 30. At D18, occupancy rose from 3.88% to 13.02%, with 8 and 14 wins. Centering the training prior still produced 12.80% and 14.66% at inference percentile 0.95. Changing the prior alone did not solve the problem.

## Two exchanges to watch

These are the first loss and first win in the 24-game H672 confirmation against Phillip. [replays.csv](replays.csv) lists the files and hashes. Frame numbers count from the first active frame.

* **Loss, game 000, HAL on port 1.** HAL starts up smash on frame 2575 while Phillip techs in place nine units away. It misses. Phillip closes the gap, and HAL takes 5% during Phillip's shine on frame 2608. The last damage before the smash was 50 frames earlier. This is a good example of why a 45-frame quiet window can still include a missed follow-up.
* **Win, game 001, HAL on port 2.** HAL starts a grab on frame 2443, up throws at 2452, dashes at 2483 and starts up smash at 2490. Phillip goes from 88% to 104% at 2498. HAL used the same up-throw into up-smash sequence several more times in this game.
