# O66 interim evaluations

## Update 12,288

The student won 1 of 24 Fox mirrors against production O59. It won 0 of 12 games at return 20 and 1 of 12 at return 120. It trailed by 2.125 stocks per game. With one port-swapped pair per stage and return, this sample cannot estimate variation within each pair of settings.

[Game records and hashes for update 12,288](step12288.json)

## Update 2,048

The student won 2 of 96 Fox mirrors (2.1%) against production O59. It trailed by 2.65 stocks per game. This snapshot is 6.25% of the planned training schedule. It precedes the first offline validation at update 4,096.

| Games | Return 20 | Return 120 | Overall | Mean student stock differential |
|---|---:|---:|---:|---:|
| Initial | 0/12 | 1/12 | 1/24 | -2.62 |
| Fresh seeds | 1/36 | 0/36 | 1/72 | -2.65 |
| Combined | 1/48 | 1/48 | 2/96 | -2.65 |

The teacher lost 127 stocks and the student lost 381. The student took 338% damage per game on average. The teacher took 167%. Only 8 student stock losses occurred without taking damage on that stock. These figures do not identify the cause of the gap.

### Method

The initial test covered one port-swapped pair per stage per return. The follow-up used fresh seeds on the same checkpoint. Both models played Fox with IBDW#0 conditioning, temperature 1, horizon 8, a three-frame fixed prefix and four-frame replanning. The six tournament stages had equal weight. Each game started with four stocks. All reported games were terminal and all pairs complete. All 96 unique replay files were checked against their SHA-256 hashes and independently rescored from final stocks. The emulator's initial RNG was recorded separately from policy sampling. No checkpoint was selected on these results.

The 95% paired bootstrap interval for pooled score is 0.0% to 5.2% over 10,000 resamples within stage and return. With 4 pairs per cell and few student wins this empirical interval is coarse. It excludes uncertainty across training seeds, characters and checkpoints. The pilot target is 45% at each return.

[Per-game records, checkpoint and replay hashes](step2048.json) · [Launch and validation](launch.md) · [Protocol](plan.md)
