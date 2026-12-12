# Run and artifact index

[training.csv](training.csv) includes every training attempt, including both failed startups. Each row gives the source SHA, global step, optimizer steps, starting artifact, configuration and publication hashes, last actor hash, Modal app and call IDs, and W&B link where available. The full request, environment and resolved settings are in the study checkout and published per run.

## Load the actors

Both recommended files are O65 evaluation actors. Use Fox, player ID 0, delay 8, replan 4, percentile 0.5 and KL coefficient 0.1. All local paths below are relative to the HAL root. The capability to train a particular run is separate from loading its actor.

| Label | File in `runs/dec12/actors/` | SHA-256 |
| --- | --- | --- |
| H672 | `dec12h-bc01-fox-672.pt` | `9ae646f997d37368f1d2144f3733a9c37012d803c64c3651cb55f27aad00f76a` |
| F1280 | `dec12f-bc01-1280.pt` | `5ba53b6bf0ea6d7d0f9cfc3ef8ebc3fdce82963ec973307500a2d6a0a2a2a9dc` |
| F896 | `dec12f-bc01-896.pt` | `7007668a00fefb8714fbb54653e294c4c5e29b4146d48a3875f18c68ede026f4` |
| Stronger Fox1 | `dec12c-fox1-self-672.pt` | `879a247aacbdc12fc2dc3e418132e131e82bbc8e880bea3b4e906c5c7d26efcb` |

Stronger Fox1 uses percentile 0.95. See [the evaluator](../../../hal/eval/O65.md). The [replay index](replays.csv) gives the first win and loss when present for selected grids, in schedule order. Paths are relative to `runs/dec12`. The port is HAL's port. The final HAL grid lists plain BC as anchor 0, historical Fox1 as anchor 1 and stronger Fox1 as anchor 2.

## Recover a checkpoint

The R2 bucket is `hal`. For each run, start with `o65/pilot-results/<run>/publication.json`. Resolve its `train/checkpoints/update-XXXXXXXX.json` under the sibling `state/` prefix, then fetch the actor shard by name. Older manifests can be under `train/retired-checkpoints/`. Verify the publication and actor against the index. On the study machine this command reads and verifies both final actors using the configured R2 credentials.

```sh
uv run python runs/dec12/actor.py dec12h-bc01-fox@672 dec12f-bc01@1280
```

Modal volume `hal-o65-profile` contains `<run>/pilot` and `dec12-games/<cell>`. In the checkout, `runs/dec12/<run>/pilot/train/resolved.json` gives the environment, input digests, sampler, optimizer and actual schedule. `pilot/train/metrics.jsonl` is the training history. `pilot/checks/` holds verified checkpoint manifests. Audit checked all published manifest identities and actor hashes against the file map, and checked the final shard objects for presence. The local actors used for final evaluation passed full byte hashes. Resume needs the complete referenced state.

## Reproduce source and analysis

The primary checkout contains the review fixes and common controls. The one-off comparisons used clean local source snapshots. The full H trainer and the exact F and J arm names live in those snapshots. Merge 24393229 preserves both training histories. A full clone of this branch contains all the training revisions in [training.csv](training.csv). Use `git show 5fda0943:experiments/o65/pilot.py` for H672 or `git show dc552424:experiments/o65/pilot.py` for F1280.

`runs/dec12/evidence.tar.gz` contains the bundles, evaluation patch, earlier decisions, plans, ledgers, launch and measurement scripts, per-game summaries, input references, configuration and checkpoint manifests. It excludes the model weights, raw replays, raw traces and dependency trees. Keep the study directory for those. The archive is local and ignored by Git.

After extracting the archive, verify the files inside `dec12` with `sha256sum -c MANIFEST.sha256`. To recover the same history in an older HAL clone containing a1644131, set `STUDY` to the absolute path of the extracted directory. Fetch the three bundles in this order.

```sh
git fetch "$STUDY/evidence.bundle" HEAD:refs/heads/dec12-evidence
git fetch "$STUDY/bridge.bundle" HEAD:refs/heads/dec12-bridge
git fetch "$STUDY/replicate.bundle" HEAD:refs/heads/dec12-replicate
git show 5fda0943:experiments/o65/pilot.py
```

All 26 launch SHAs resolved after a clean recovery check. H uses 5fda0943 and F uses dc552424. Use the recorded source and `dec12h-plan.json` or `dec12f-plan.json` for the exact command and immutable inputs. The plans contain the original remote paths. The local Dolphin evaluation source is a1644131 plus `evaluation.patch`. The external adapter's upstream source and model identities are in the individual `phillip/<grid>/manifest.json` files.

The measurement scripts are local research tools. With the study directory under `runs/dec12`, run `table.py`, `mirrors.py`, `deltas.py` and `local_table.py` from the HAL root to rebuild the core tables. The latter also reads the archived November legacy grid. `humans.py` recorded validation inputs and file hashes in `ranked.json`. `analyze.py`, `exchange.py`, `counter.py`, `up.py` and `dolphin_actions.py` contain the frame definitions. The game traces and Slippi files remain under `games/`, `eval/` and `phillip/` in the original study directory.

The final local archive SHA-256 is `1e9f8299fe014996d01933281b5de1581b13f774f7a368c6188512b8e3c4ac9b`. Its internal manifest SHA-256 is `d1305c2aa4a407d0da4cb5e6c3d58e595e3c174fc3c5399827ce9c431f6449e5`.
