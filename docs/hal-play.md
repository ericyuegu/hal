# HAL Play on macOS Sonoma

Unzip `HAL Play.app.zip`, move the app to Applications, open it. This personal build uses an ad hoc signature. After the first launch attempt, macOS may require System Settings > Privacy & Security > Open Anyway.

The native Mac window selects the existing Slippi Launcher netplay app when available. Otherwise, choose the installed [Slippi 3.6.4 Mac app](https://github.com/project-slippi/Ishiiruka/releases/tag/v3.6.4). Choose your Melee ISO, CISO, or GCM. The tested Slippi executable uses Rosetta on Apple Silicon. Keep your existing GameCube adapter driver.

Select Play against bot for an adapter on port 1, choose your character in Dolphin. HAL controls port 2. Select Watch bots for independent decisions from the same model on both ports. Choose the model, each bot's character, stage before starting. Initial selections are O65, Fox, Battlefield. Select `pi_ref` for the original pretrained policy.

After a game finishes, Dolphin stays open. Choose characters and stage in HAL, use Start next game to continue in the connected Dolphin. Each game starts fresh policy histories and queued inputs. Stop closes the running session. Rematch starts another match. The app saves selections between launches, reads settings from the earlier Tkinter build. Open Logs & replays to inspect each match's log, replay, timing report.

Open Match options for a starting stock handicap. Set SD first N independently for each bot, from zero to four. HAL walks those bots offstage before policy control begins. The other bot waits during those stock losses. Adapter input remains active. Zero preserves normal play. These settings also apply to the next game.

## Live conditioning

Adjust `u` during play, from 0.1 to 0.999. Adjust lambda with O65, from 0.01 to 100 on a logarithmic slider. The original `pi_ref` has zero weights for lambda conditioning, so its lambda slider is disabled. Reset restores u 0.95, lambda 1.

The window writes slider changes atomically. At the next planning boundary, the worker reads the newest request and uses it for newly planned actions. Existing histories and queued actions remain in place. Before inference starts, `run.json` records the source, model identity, seed, configuration, environment. Each applied change records its revision, decision index, observed frame, elapsed time in `conditioning-history.jsonl`, including matches stopped before completion. The action delay remains eight frames, with four frames planned at a time. Both bots use the requested conditioning values, separate histories, independent sampling.

## Models and runtime

The build verifies the O65 manifest and actor pair before packaging. It also checks the exact pretrained checkpoint and feature-statistics hashes, exports an evaluation actor, checks the exported policy against the original. Each actor carries its statistics, saved BF16 decoder precision. Runtime use requires no checkpoint download, repository checkout, uv, Modal credentials.

The app batches transformer work on MPS, prepares observations and decodes actions on the CPU. The decoder runs in a separate thread while Dolphin advances with previously queued actions. It uses masked player identity, delay 8, replan 4. Python and inference dependencies run in the bundled `HAL Runtime` helper. SwiftUI and AppKit display the window using macOS frameworks.

Slippi runs with OpenGL because the tested Vulkan backend reported command-buffer errors after resizing. The local profile allows 100 ms of frame-limiter recovery after a stall. This restores nominal average speed after startup. Occasional longer frames remain. Adapter gameplay, controller input, sustained frame pacing still require acceptance on the MacBook.

## Rebuilding

Branch `hal-play-o65` starts from O65 revision `7965557b273b255e5fe07b6ec889ec36d8132782`. Use Python 3.14.6, the locked dependencies, PyInstaller requirements under `packaging/hal_play`, the macOS command line developer tools.

Download O65 with `uv run python scripts/download_o65_play.py outputs/hal-play/checkpoints`, stage the verified pair with `uv run python scripts/stage_o65_play.py MANIFEST hal/play/checkpoint`. The downloader refreshes the published update listing, checks for manifest rotation, validates the pair.

Retrieve the recorded pretrained checkpoint and statistics from `experiments/o65/pilot-inputs.json`. Run `uv run python scripts/stage_play_reference.py CHECKPOINT STATS hal/play/reference` from the project root. Build with `uv run python packaging/hal_play/build.py`. The build validates both models, bundles the worker, compiles the native window, generates its icon, signs the assembled app.

The runtime uses tested PyTorch 2.11.0. A local conditioner wrapper avoids its unsupported Tensor-and-bool tracing operation; focused tests compare BF16 modulation, sampled actions, live changes, cache handoffs, pending decodes. Replace that wrapper after the original conditioner passes the tracing parity checks.

The CLI uses the same match runner: `uv run python scripts/play_o65.py MANIFEST --slippi '/path/to/Slippi Dolphin.app' --iso '/path/to/Melee.iso' --mode watch`. Add `--player1-character MARTH --character FOX` for separate watch characters, `--sd-stocks 1` for the port 2 handicap, `--player1-sd-stocks 1` for port 1. The CLI ends after a game; the desktop keeps its session connected. Add `--u 0.8 --lambda-value 1` for initial conditioning, `--control-file PATH` for atomic live requests, `--backend cpu` to measure CPU inference.
