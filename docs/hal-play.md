# HAL on Apple silicon

Follow the [practice guide](../packaging/hal_play/Practice.txt) for setup. Drag HAL from the disk image into Applications. Install Slippi through Slippi Launcher. HAL looks in its netplay directory and remembers custom selections. HAL saves the game paths and match settings under `~/Library/Application Support/HAL Play 120`. In Dolphin, choose your character and press Start on your controller for each game. Choose the stage yourself in Dolphin.

Choose the bot character before practice. During a match, use the same menu to change the next opponent. When the game ends, HAL sends the new selections to the existing worker, which clears the action queue and starts fresh histories in the same Dolphin session. Turn off Return to character select to wait between games. End session closes Dolphin.

## Settings

Open the sliders button for model selection, identity, timing, stock handicaps or CPU and spectator modes. In practice, use adapter port 1. In a CPU match, Dolphin controls port 1 at level 9. When watching bots, choose both characters independently.

During play, adjust the return percentile from 0.1 to 0.999 or lambda from 0.01 to 100 for O65. HAL applies each update to newly planned actions. Open Logs & replays for match settings, timing reports and the conditioning history.

## Models and runtime

The Mac build includes 059 update 131072, O65 and pi_ref. With 059, HAL runs the transformer on Metal using MLX in FP32. At the default 3/3 timing, it delays actions by three frames and replans every three frames. O65 and pi_ref use PyTorch MPS at 8/4. The worker prepares observations on the CPU while Dolphin advances using queued actions.

For performance tests, enable Uncapped speed. HAL uses native resolution and mutes audio in a temporary profile. Measure emulator throughput from metrics.json. Use normal speed for practice.

Slippi runs with OpenGL because the tested Vulkan backend reported command-buffer errors after resizing. The local profile allows 100 ms of frame-limiter recovery after a stall. This restores nominal average speed after startup. Occasional longer frames remain. Adapter gameplay, controller input, sustained frame pacing still require acceptance on the MacBook.

## Rebuilding

Use Python 3.14.6, the locked dependencies, PyInstaller requirements under `packaging/hal_play`, the macOS command line developer tools.

Download O65 with `uv run python scripts/download_o65_play.py outputs/hal-play/checkpoints`, stage the verified pair with `uv run python scripts/stage_o65_play.py MANIFEST hal/play/checkpoint`. The downloader refreshes the published update listing, checks for manifest rotation, validates the pair.

Retrieve the recorded pretrained checkpoint and statistics from `experiments/o65/pilot-inputs.json`. Run `uv run python scripts/stage_play_reference.py CHECKPOINT STATS hal/play/reference` from the project root. For 059, use `hal.play.o59_checkpoint.export_o59` with the original checkpoint, prepared profile input, evidence JSON and destination `hal/play/o59`. Build from the checkout root with `PYTHONPATH=. uv run --with-requirements packaging/hal_play/requirements.txt python packaging/hal_play/build.py --assets ASSETS`. Check the signed app with `"dist/HAL.app/Contents/MacOS/HAL" --self-check "$PWD/build/native.json"`.

Supply Notices.txt in `ASSETS`. Use a fresh dist directory. Distribute dist/HAL.dmg with its SHA-256 file. Before publishing, download the image through a browser on a separate Mac, drag HAL to Applications in Finder, eject the image and launch HAL.

Test a fresh install, then upgrade from a profile using the embedded Slippi Local. Check for automatic selection of Slippi Launcher’s netplay copy. Choose a separate install and verify the saved selection after relaunch. Run a match and rematch before and after updating Slippi in place. Verify manual Start and stage selection in both games. Check match.log for the executable digest. Test with trusted downloads only. HAL checks the app layout and connects to the emulator at runtime. It does not authenticate the publisher.

The runtime uses tested PyTorch 2.11.0. A local conditioner wrapper avoids its unsupported Tensor-and-bool tracing operation; focused tests compare BF16 modulation, sampled actions, live changes, cache handoffs, pending decodes. Replace that wrapper after the original conditioner passes the tracing parity checks.

The CLI uses the same match runner: `uv run python scripts/play_o65.py MANIFEST --slippi '/path/to/Slippi Dolphin.app' --iso '/path/to/Melee.iso' --mode watch`. Add `--player1-character MARTH --character FOX` for separate watch characters, `--sd-stocks 1` for the port 2 handicap, `--player1-sd-stocks 1` for port 1. The CLI ends after a game; the desktop keeps its session connected. Add `--u 0.8 --lambda-value 1` for initial conditioning, `--control-file PATH` for atomic live requests, `--backend cpu` to measure CPU inference.
