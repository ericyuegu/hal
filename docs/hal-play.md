# HAL Play on macOS Sonoma

Unzip `HAL Play.app.zip`, move the app to Applications, then open it. Check the included `SHA256SUMS` before opening this personal build. If macOS blocks the first launch, use System Settings > Privacy & Security > Open Anyway after attempting to open the app.

HAL Play selects the existing Slippi Launcher netplay app when available. Otherwise, select the installed [Slippi 3.6.4 Mac app](https://github.com/project-slippi/Ishiiruka/releases/tag/v3.6.4). Select your Melee ISO. Slippi's official Mac executable uses Intel instructions, so Apple Silicon requires Rosetta. Use your existing GameCube adapter driver.

Connect the adapter controller to port 1, select Play against bot, then press Start. Choose your character in Dolphin. HAL controls port 2. For self-play, select Watch bots. Each bot receives separate history, delayed actions, sampling counters.

Choose the bot character and stage before starting. The initial selections are Fox and Battlefield. Press Stop to end the current process, Rematch to start another match with the current selections. The app saves selections when starting a match or closing the window. Open Logs and replays to inspect each match's log, replay files, timing report.

HAL Play verifies the bundled actor before preparing inference. It preserves the saved BF16 decoder precision and feature statistics, applies delay 8, replan 4, lambda 1, percentile 0.95, masked player identity. It batches transformer work on MPS, prepares observations and decodes actions on the CPU. The decoder runs in a separate thread, while Dolphin advances using previously queued actions.

Python, Tcl/Tk, inference dependencies, the verified actor are packaged with the app. Runtime use needs the app, Slippi, your ISO, your adapter driver.

Each completed match records gameplay FPS, frame-time percentiles, the slowest rolling 60-frame interval. Before accepting sustained 60 fps, test both modes on the target MacBook. Check adapter input, completed replay files, Stop, Rematch, window close, startup failure cleanup. Retain the logs alongside the build checksums.

## Rebuilding

Branch `hal-play-o65` starts from O65 revision `7965557b273b255e5fe07b6ec889ec36d8132782`. In an authenticated development environment, run `uv run python scripts/download_o65_play.py outputs/hal-play/checkpoints`. The downloader lists published manifests in Modal, retrieves the highest update and its actor, rereads the manifest to detect rotation, verifies the pair before creating a local directory.

On Sonoma Apple Silicon, use Python 3.14.6 with Tcl/Tk, install the locked project dependencies, then install `packaging/hal_play/requirements.txt` into that environment. Stage the verified pair with `uv run python scripts/stage_o65_play.py MANIFEST hal/play/checkpoint`. Run `uv run pyinstaller --noconfirm packaging/hal_play/HAL_Play.spec`, then test the executable under `dist/HAL Play.app/Contents/MacOS/HAL Play`.

The runtime uses PyTorch 2.11.0. During startup, it freezes graphs for the selected port count, fixed conditioning, cached attention geometry. The parity tests compare sampled actions across cache handoffs and resets. Replace graph freezing only after a different execution path passes those checks and improves complete gameplay speed.

For the CLI, run `uv run python scripts/play_o65.py MANIFEST --slippi '/path/to/Slippi Dolphin.app' --iso '/path/to/Melee.iso'`. Add `--mode watch` for self-play. Add `--backend cpu` to measure CPU inference. The CLI uses the app's match runner.

HAL Play selects OpenGL for local Mac matches because the tested Vulkan backend reported command-buffer errors after window resizing. It gives Slippi 100 ms to recover its frame limiter after a stall; the default 8 ms tolerance reduced average gameplay speed. In a 3,600-frame watch test, this adjustment improved average speed to 59.74 fps, reaching 59.95 fps after the first 300 frames. Initial and occasional longer frames remain, so these measurements do not establish sustained frame pacing. Adapter gameplay acceptance remains pending.
