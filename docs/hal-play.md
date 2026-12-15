# HAL on Apple silicon

Follow the [practice guide](../packaging/hal_play/Practice.txt) for setup. Drag HAL from the disk image into Applications. HAL launches Slippi Local from inside the app. HAL saves the game paths and match settings under `~/Library/Application Support/HAL Play 120`. In Dolphin, choose your character and press Start on your controller for each game. Choose the stage yourself in Dolphin.

Choose the bot character before practice. During a match, use the same menu to change the next opponent. When the game ends, HAL sends the new selections to the existing worker, which clears the action queue and starts fresh histories in the same Dolphin session. Turn off Return to character select to wait between games. End session closes Dolphin.

## Settings

Open the sliders button for model selection, identity, timing, stock handicaps or CPU and spectator modes. In practice, use adapter port 1. In a CPU match, Dolphin controls port 1 at level 9. When watching bots, choose both characters independently.

During play, adjust the return percentile from 0.1 to 0.999 or lambda from 0.01 to 100 for O65. HAL applies each update to newly planned actions. Open Logs & replays for match settings, timing reports and the conditioning history.

## Models and runtime

For the ledge penalty policy, open the sliders button and select **Model → O65 193M · U3584**. Keep the bot identity masked to match evaluation. HAL uses MLX in FP32 with an 18-frame delay. In the replan picker, choose 2 or 4 for a trained interval. The experimental settings 1 and 3 commit the first action of a two-frame plan or the first three actions of a four-frame plan. HAL then uses the newest observation to plan again. Lambda stays at 0.1 and percentile at 0.5. Changing models preserves the other models’ controls. This experimental policy can still stall at the ledge.

The Mac build also includes 059 update 131072, O65 and pi_ref. With 059, HAL runs the transformer on Metal using MLX in FP32. At the default 3/3 timing, it delays actions by three frames and replans every three frames. O65 and pi_ref use PyTorch MPS at 8/4. The worker prepares observations on the CPU while Dolphin advances using queued actions.

For performance tests, enable Uncapped speed. HAL uses native resolution and mutes audio in a temporary profile. Measure emulator throughput from metrics.json. Use normal speed for practice.

Slippi runs with OpenGL because the tested Vulkan backend reported command-buffer errors after resizing. The local profile allows 100 ms of frame-limiter recovery after a stall. This restores nominal average speed after startup. Occasional longer frames remain. Adapter gameplay, controller input, sustained frame pacing still require acceptance on the MacBook.

## Rebuilding

Use Python 3.14.6, the locked dependencies, the PyInstaller requirements under `packaging/hal_play` and the macOS command line developer tools.

To reuse the four models and the earlier Slippi Local build, download [HAL.dmg from v1.5.2](https://github.com/ericyuegu/hal/releases/download/v1.5.2/HAL.dmg) to Downloads. Run these commands from a clean checkout on Apple silicon. The build checks the model catalog, signs the app locally, runs the native self-check and creates a new disk image.

```bash
set -eu
image="$HOME/Downloads/HAL.dmg"
echo "13910086473312a7989073b25b67a4a2b6879cffc2a2742c3372e01da8c63a67  $image" | shasum -a 256 -c -
stage="$(mktemp -d)"
mkdir "$stage/assets" "$stage/image"
hdiutil attach -readonly -nobrowse -mountpoint "$stage/image" "$image"
app="$stage/image/HAL.app/Contents"
ditto "$app/Helpers/Slippi Local.app" "$stage/assets/Slippi Local.app"
cp "$app/Resources/Notices.txt" "$app/Resources/Slippi Local source.tar.gz" "$stage/assets/"
for model in checkpoint o59 reference u3584; do
    ditto "$app/Resources/hal/play/$model" "hal/play/$model"
done
hdiutil detach "$stage/image"
uv sync --frozen --python 3.14.6
uv pip install -r packaging/hal_play/requirements.txt
export PYTHONPATH=.
.venv/bin/python -m pytest -q tests/test_hal_play.py -k 'due_actions or u3584 or depth_zero'
.venv/bin/python packaging/hal_play/build.py --assets "$stage/assets"
```

### Checking U3584 on Metal

Run `.venv/bin/python -m pytest -q tests/test_hal_play_metal.py -m integration` on Apple silicon after staging the actor. The test replays 384 frames of a recorded CPU match twice per interval. Compare each input stream against PyTorch FP32 with seed 42, port 2 and masked identity. This covers the first history handoff after frame 255. For the reference, sample two or four actions per decision, keep the requested prefix and advance the history by the same number of frames.

### Using the original training artifacts instead

For U3584, stage the sync15-ledge3584 evaluation actor in `hal/play/u3584/actor.pt`. Its SHA-256 must be `6dd71e3aab3266bdccd1a32397a1ac9b164b2e997197432f0783c9514e765e09`. The loader checks both the file hash and the policy hash. This is the penalty arm from training revision `39188aba519e061ae7b190204b8b2aef20e13db0`. The unpenalized arm at the same update has different weights.

For the earlier O65 model, download O65 with `uv run python scripts/download_o65_play.py outputs/hal-play/checkpoints`, stage the verified pair with `uv run python scripts/stage_o65_play.py MANIFEST hal/play/checkpoint`. The downloader refreshes the published update listing, checks for manifest rotation, validates the pair.

Retrieve the recorded pretrained checkpoint and statistics from `experiments/o65/pilot-inputs.json`. Run `uv run python scripts/stage_play_reference.py CHECKPOINT STATS hal/play/reference` from the project root. For 059, use `hal.play.o59_checkpoint.export_o59` with the original checkpoint, prepared profile input, evidence JSON and destination `hal/play/o59`. Build from the checkout root with `PYTHONPATH=. uv run --with-requirements packaging/hal_play/requirements.txt python packaging/hal_play/build.py --assets ASSETS`. Check the signed app with `"dist/HAL.app/Contents/MacOS/HAL" --self-check "$PWD/build/native.json"`.

In `ASSETS`, supply the verified Slippi Local.app, Slippi Local source.tar.gz and Notices.txt. Use a fresh dist directory. Distribute dist/HAL.dmg with its SHA-256 file. Before publishing, download the image through a browser on a separate Mac, drag HAL to Applications in Finder, eject the image and launch HAL. Verify a match and rematch with a fresh profile and again with the old /Applications/HAL folder present. Stop if Slippi prompts for a separate launch or quarantine changes.

For faster local matches, rebuild Slippi Local. Run `patch -p1` from the source root to apply [the Mac patch](../packaging/hal_play/slippi-local.patch) to Ishiiruka v3.6.4 at `e7711b104b339a99385f2bb12b472d46140a7bc7`. In the v1.5.2 source archive, first check for an unmodified tree with `patch --dry-run -p1` using the patch as standard input. See Build.txt for the build scripts. When bundling a new executable, include its matching source and build scripts in the source archive. Verify a new executable before updating LOCAL_SHA256 in hal/play/slippi.py.

The runtime uses tested PyTorch 2.11.0. A local conditioner wrapper avoids its unsupported Tensor-and-bool tracing operation; focused tests compare BF16 modulation, sampled actions, live changes, cache handoffs, pending decodes. Replace that wrapper after the original conditioner passes the tracing parity checks.

The CLI uses the same match runner: `uv run python scripts/play_o65.py MANIFEST --slippi '/path/to/Slippi Dolphin.app' --iso '/path/to/Melee.iso' --mode watch`. Add `--player1-character MARTH --character FOX` for separate watch characters, `--sd-stocks 1` for the port 2 handicap, `--player1-sd-stocks 1` for port 1. The CLI ends after a game; the desktop keeps its session connected. Add `--u 0.8 --lambda-value 1` for initial conditioning, `--control-file PATH` for atomic live requests, `--backend cpu` to measure CPU inference.
