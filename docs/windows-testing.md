# HAL practice on Windows and Linux

Keep prototype builds out of Releases until the same candidate passes the checks below. Record its Git revision, ZIP hash, model hash, Slippi executable hash, OS version, CPU, GPU, memory and adapter. If a fix changes the binary, repeat the checks on the new ZIP.

## Compare decisions before measuring speed

Use the published 059 update 131072 in FP32. Compare the ONNX planner on each machine against the Mac CPU control with four PyTorch threads, player 2, masked identity, seed 42, return percentile 0.95 and 8/4 timing. Keep these inputs fixed while changing the OS or packaging.

In packaging/windows/frames.npz, use numeric observations and player 2 controller values from frames 120 through 503 of a local level 9 Captain Falcon versus HAL Falco match on Dream Land. The original replay SHA-256 is d521c705d5ada73af03088dfdc68d21e1fe12c74e972ae3cf9e0a7063e3b491b. No disc image, names or replay metadata are needed.

For each frame, read the queued action before requesting a new plan. Check all 384 outputs, including the initial delay and eviction from the 256-frame history. Restart with the same seed and replay the same inputs in the same worker. Compare both complete action sequences byte for byte with the control. Investigate any discrepancy before release. Record inference p95 and replay throughput separately from Dolphin fps.

## Build a private candidate

Use Git and Python 3.14 x64 with Tk in a fresh checkout on each OS. Run these commands from the repository root. Stop on any failure. Budget several GB for the public model, its ONNX export and the temporary copy of HAL. Use the same commit throughout.

For Windows, open PowerShell.

```powershell
py -3.14 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r packaging/windows/requirements.txt
.\\.venv\\Scripts\\python.exe packaging/windows/stage.py
.\\.venv\\Scripts\\python.exe -c "import runpy; runpy.run_path('packaging/windows/export.py', run_name='__main__')"
.\\.venv\\Scripts\\python.exe packaging/windows/build.py
```

For Linux, use a graphical session or run the final command under xvfb-run. For an experimental NVIDIA build on a machine with compatible CUDA libraries, replace onnxruntime with onnxruntime-gpu at the same version in requirements.txt before installing. Install only one ONNX Runtime distribution per environment.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r packaging/windows/requirements.txt
.venv/bin/python packaging/windows/stage.py
.venv/bin/python -c "import runpy; runpy.run_path('packaging/windows/export.py', run_name='__main__')"
.venv/bin/python packaging/windows/build.py
```

The build runs the GUI, cancels startup, exchanges commands with a simulated controller receiver and replays the recorded frames from a temporary installation. The test uses a verified Slippi 3.7.0 download. Keep the whole dist/HAL folder together. On Linux preserve executable permissions and symlinks. GitHub Actions tests these packages without uploading them.

## Check the package on hardware

Install Slippi through Slippi Launcher and open netplay once. Close Dolphin. Open HAL.exe on Windows or HAL on Linux. Choose the trusted netplay executable if needed, select your disc and bot. Use ONNX CPU for the first game. For a second run, select DirectML on Windows or CUDA in a GPU-enabled Linux build. HAL records the chosen backend in each match folder. If the selected provider fails to initialize, choose ONNX CPU manually.

Run the packaged comparison from the HAL folder. Set HAL_CHECK_SLIPPI to the full netplay executable path for custom installations. On Windows, compare ort and dml separately.

```powershell
$env:HAL_CHECK_BACKEND = 'dml'
$p = Start-Process .\\HAL.exe -ArgumentList '--check result.json' -Wait -PassThru
$p.ExitCode
Get-Content .\\result.json
```

On Linux, run `HAL_CHECK_BACKEND=ort ./HAL --check result.json`. For CUDA builds, repeat with cuda. Require exit code zero and check result.json for the candidate revision, backend, model hash and reference digest. A provider in the installed list alone does not demonstrate acceleration. Measure gameplay with Dolphin open on the same GPU.

## Play locally

Use a tester's own NTSC Melee 1.02 image. Keep it off hosted runners. Use normal speed and audio. For the same matchup, compare Slippi alone with HAL enabled. Use a desktop and a laptop, recording the hardware for each. The following thresholds are proposed for the first release.

1. On a real adapter, choose the player on port 1. Wait five seconds with both characters ready, then press Start. Wait five seconds on stage select and pick a stage different from the previous game. Verify the recorded character and stage in the replay. Repeat with Sheik.
2. Play ten consecutive games in the same Dolphin process. Switch characters, vary the stage and check the option to pause between games. Verify clean inputs at the start of each game. Check every replay opens and corresponds to the correct game.
3. Run at least 20 minutes on each PC. Require at least 59 average gameplay fps per match, p99 frame time below 33.4 ms and no 60-frame window below 50 fps. Exclude menus and model startup. Record cold start separately. Any persistent slowdown, missed inputs or hangs block release.
4. Stop during startup, character select, live play and between games. Close Dolphin independently and disconnect the adapter. Reopen HAL after each case. Verify a useful error or clean recovery, no orphan process and a successful next launch. Try missing files, invalid executables and paths with spaces and non-ASCII characters.

In %LOCALAPPDATA%\HAL\matches, open the session folder. Read metrics.json for game 1 and games\0002\metrics.json onward for rematches. Compare fps, frame_ms_p99 and minimum_60_frame_fps for every completed game. Check the sum of wall_seconds for at least 1,200 seconds of play. Record the Dolphin PID across rematches.

Keep per-game metrics, test results and the failing seed with the candidate hash. Redact identifiers and local paths before sharing logs. An automated pass alone does not establish controller behavior or real-time gameplay.
