# HAL Windows release checks

Keep Windows builds out of Releases until the same candidate passes the checks below. Record its Git revision, ZIP hash, model hash, Slippi executable hash, Windows version, CPU, GPU, memory and adapter. If a fix changes the binary, repeat the checks on the new ZIP.

## Compare decisions before measuring speed

Use the published 059 update 131072 in FP32. Compare Windows CPU output against the Mac CPU control with four PyTorch threads, player 2, masked identity, seed 42, return percentile 0.95 and 8/4 timing. Keep these inputs fixed while changing the OS or packaging.

In packaging/windows/frames.npz, use numeric observations and player 2 controller values from frames 120 through 503 of a local level 9 Captain Falcon versus HAL Falco match on Dream Land. The original replay SHA-256 is d521c705d5ada73af03088dfdc68d21e1fe12c74e972ae3cf9e0a7063e3b491b. No disc image, names or replay metadata are needed.

For each frame, read the queued action before requesting a new plan. Check all 384 outputs, including the initial delay and eviction from the 256-frame history. Restart with the same seed and replay the same inputs in the same worker. Compare both complete action sequences byte for byte with the control. Investigate any discrepancy before release. Record inference p95 and replay throughput separately from Dolphin fps.

## Build a private candidate

From a fresh checkout of the candidate revision, use PowerShell with Git and Python 3.14 x64. Run from the repository root.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r packaging/windows/requirements.txt
.\.venv\Scripts\python.exe packaging/windows/stage.py
.\.venv\Scripts\python.exe packaging/windows/build.py
```

Stop on any failure. After a pass, compress the entire dist\HAL folder. Compute the ZIP hash with Get-FileHash and use that same ZIP for both physical PCs. The Windows workflow runs through the build step without uploading the app.

## Check the Windows package

Extract the ZIP. In PowerShell, open the HAL folder and run the following commands. Expect exit code zero and a JSON report with the candidate revision, model hash and reference digest.

```powershell
$p = Start-Process .\HAL.exe -ArgumentList '--check result.json' -Wait -PassThru
$p.ExitCode
Get-Content .\result.json
```

Run the extracted executable in a directory containing spaces outside the checkout. Exercise the GUI and model check without a game image. Verify the bundled Slippi 3.6.4 hash, reject a changed executable, create a temporary controller profile and exercise a Windows named pipe. Run again on a clean Windows 11 x64 PC with no Python or developer tools. Verify any runtime prerequisites on that PC.

## Play locally

Use a tester's own NTSC Melee 1.02 image. Keep it off hosted runners. Use normal speed and audio. For the same matchup, compare Slippi alone with HAL enabled. Use a desktop and a laptop, recording the hardware for each. The following thresholds are proposed for the first release.

1. On a real adapter, choose the player on port 1. Wait five seconds with both characters ready, then press Start. Wait five seconds on stage select and pick a stage different from the previous game. Verify the recorded character and stage in the replay. Repeat with Sheik.
2. Play ten consecutive games in the same Dolphin process. Switch characters, vary the stage and check the option to pause between games. Verify clean inputs at the start of each game. Check every replay opens and corresponds to the correct game.
3. Run at least 20 minutes on each PC. Require at least 59 average gameplay fps per match, p99 frame time below 33.4 ms and no 60-frame window below 50 fps. Exclude menus and model startup. Record cold start separately. Any persistent slowdown, missed inputs or hangs block release.
4. Stop during startup, character select, live play and between games. Close Dolphin independently and disconnect the adapter. Reopen HAL after each case. Verify a useful error or clean recovery, no orphan process and a successful next launch. Try missing files, the wrong Slippi version and paths with spaces and non-ASCII characters.

In %LOCALAPPDATA%\HAL\matches, open the session folder. Read metrics.json for game 1 and games\0002\metrics.json onward for rematches. Compare fps, frame_ms_p99 and minimum_60_frame_fps for every completed game. Check the sum of wall_seconds for at least 1,200 seconds of play. Record the Dolphin PID across rematches.

Keep per-game metrics, test results and the failing seed with the candidate hash. Redact identifiers and local paths before sharing logs. An automated pass alone does not establish controller behavior or real-time gameplay.
