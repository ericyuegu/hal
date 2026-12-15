# Netplay reactivation — November 5, 2026

Owner request: bring the 20xx.xyz netplay server up on GCE and put it on stream.
Activation completed November 6 UTC. No application source or policy changed.

## Host

- Project: `centering-star-502613-k3`.
- Instance: `hal-netplay-g4-1105-us-east1-b`, zone `us-east1-b`.
- Instance ID: `7573605540195006074`; address: `34.138.100.150`.
- One `g4-standard-48`, one RTX PRO 6000, eight slots, fresh 100 GB boot disk.
- Boot image: `common-cu129-ubuntu-2404-nvidia-580-v20261029`.
- Runner and seeded overlay source: `c5e5b1c2743e5cf485de142e28c9214445c16d68`.
- Published image digest: `sha256:441782d5e3dd7d911fea46ebe1e1ef1910a2b9146225686eecb38e1305d6d49d`.
- Existing Secret Manager environment and content-addressed policy/account assets.

## Activation and checks

Two `gcloud compute instances start` attempts on the preserved production host
in `us-west4-a` failed with GPU capacity errors. Fresh `gce-up.sh` requests
also failed in `us-west4-c`, `us-west4-b`, `us-west1-b`, `us-east1-d`,
`us-central1-c`, `us-west1-a`, and `us-central1-b`. The workstation GPU variant
in `us-west1-a` failed because its regional quota was zero. The sequential
remaining-zone attempt provisioned `us-east1-b`; no later zone was launched.
Failed requests left no replacement disks at the last disk check.

The startup script completed successfully. NVIDIA Vulkan and host OpenGL passed.
The first two runner attempts failed the container OpenGL check. A separate
container check passed; the third automatic start passed and completed built-in
eight-stream inference qualification. The cause of the first two failures was
not established. A temporary glxinfo diagnostic wrapper was removed; no runner
source changed. The runner reached eight healthy slots at 03:37:36 UTC.

The host health endpoint returned `ok`. The maintained admin CLI resumed
admissions. Its subsequent status reported `paused: false`, capacity 8,
healthy slots 8, no active or queued human reservations, and 48 / 35,000 daily
write credits. No maintenance deployment or budget override was needed.

OBS output was active at 1920×1080, 60 FPS. The first scene screenshot exposed
a 1024×768 active NVIDIA output, which made the fixed capture crop incorrect.
`xrandr --output DVI-D-0 --mode 1920x1080 --rate 60` corrected the output and
Dolphin capture. The corrected scene was checked for full gameplay, player,
difficulty, controller inputs, state value, and absence of connect codes.

The tested xrandr command is persisted in
`/etc/systemd/system/hal-netplay-runner.service.d/display-mode.conf` as an
`ExecStartPre` using the pinned runner image and existing X11 mounts. The
preflight was executed successfully and systemd configuration reloaded without
restarting gameplay. Reboot recovery was not tested.

Ubuntu unattended upgrades subsequently restarted system services, including
the runner, at 03:40:57 UTC. The apt unit requested systemd reexecution and
completed at 03:41:06 UTC. The runner restarted at 03:41:01 UTC; its persisted
display-mode preflight passed. Public capacity briefly returned unavailable
during asset preparation and fresh inference qualification. This restart was
distinct from the earlier manual display correction.

Qualification passed again, and all eight slots recovered at 03:44:39 UTC.
The unauthenticated public capacity endpoint then returned HTTP 200, capacity 8,
healthy slots 8, and service status `ready`. Fresh self-play and OBS status
confirmed recovery. The host's automatic updates remain enabled.

Final sample: self-play 59.936 FPS; frame-interval p95 17.973 ms; policy round-trip
p95 7.218 ms; no chunk deadline misses or neutral fallback frames. OBS reported
60 FPS, active output, no network drops, no congestion, and no reconnect.
Cumulative counters after update recovery included five render skips and zero
encoder skips. These are two-stream self-play measurements; no connected human
game or eight simultaneous games were tested.

`gcloud compute instances list` confirmed that only the new gameplay host was
running. Original netplay, training, and evaluation VMs and disks were preserved.

Private local evidence: `runs/netplay/reactivation-20261105/final-health.json`
and `stream.png`. No application code tests were run for this operational start.
