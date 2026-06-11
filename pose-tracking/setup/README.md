# Host setup

This folder has **only host-side scripts** — anything that needs Python /
CUDA / mmdet3d runs inside the container (see `../Dockerfile`).

## `check_host.sh`

One-shot diagnostic. Confirms:
1. Docker reachable, compose v2, nvidia runtime registered.
2. GPU pass-through works (`docker run --gpus all ... nvidia-smi`).
3. ≥ 20 GB free at the repo.
4. `NUSCENES_TOKEN` env (optional at this stage).

Run from **any** host shell — Windows git-bash, WSL, native Linux:

```bash
bash algorithm/pose-tracking/setup/check_host.sh
```

Exit codes: `0` on pass/warn, `1` on fail. Paste the output into the chat
if any check fails and we'll debug together.

## What you still have to do by hand

- **nuScenes token**: create a free account at https://www.nuscenes.org, go to
  *Account → API tokens*, copy a personal token. Export it before `make data`:
  ```powershell
  $env:NUSCENES_TOKEN = "eyJhbGciOiJI..."   # PowerShell
  ```
  or
  ```bash
  export NUSCENES_TOKEN="eyJhbGciOiJI..."    # bash
  ```
