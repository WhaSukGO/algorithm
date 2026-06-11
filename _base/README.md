# `algorithm/_base/` — lab standard torch+CUDA base image

`blueberry-base:latest` is the lab's pre-built, GPU-validated container that
every torch/CUDA mission builds `FROM`. It exists so environment setup is
solved infrastructure, not per-mission work: M-006 (~15/19 iters) and M-007
(~14/22 iters) burned their budgets building torch + CUDA extensions from a
bare `nvidia/cuda` image. A CV team never treats "the build went green" as a
result — it is an invisible prerequisite.

## What it ships

`FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel` (the house default whenever
a project mentions torch/tensorflow) + kitchen-sink system deps
(wget/unzip/git/cmake/ninja/libopencv-dev/libeigen3-dev/GL libs) + common CV
python deps (numpy<2, scipy, opencv, pillow, imageio, matplotlib, tqdm, pyyaml,
evo). `TORCH_CUDA_ARCH_LIST=8.6` baked in (RTX 3080 Laptop sm_86).

## Build + validate (once)

```bash
DOCKER_BUILDKIT=1 docker build -t blueberry-base:latest algorithm/_base
docker run --rm --gpus all blueberry-base:latest python -c \
  "import torch; assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(8,6); print('OK', torch.cuda.get_device_name(0))"
```

Validated on host 2026-05-31: torch 2.3.1 / cuda 12.1, RTX 3080 Laptop sm_86,
real 2000×2000 CUDA matmul, numpy 1.26.4 / cv2 4.11 / scipy 1.15.

## Build gotchas already paid for (do not rediscover)

- The pytorch base uses a **conda python** whose bare `pip` console script can
  404 (`No module named pip.__main__`). Install scripts must use
  `python -m pip ...`.
- `archive.ubuntu.com` intermittently 404s a transitive `.deb` from a stale
  index → the apt layer retries `apt-get update` and uses `--fix-missing`.
- `ffmpeg` is deliberately NOT in the base (it dragged in the 404 culprit and
  most missions don't need it); a video-IO mission adds it in its own layer.

Per-mission usage: copy `algorithm/_template/Dockerfile` (it is
`FROM blueberry-base:latest`) and fill only `src/setup/install_<algo>.sh`.
