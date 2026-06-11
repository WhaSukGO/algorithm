# `algorithm/_template/` — shared mission-bootstrap files

Reference templates new missions should copy + customise, not author from
scratch.  Codifies trap-fixes from M-006/M-007 so future pillars don't
re-discover them iter-by-iter.

## Files

- **`Dockerfile`** — standard CUDA-devel + kitchen-sink apt + cache-mount
  pattern.  Layer ordering tuned so apt fixes don't invalidate pip cache,
  and pip cache is preserved across mission rebuilds.  See the file's
  header comment for the rationale of each layer.

## Why this exists

M-006 burned **5 docker rebuilds** discovering missing apt deps one at a
time (trap chain #1/1a/4/5/12).  M-007 burned **6 docker rebuilds** on a
different but isomorphic chain (#5-#11): wget missing → fix → rebuild →
libopencv-dev missing → fix → rebuild → ...  Cumulative ~2 h of wall
clock spent on "discover one apt dep, rebuild from scratch" loops.

The template front-loads the kitchen sink so a new pillar's first build
pays one slow apt layer (~3 min) and is then immune to the discovery
loop.  Cache mounts make even invalidated layers cheap.

## How to use (per mission)

```bash
# In a new mission sandbox:
cp ../../_template/Dockerfile .

# Author your install script (the only mission-specific part):
$EDITOR src/setup/install_<algo>.sh

# Build with BuildKit (REQUIRED for the cache mounts):
DOCKER_BUILDKIT=1 docker compose build <service>
```

## What NOT to customise

- The apt list — add only if your mission genuinely needs a new system
  dep.  Don't strip "unused" entries; the cost of having them is one
  cached apt layer.
- `TORCH_CUDA_ARCH_LIST=8.6` — this host is RTX 3080 Laptop = sm_86.
  Different host = different value, but for THIS lab it's a constant.
- The cache-mount syntax — requires BuildKit; we always use it.

## What to customise

- `MISSION_PIN_SHA` ARG — bump to invalidate the install layer when
  pinning a new upstream commit.
- `src/setup/install_*.sh` glob — name your install script and the
  COPY/RUN pair picks it up automatically.
