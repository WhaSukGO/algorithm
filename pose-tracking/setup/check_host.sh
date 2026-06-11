#!/usr/bin/env bash
# Blueberry Lab · pose-tracking host preflight.
#
# Confirms that the HOST is ready for `make build`:
#   - docker daemon reachable
#   - nvidia runtime registered
#   - GPU pass-through actually works
#   - disk has enough room
#   - (optionally) NUSCENES_TOKEN env is set
#
# Run from anywhere on the host (PowerShell git-bash, WSL, native Linux).
# This script intentionally does NOT install anything — it only diagnoses.

set -u

red()    { printf "\033[31m%s\033[0m\n" "$*"; }
green()  { printf "\033[32m%s\033[0m\n" "$*"; }
yellow() { printf "\033[33m%s\033[0m\n" "$*"; }
bold()   { printf "\033[1m%s\033[0m\n"  "$*"; }

PASS=0
WARN=0
FAIL=0

check() {  # check "label" cmd_to_run "advice on failure"
    local label="$1"; shift
    local cmd="$1"; shift
    local advice="${1:-}"
    printf "  %-44s " "$label"
    if out=$(eval "$cmd" 2>&1); then
        green "OK"
        PASS=$((PASS+1))
        [ -n "${out// }" ] && printf "      %s\n" "$out" | head -3
        return 0
    else
        red "FAIL"
        FAIL=$((FAIL+1))
        [ -n "$advice" ] && printf "      %s\n" "$advice"
        return 1
    fi
}

warn() {  # warn "label" cmd_to_run "advice"
    local label="$1"; shift
    local cmd="$1"; shift
    local advice="${1:-}"
    printf "  %-44s " "$label"
    if out=$(eval "$cmd" 2>&1); then
        green "OK"
        PASS=$((PASS+1))
        [ -n "${out// }" ] && printf "      %s\n" "$out" | head -3
    else
        yellow "WARN"
        WARN=$((WARN+1))
        [ -n "$advice" ] && printf "      %s\n" "$advice"
    fi
}

bold "Blueberry Lab · pose-tracking host preflight"
echo

bold "[1/4] Docker runtime"
check "docker daemon reachable"        "docker info --format '{{.ServerVersion}}'" \
      "Start Docker Desktop, then re-run."
check "compose v2 plugin available"    "docker compose version --short" \
      "Update Docker Desktop to >= 4.20."
check "nvidia runtime registered"      "docker info --format '{{.Runtimes}}' | grep -q nvidia && echo registered" \
      "Settings -> Docker Engine -> add 'runtimes: { nvidia: ... }' OR enable WSL2 backend + install nvidia-container-toolkit."

echo
bold "[2/4] GPU pass-through (this may pull a ~80 MB CUDA base image once)"
check "container can see GPU"          "docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi -L" \
      "Verify GPU driver on the Windows host (geforce-experience or installer). WSL2 driver-cap CUDA must be >= 11.8."

echo
bold "[3/4] Disk + memory"
# Cross-platform disk free check.
if command -v df >/dev/null 2>&1; then
    avail_kb=$(df -k . | tail -1 | awk '{print $4}')
    avail_gb=$((avail_kb / 1024 / 1024))
    printf "  %-44s " "disk free at repo (>= 20 GB)"
    if [ "$avail_gb" -ge 20 ]; then green "OK  (${avail_gb} GB)"; PASS=$((PASS+1)); else red "FAIL (${avail_gb} GB)"; FAIL=$((FAIL+1)); fi
else
    yellow "  (df not available, skipping disk check)"; WARN=$((WARN+1))
fi

echo
bold "[4/4] Optional · pipeline credentials"
warn "NUSCENES_TOKEN env set"          "[ -n \"\${NUSCENES_TOKEN:-}\" ]" \
     "Not blocking — needed only at 'make data' time. Sign up at https://www.nuscenes.org -> Account -> API tokens."

echo
bold "Summary"
printf "  pass: %d   warn: %d   fail: %d\n" "$PASS" "$WARN" "$FAIL"
echo

if [ "$FAIL" -gt 0 ]; then
    red   "Host is NOT ready. Fix the FAIL items above, then re-run."
    exit 1
elif [ "$WARN" -gt 0 ]; then
    yellow "Host is ready for 'make build'. Resolve WARN items before 'make data'."
    exit 0
else
    green "Host is fully ready. Next: 'make build' (~15 min), then 'make smoke'."
    exit 0
fi
