# Blueberry Lab · pose-tracking measurement Makefile.
#
# Conventions:
#   - Every target runs INSIDE the container via `docker compose run`.
#   - Heavy artifacts (nuScenes blobs, ckpts) live in named volumes — never in
#     the bind-mounted repo path — so cross-FS slowdown stays bounded.
#   - Each step writes a marker file under runs/MEASURED-001/ so re-runs skip.
#
# Typical flow:
#   make build      # ~15 min, one-time
#   make smoke      # 3 sec, confirms mmdet3d + nuscenes imports
#   make data       # ~10 min, downloads nuScenes-mini  (needs NUSCENES_TOKEN)
#   make weights    # ~30 sec, downloads CenterPoint ckpt + SHA verify
#   make detect     # ~5 min, runs inference on val split
#   make track      # ~30 sec, AB3DMOT post-processing
#   make eval       # ~30 sec, nuscenes-devkit TrackingEval
#   make artifact   # ~1 sec, assemble MEASURED-001.json
#   make all        # = data + weights + detect + track + eval + artifact

# RUN_ID is overridable: `make track RUN_ID=MEASURED-002` writes to its own
# runs/<RUN_ID>/ dir without clobbering the baseline MEASURED-001.
RUN_ID ?= MEASURED-001
RUNS_DIR := runs/$(RUN_ID)

# `docker compose run --rm` so containers don't leak between iterations.
DC = docker compose run --rm pose-tracking
DCROOT = docker compose run --rm --user root pose-tracking

# Marker files (touch'd at end of each successful step).
MK_DATA      := $(RUNS_DIR)/.marker.data
MK_WEIGHTS   := $(RUNS_DIR)/.marker.weights
MK_DETECT    := $(RUNS_DIR)/.marker.detect
MK_TRACK     := $(RUNS_DIR)/.marker.track
MK_EVAL      := $(RUNS_DIR)/.marker.eval

.PHONY: help build rebuild shell smoke data weights detect track eval artifact all clean nuke-volumes

help:
	@echo "Blueberry Lab · pose-tracking · MEASURED-001 pipeline"
	@echo ""
	@echo "Setup:"
	@echo "  make build         Build docker image (one-time, ~15 min)"
	@echo "  make smoke         Verify mmdet3d + nuscenes-devkit import"
	@echo "  make shell         Drop into container shell"
	@echo ""
	@echo "Pipeline:"
	@echo "  make data          Download nuScenes-mini -> named volume (needs NUSCENES_TOKEN env)"
	@echo "  make weights       Download CenterPoint ckpt + SHA-256 verify"
	@echo "  make detect        CenterPoint inference on val split"
	@echo "  make track         AB3DMOT post-processing"
	@echo "  make eval          nuscenes-devkit TrackingEval"
	@echo "  make artifact      Assemble runs/centerpoint-ab3dmot-nusc-mini-MEASURED-001.json"
	@echo "  make all           Run the whole chain"
	@echo ""
	@echo "Reset:"
	@echo "  make clean         Delete this run's markers + intermediate files"
	@echo "  make nuke-volumes  DANGER: remove named volumes (re-downloads everything)"

build:
	docker compose build

rebuild:
	docker compose build --no-cache

shell:
	$(DC) bash

smoke:
	$(DC) python -c "from mmdet3d.apis import init_model; from nuscenes import NuScenes; import filterpy; print('smoke: mmdet3d + nuscenes-devkit + filterpy OK')"

$(RUNS_DIR):
	mkdir -p $(RUNS_DIR)

data: $(MK_DATA)
$(MK_DATA): | $(RUNS_DIR)
	@if [ -z "$$NUSCENES_TOKEN" ]; then echo "ERROR: set NUSCENES_TOKEN env first (https://www.nuscenes.org -> Account -> API tokens)" >&2; exit 1; fi
	$(DC) python algorithm/pose-tracking/src/measured/download_data.py --out /data --version v1.0-mini --token "$$NUSCENES_TOKEN"
	@touch $@

weights: $(MK_WEIGHTS)
$(MK_WEIGHTS): | $(RUNS_DIR)
	$(DC) python algorithm/pose-tracking/src/measured/download_weights.py --out /weights
	@touch $@

detect: $(MK_DETECT)
$(MK_DETECT): $(MK_DATA) $(MK_WEIGHTS)
	$(DC) python algorithm/pose-tracking/src/measured/run_inference.py \
		--data /data --version v1.0-mini --split val \
		--weights $$CENTERPOINT_WEIGHTS \
		--out algorithm/pose-tracking/$(RUNS_DIR)/detections.pkl
	@touch $@

track: $(MK_TRACK)
$(MK_TRACK): $(MK_DETECT)
	$(DC) python algorithm/pose-tracking/src/measured/run_tracking.py \
		--detections algorithm/pose-tracking/$(RUNS_DIR)/detections.pkl \
		--tracks-out algorithm/pose-tracking/$(RUNS_DIR)/tracks.json \
		--bev-out algorithm/pose-tracking/$(RUNS_DIR)/bev-frames.json
	@touch $@

eval: $(MK_EVAL)
$(MK_EVAL): $(MK_TRACK)
	$(DC) python algorithm/pose-tracking/src/measured/run_eval.py \
		--tracks algorithm/pose-tracking/$(RUNS_DIR)/tracks.json \
		--data /data --version v1.0-mini --split val \
		--metrics-out algorithm/pose-tracking/$(RUNS_DIR)/metrics.json
	@touch $@

artifact: $(MK_EVAL)
	$(DC) python algorithm/pose-tracking/src/measured/build_artifact.py \
		--run-dir algorithm/pose-tracking/$(RUNS_DIR) \
		--out algorithm/pose-tracking/runs/centerpoint-ab3dmot-nusc-mini-$(RUN_ID).json

all: artifact

clean:
	rm -rf $(RUNS_DIR)

nuke-volumes:
	@echo "About to remove named volumes — you'll have to re-download nuScenes (~4 GB) and weights."
	@read -p "Proceed? [y/N] " ans; [ "$$ans" = "y" ] && docker volume rm blueberry-pose-tracking-data blueberry-pose-tracking-weights || echo "aborted"
