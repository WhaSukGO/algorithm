# Blueberry Lab · image-registration Makefile.
#
# Per-mission usage:
#   make build              # one-time, ~3 min (CPU-only, light)
#   make smoke              # confirm torch+SimpleITK import
#   make data               # generate 5 standard fixtures into data/
#   make eval MISSION=M-002 # run mission's oracle vs SimpleITK comparison
#   make shell              # drop into container
#
# Each mission writes its own runs/MEASURED-*.json under
# missions/M-NNN/runs/ — never under the pillar root.

MISSION ?= M-002
RUN     ?= MEASURED-001

DC = docker compose run --rm image-registration

.PHONY: help build rebuild shell smoke data eval eval-with-viz clean

help:
	@echo "image-registration pillar (v3, CPU-only)"
	@echo ""
	@echo "  make build                                Build CPU torch + SimpleITK image (~3 min)"
	@echo "  make smoke                                Verify imports"
	@echo "  make data                                 Generate 5 standard fixtures into data/"
	@echo "  make eval MISSION=M-NNN                   Run that mission's oracle eval (JSON to stdout)"
	@echo "  make eval-with-viz MISSION=M-NNN RUN=MEASURED-NNN"
	@echo "                                            Same, plus save the JSON to missions/MISSION/runs/RUN.json"
	@echo "                                            AND sidecar PNGs (moving/our_warped/oracle_warped/fixed + diffs)"
	@echo "                                            consumed by the frontend RegistrationBeforeAfter component."
	@echo "  make shell                                Drop into container shell"
	@echo "  make clean                                Wipe data/*"

build:
	docker compose build

rebuild:
	docker compose build --no-cache

shell:
	$(DC) bash

smoke:
	$(DC) python -c "import torch; import SimpleITK as sitk; import matplotlib; print(f'torch={torch.__version__} sitk={sitk.Version_VersionString()} mpl={matplotlib.__version__} OK')"

data:
	$(DC) python tests/generate_fixtures.py --out data/

eval:
	$(DC) python tests/eval_vs_simpleitk.py \
		--mission $(MISSION) \
		--data data/ \
		--strict --json

# One-shot: run the oracle and persist both the JSON artifact AND the
# sidecar PNGs the frontend reads.  Defaults: MISSION=M-002, RUN=MEASURED-001.
# `sh -c` is required because the shell redirect `>` is parsed inside the
# container, not by `docker compose run`.
eval-with-viz:
	$(DC) sh -c "python tests/eval_vs_simpleitk.py \
		--mission $(MISSION) --data data/ --strict --json \
		--save-images missions/$(MISSION)/runs/$(RUN) \
		> missions/$(MISSION)/runs/$(RUN).json"

clean:
	rm -f data/*.png data/*.nii.gz data/MANIFEST.json
