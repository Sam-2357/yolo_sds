# Makefile (in clean_sds/)

# Format all Python files in scripts/ with Black
format:
	black scripts

# Lint Python files with Ruff (fast linter)
lint:
	ruff check scripts

# Install project dependencies
install:
	pip install --upgrade pip setuptools wheel
	pip install -r requirements.txt
	pip install black ruff pre-commit

# Set up pre-commit hooks (optional)
hooks:
	pre-commit install

## (Removed) cleaning pipeline target
# Previous data-cleaning pipeline has been retired for the paper.
# Use the prepared dataset under `data/` and YOLO targets below.

# -------- YOLOv8 (Ultralytics) helpers --------

# Train YOLOv8s on full-resolution dataset
# Usage: make yolo-train [E=60 B=16 SZ=1536] [NAME=sds_yolov8s_full]
yolo-train:
	E?=60; B?=16; SZ?=1536; NAME?=sds_yolov8s_full; \
	yolo detect train \
	  data=data/sds_yolo.yaml \
	  model=yolov8s.pt \
	  imgsz=$$SZ \
	  epochs=$$E \
	  batch=$$B \
	  workers=8 \
	  device=0 \
	  project=runs \
  name=$$NAME

# Validate a trained checkpoint on the val split
# Usage: make yolo-val WEIGHTS=runs/detect/NAME/weights/best.pt
yolo-val:
	@if [ -z "$$WEIGHTS" ]; then \
		echo "Set WEIGHTS to the path of a .pt checkpoint (e.g., runs/detect/sds_yolov8s_full/weights/best.pt)"; \
		exit 1; \
	fi
	yolo detect val \
	  data=data/sds_yolo.yaml \
	  model=$$WEIGHTS \
	  device=0

# Run predictions on a folder or video with a trained checkpoint
# Usage: make yolo-predict WEIGHTS=... SRC=path/to/images_or_video
yolo-predict:
	@if [ -z "$$WEIGHTS" ] || [ -z "$$SRC" ]; then \
		echo "Usage: make yolo-predict WEIGHTS=path/to/best.pt SRC=path/to/images_or_video"; \
		exit 1; \
	fi
	yolo detect predict \
	  model=$$WEIGHTS \
	  source=$$SRC \
	  device=0 \
  save=True

# Generate GSD overlays for Hasselblad (Mavic) frames only
# Usage: make gsd-overlays [N=200 OUT=outputs/gsd_overlays_varbins]
gsd-overlays:
	N?=200; OUT?=outputs/gsd_overlays_varbins; \
	python scripts/gsd_batch_overlays.py \
	  --metadata data/metadata_full_clean.json \
	  --images data/images \
	  --out-dir $$OUT \
	  --n $$N \
	  --camera-model "Hasselblad L1D-20c" \
	  --drone-model mavic \
	  --f-mm 10.26 --sensor-w-mm 13.2 --sensor-h-mm 8.8
