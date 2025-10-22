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

# Run your cleaning pipeline with sensible defaults (edit flags if needed)
run:
	python scripts/clean_sds.py \
		--images-root data/original_images \
		--metadata-root data/original_metadata \
		--out-root outputs \
		--camera-csv configs/camera_intrinsics.csv \
		--write-yolo \
		--write-clean-metadata \
		--report

# -------- YOLOv8 (Ultralytics) helpers --------

# Train YOLOv8s on full-resolution dataset
# Usage: make yolo-train [E=60 B=16 SZ=1536] [NAME=sds_yolov8s_full]
yolo-train:
	E?=60; B?=16; SZ?=1536; NAME?=sds_yolov8s_full; \
	yolo detect train \
	  data=configs/sds_yolo.yaml \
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
	  data=configs/sds_yolo.yaml \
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
