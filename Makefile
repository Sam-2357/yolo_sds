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

