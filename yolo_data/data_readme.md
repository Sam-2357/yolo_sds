# SDS YOLO Dataset Bundle

This folder contains everything you need to train Ultralytics YOLOv8 on the SeaDronesSee (SDS) full‑resolution dataset from this repo. The layout mirrors the structure expected by YOLO.

```
yolo_data/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── sds_yolo.yaml
├── yolo_base.yaml
├── camera_intrinsics.csv
├── metadata_full_clean.json
└── manifests/
    ├── MANIFEST_full_clean.parquet
    └── MANIFEST_full_meta.parquet
```

## Contents

- `images/`: Copies of every original SDS image (no resizing or padding). Directory split matches the original COCO splits.
- `labels/`: Cleaned YOLO label files (`class x_center y_center width height`, normalized 0–1). Empty `.txt` files are present for test images as required by Ultralytics.
- `sds_yolo.yaml`: Data config pointing at this bundle (`path: .`). Use it directly with `yolo detect/train`.
- `yolo_base.yaml`: Baseline training hyperparameters you can pass via `--cfg`.
- `camera_intrinsics.csv`: Sensor and focal-length metadata for the five known camera payloads (needed later for GSD experiments).
- `manifests/MANIFEST_full_clean.parquet`: Per-image metadata (original dimensions, label counts, class histogram) derived from our cleaning pass.
- `manifests/MANIFEST_full_meta.parquet`: Per-image altitude/pitch values with both primary and fallback metadata fields merged (same content as the JSON export but stored column-wise for analytics).
- `metadata_full_clean.json`: JSON view of the same metadata (per-image telemetry, altitude, headings) for scripts expecting a JSON map.

## Training

```bash
# from your YOLO repo
yolo detect train \ 
  cfg=/path/to/yolo_data/yolo_base.yaml \ 
  data=/path/to/yolo_data/sds_yolo.yaml
```

Ultralytics will handle padding/letterboxing automatically at your chosen `imgsz`. For downscaled or fixed-shape variants, regenerate the corresponding bundles using `scripts/resize_sds.py` or `scripts/snap_shapes.py` before copying.

## Notes

- The images copied here resolved original symlinks, so you can move this directory to another machine without losing references.
- If you plan to compute GSD later, keep `camera_intrinsics.csv` and the manifest; both contain the metadata needed for altitude-based scaling.
