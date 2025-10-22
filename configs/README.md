# Configs Overview

This directory holds configuration files shared across the SDS cleaning and training workflow.

## Files

| File | Purpose |
|------|---------|
| `camera_intrinsics.csv` | Sensor and focal-length metadata for the known camera payloads (Hasselblad L1D-20c, Sony UMC-R10C, MicaSense RedEdge-MX, DJI Zenmuse X5, DJI Zenmuse XT2). |
| `sds_yolo.yaml` | Dataset definition used by Ultralytics YOLO (full-resolution images). Points to `outputs/yolo/images/{train,val,test}/` and enumerates the five detection classes. |
| `yolo_base.yaml` | Default training hyperparameters (epochs, optimizer, augmentations, etc.). Consume with `yolo detect/train cfg=configs/yolo_base.yaml`. |
| `sds_yolo_L{L}.yaml` | Dataset definitions for downscaled variants (long-side 2048/1536/1024). |
| `sds_yolo_SNAP_{HxW}.yaml` | Dataset definitions for fixed-shape SNAP variants (stride-friendly rectangles). |

## Regeneration

- `sds_yolo.yaml` is produced/updated by `scripts/convert_coco_to_yolo.py`. When generating scaled datasets (M5), `scripts/resize_sds.py` creates `sds_yolo_L{L}.yaml`. For stride-friendly SNAP sets, run `scripts/snap_shapes.py` to emit `sds_yolo_SNAP_{HxW}.yaml`.
- `camera_intrinsics.csv` was derived from the SDS paper/spec sheets. Update if new payloads are introduced.
- `yolo_base.yaml` is a hand-maintained template. Clone/tweak it per experiment as needed.

## Notes / TODO

- Add downscaled dataset configs (e.g., `sds_yolo_L2048.yaml`) once M5 produces the resized variants.
- Consider splitting hyperparameters per resolution or experiment if the defaults diverge.
