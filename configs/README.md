# Configs Overview

This directory holds configuration files shared across the SDS workflow. For this paper, only the full‑resolution dataset is in scope.

## Files

| File | Purpose |
|------|---------|
| `camera_intrinsics.csv` | Sensor and focal-length metadata for the known camera payloads (Hasselblad L1D-20c, Sony UMC-R10C, MicaSense RedEdge-MX, DJI Zenmuse X5, DJI Zenmuse XT2). |
| `yolo_base.yaml` | Default training hyperparameters (epochs, optimizer, augmentations, etc.). Optional; you can also train via CLI flags or the Python API. |

Note: The authoritative dataset YAML is bundled with the dataset at `data/sds_yolo.yaml`.

## Regeneration

- The dataset YAML used for training is maintained with the dataset bundle at `data/sds_yolo.yaml`.
- `camera_intrinsics.csv` was derived from the SDS paper/spec sheets. Update if new payloads are introduced.
- `yolo_base.yaml` is a hand-maintained template. Clone/tweak it per experiment as needed.

## Notes

- This paper does not use downscaled or SNAP variants; related YAMLs have been removed for clarity.

