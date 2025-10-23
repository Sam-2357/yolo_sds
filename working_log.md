# Working Log

This log condenses the roadmap reports so we can track milestone outputs without juggling multiple files.

---

## M0 — Data Audit (complete)

**Scope & inventory**
- Confirmed dataset layout: flat `train/val/test` folders under `data/original_images/` (all JPG) and COCO metadata under `data/original_metadata/`.
- Image counts match JSON entries (8 930 train / 1 547 val / 3 750 test). Annotations: 57 760 train / 9 630 val / 0 test.
- Built `outputs/working/MANIFEST_raw.parquet` with MD5, dimensions, and resolution histogram; zero unreadable files.

**Schema & consistency**
- COCO structure is sound: unique image/annotation IDs, valid `[x,y,w,h]` boxes, positive areas.
- Category map shared across splits: `ignored(0)` (unused), `swimmer(1)`, `boat(2)`, `jetski(3)`, `life_saving_appliances(4)`, `buoy(5)`.
- Divergences: `test` stores `source` as a string vs dict in train/val; timestamps (`date_time`) blank for 17 % of train/val and all test entries; `frame` key only present for video-derived images.

**File presence & duplicates**
- Train/val JSON filenames resolve cleanly to disk.
- Test JSON references `.png` but every basename has a `.jpg` counterpart; flagged for canonicalization (handled in M1).
- No duplicate filenames within or across splits.

**Label quality snapshot**
- Class mix: swimmers dominate (64 %), boats 22–23 %, jetski 4 %, life-saving appliances and buoys <8 %.
- Box stats: 37.7 % (train) / 30.8 % (val) smaller than 32×32; no boxes exceed half-image area; per-image count 1–16 (avg ≈6).
- No extreme aspect ratios (<0.1 or >10); “ignored” class has zero annotations.

| Split | Class                   | Count  | Percent |
|-------|------------------------ |--------|---------|
| train | swimmer                 | 37 096 | 64.2 %  |
| train | boat                    | 13 022 | 22.5 %  |
| train | jetski                  | 2 330  | 4.0 %   |
| train | life_saving_appliances  | 923    | 1.6 %   |
| train | buoy                    | 4 389  | 7.6 %   |
| val   | swimmer                 | 6 206  | 64.4 %  |
| val   | boat                    | 2 214  | 23.0 %  |
| val   | jetski                  | 320    | 3.3 %   |
| val   | life_saving_appliances  | 330    | 3.4 %   |
| val   | buoy                    | 560    | 5.8 %   |

**Temporal / geospatial coverage**
- Train/val: ~83 % images have `image.date_time`; ~65 % include full telemetry (`meta.datetime(utc)`, GPS, velocities, gimbal angles).
- Test: timestamps/GPS absent; 56 % retain partial telemetry (altitude/speed/heading).
- Values fall within expected ranges (lat 47.67°–53.72° N, lon 7.16°–9.27° E, altitude ≤132 m, speed ≤14 m/s).
- Only Hasselblad L1D‑20c (`mavic`) frames (~8.2 k images) carry complete altitude and gimbal metadata; Trinity (Sony UMC‑R10C, MicaSense RedEdge) images lack telemetry entirely.

| Field                        | Train (%) | Val (%) | Test (%) |
|------------------------------|-----------|---------|----------|
| image.date_time              | 82.6      | 83.3    | 0.0      |
| meta.datetime(utc)           | 64.9      | 66.6    | 0.0      |
| meta.latitude                | 64.9      | 66.6    | 0.0      |
| meta.longitude               | 64.9      | 66.6    | 0.0      |
| meta.height_above_takeoff(m) | 64.9      | 66.6    | 56.3     |
| meta.speed(m/s)              | 64.9      | 66.6    | 56.3     |
| meta.compass_heading(deg)    | 64.9      | 66.6    | 56.3     |
| meta.gimbal_heading(deg)     | 64.9      | 66.6    | 56.3     |

| Split | Altitude band | Images | Percent |
|-------|---------------|--------|---------|
| train | <20 m         | 1 940  | 33.4 %  |
| train | 20–40 m       | 1 917  | 33.1 %  |
| train | 40–60 m       | 1 445  | 24.9 %  |
| train | 60–80 m       | 383    | 6.6 %   |
| train | ≥80 m         | 115    | 2.0 %   |
| val   | <20 m         | 257    | 25.0 %  |
| val   | 20–40 m       | 415    | 40.3 %  |
| val   | 40–60 m       | 235    | 22.8 %  |
| val   | 60–80 m       | 53     | 5.1 %   |
| val   | ≥80 m         | 70     | 6.8 %   | 
| test  | <20 m         | 502    | 23.8 %  |
| test  | 20–40 m       | 1 056  | 50.0 %  |
| test  | 40–60 m       | 425    | 20.1 %  |
| test  | 60–80 m       | 114    | 5.4 %   |
| test  | ≥80 m         | 14     | 0.7 %   |

| Split | Gimbal pitch band | Imgs  | Percent|
|-------|-------------------|-------|--------|
| train | <0°               | 200   | 3.4 %  |
| train | 0–15°             | 722   | 12.4 % |
| train | 15–30°            | 1757  | 30.3 % |
| train | 30–45°            | 1903  | 32.8 % |
| train | 45–60°            | 511   | 8.8 %  |
| train | >60°              | 707   | 12.2 % |
| val   | <0°               | 6     | 0.6 %  |
| val   | 0–15°             | 119   | 11.6 % |
| val   | 15–30°            | 217   | 21.1 % |
| val   | 30–45°            | 397   | 38.5 % |
| val   | 45–60°            | 137   | 13.3 % |
| val   | >60°              | 154   | 0.3 %  |
| test  | 0–15°             | 225   | 10.7 % |
| test  | 15–30°            | 419   | 19.8 % |
| test  | 30–45°            | 711   | 33.7 % |
| test  | 45–60°            | 496   | 23.5 % |
| test  | >60°              | 254   | 12.0 % |

**Key gaps noted**
- Empty configs (`configs/camera_intrinsics.csv`, `configs/sds_yolo.yaml`) and pipeline stub (`scripts/clean_sds.py`).
- `outputs/clean_metadata/*.csv` placeholders empty.
- Test metadata needed `.png→.jpg` reconciliation (M1).
- Ground sampling distance (GSD) estimates should be restricted to the Hasselblad L1D‑20c subset, which is the only camera with confirmed intrinsics **and** complete telemetry; Trinity payloads remain telemetry-null and Matrice 210 payloads are not yet disambiguated.

Artifacts: `outputs/reports/m0_data_audit.md`, scoped subreports in `outputs/reports/data_audit_*.md`.

---

## M1 — Canonicalize Test JSON (complete)

- `scripts/canonicalize_test.py` mapped every `instances_test_nogt.json` entry to the actual `.jpg` on disk, verifying readability, recomputing dimensions/MD5, and logging extension changes.
- Produced `outputs/working/MANIFEST_test_canonical.parquet`, `outputs/working/instances_test_nogt_canonical.json`, and `outputs/reports/m1_alignment_report.md`.
- 3 750 `.png` → `.jpg` fixes, no missing/unreadable files, no size adjustments, basenames remain unique. Canonical JSON+manifest now the single source of truth for test.

---

## M2 — Full-Resolution Image Organization (complete)

- `scripts/organize_full_images.py` symlinked the canonical images into `outputs/yolo/images/{train,val,test}/` (8 930 / 1 547 / 3 750), preserving pixels and saving space.
- `outputs/working/MANIFEST_full.parquet` records split, original path, YOLO path, dimensions, MD5, and `materialization_mode=symlink` for traceability.
- `outputs/reports/m2_image_org_report.md` confirms counts per split and provides sample mappings; spot MD5 checks match originals.
- Config scaffolding seeded in `configs/`: `sds_yolo.yaml` now carries `nc`/`names`, `yolo_base.yaml` captures baseline training hyperparameters, and `configs/README.md` documents the directory layout.

---

## M3 — COCO → YOLO Labels (full-res) (complete)

- `scripts/convert_coco_to_yolo.py` built YOLO `.txt` labels for train/val (empty files for test), clipping boxes to image bounds and normalizing to `[0,1]`.
- Updated class map (ordered: swimmer, boat, jetski, life_saving_appliances, buoy) and wrote `configs/sds_yolo.yaml`.
- `outputs/working/MANIFEST_full_labels.parquet` augments the full manifest with label paths, box counts, and per-image class histograms.
- Rendered 100 random overlay QA images to `outputs/reports/overlays_full/` for manual inspection.
- Label totals preserved: 57 760 train / 9 630 val boxes; test remains annotation-free.
- Camera-to-image certainty: `mavic` frames (3840×2160) map to Hasselblad L1D‑20c and carry full telemetry; Trinity high-res (≥5456×3632) map to Sony UMC‑R10C (no telemetry); Trinity low-res (~1230×933) map to MicaSense RedEdge-MX (no telemetry). Matrice 210 footage still ambiguous between Zenmuse X5 and XT2.

---

## M4 — Label Cleaning (full-res) (complete)

- Implemented `scripts/clean_sds.py`, which filters bounding boxes based on per-image pixel dimensions (width/height ≥ 1 px and area ≥ 4 px² by default) and writes cleaned labels to `outputs/yolo/labels_clean/{split}/`.
- Generated `outputs/working/MANIFEST_full_clean.parquet` with cleaned counts (`num_boxes_clean`, `dropped_boxes`, `class_hist_clean_json`) and a summary report in `outputs/reports/m4_cleaning_report.md`.
- Current thresholds did not drop any boxes (no annotations fell below the 1 px rule), confirming the dataset already satisfies the minimum-size criteria.

---

## M5 — Multi-resolution YOLO variants (complete)

- Added `scripts/resize_sds.py`, which downsamples imagery to long sides {2048, 1536, 1024} without upscaling and copies cleaned labels.
- Produced manifests `outputs/working/MANIFEST_L{L}.parquet` with resized dimensions and scale factors (`scale_to_full` for future metadata joins).
- Generated QA overlays (`outputs/reports/m5_L{L}_qa/`) to visually validate label alignment at each resolution.
- Created dataset configs `configs/sds_yolo_L2048.yaml`, `configs/sds_yolo_L1536.yaml`, and `configs/sds_yolo_L1024.yaml` pointing to the new trees so Ultralytics can train on any variant.

---

## M5 (SNAP) — Stride-friendly fixed-shape datasets (added)

- Implemented `scripts/snap_shapes.py` to snap images to a small set of rectangular, stride-multiple shapes without upscaling (16:9: 1152×2048, 864×1536, 576×1024 and portrait counterparts; 3:2: 1024×1536; 2:3: 1536×1024).
- Per image, pick the largest target shape that fits (no up-resize). If none fit, keep original dims and mark `upscale_needed=true` in the SNAP manifest.
- Wrote per-shape manifests `outputs/working/MANIFEST_SNAP_{HxW}.parquet`, per-shape datasets under `outputs/yolo/SNAP/{HxW}/`, and configs `configs/sds_yolo_SNAP_{HxW}.yaml` for fixed-shape training/inference (e.g., Nano TensorRT engines).
- Exported small QA samples to `outputs/reports/m5_snap_{HxW}_qa/` for quick visual verification.

---

## Key Metrics Snapshot

| Split | Images | Percent |
|-------|--------|---------|
| train | 8 930  | 62.8 %  |
| test  | 3 750  | 26.4 %  |
| val   | 1 547  | 10.9 %  |

| Split | Resolution | Images | Percent |
|-------|------------|--------|---------|
| train | 3840×2160  | 5 800  | 64.9 %  |
| train | 1920×1080  | 1 576  | 17.6 %  |
| train | 5456×3632  | 860    | 9.6 %   |
| train | 3632×5456  | 282    | 3.2 %   |
| train | 1230×933   | 126    | 1.4 %   |
| val   | 3840×2160  | 1 030  | 66.6 %  |
| val   | 1920×1080  | 258    | 16.7 %  |
| val   | 5456×3632  | 149    | 9.6 %   |
| val   | 3632×5456  | 47     | 3.0 %   |
| val   | 1231×933   | 20     | 1.3 %   |
| test  | 3840×2160  | 2111   | 56.3 %  |
| test  | 1920×1080  | 791    | 21.1 %  |
| test  | 5456×3632  | 476    | 12.7 %  |
| test  | 3632×5456  | 142    | 3.8 %   |
| test  | 1231×933   | 77     | 2.1 %   |

- **Class totals (train/val):** swimmer 37 096 / 6 206; boat 13 022 / 2 214; jetski 2 330 / 320; life_saving_appliances 923 / 330; buoy 4 389 / 560.
- **Telemetry coverage:** train/val ~83 % timestamps, ~65 % full telemetry; test 0 % timestamps/GPS, 56 % partial telemetry.

### Horizon bias sampling prep (2025‑10‑22)
- Counted the Mavic + Hasselblad frames with telemetry: 8 170 total; limiting to train/val with altitude and gimbal pitch leaves 5 885 candidates (train 4 954, val 931).
- Pilot run (40 annotated overlays) gave pitch correction standard deviation σ≈1.92°. Used the normal‑approx sample size formula `n ≈ (Z·σ / E)²` with Z=1.96 (95 % confidence) and E=0.2° → raw n≈348. Applied finite population correction `n_adj = n / (1 + (n-1)/N)` with N=5 885 → target n≈335 annotated frames for ±0.2° tolerance.
- Expanded `scripts/horizon_analysis.py` to:
  * auto-compute sample size (unless overridden) using the parameters above;
  * sample only train/val Mavic + Hasselblad frames with altitude/pitch metadata and confirmed predicted horizons;
  * write outputs to a fresh timestamped directory if the target exists;
  * emit `diagnostics.csv`, `horizon_measurements.csv`, and a new `analysis_summary.json` containing mean/median/std residuals plus a least-squares fit `delta ≈ intercept + slope·pitch` (with R²);
  * print how many candidates were checked vs. eligible (predicted horizon in view).
- Updated `notebooks/horizon_bias_analysis.ipynb` with histogram/group stats and a “what-if” pitch bias cell, plus added `docs/normal_distribution_sampling.md` explaining the sampling math for the thesis.
- Next step: run the refreshed annotator on the auto-sized sample (≈335 frames), record true horizons, then use the notebook + `analysis_summary.json` to compare constant vs. pitch-dependent corrections before finalizing the bias used during GSD runs.

---

## Outstanding Gaps / Next Actions
1. Wire configuration plumbing into the workflow: integrate `scripts/resize_sds.py`/`scripts/clean_sds.py` into automation (e.g., Makefile targets) and keep dataset YAMLs in sync after future reruns.
2. Establish telemetry strategy: baseline models ignore metadata; future experiments will add GSD using only the Hasselblad L1D‑20c subset (the only camera with reliable altitude/gimbal telemetry) and compare performance before considering imputation or enrichment.
3. Validate multi-resolution adoption: confirm training scripts consume the new `sds_yolo_L*.yaml` configs and capture performance deltas vs. full-res.
4. Transition any downstream consumers to the canonical manifests (`MANIFEST_test_canonical`, `MANIFEST_full`, `MANIFEST_full_labels`) to avoid touching raw metadata.
5. Implement GSD computation only for Hasselblad L1D‑20c imagery once the pipeline is in place; backlog Trinity/Matrice GSD until telemetry or payload resolution is available.

---

## Reference Artifacts
- Raw manifest: `outputs/working/MANIFEST_raw.parquet`
- Test canonical manifest & JSON: `outputs/working/MANIFEST_test_canonical.parquet`, `outputs/working/instances_test_nogt_canonical.json`
- Full-res image manifest: `outputs/working/MANIFEST_full.parquet`
- Full-res label manifest: `outputs/working/MANIFEST_full_labels.parquet`
- Cleaned label manifest: `outputs/working/MANIFEST_full_clean.parquet`
- Resized manifests: `outputs/working/MANIFEST_L{2048,1536,1024}.parquet`
- YOLO config: `data/sds_yolo.yaml`
- Resized dataset configs: removed (not used for this paper)
- QA overlays: `outputs/reports/overlays_full/`
- Portable training bundle: `data/` (images, cleaned labels, data YAML, intrinsics, manifest, README)
- JSON metadata export: `data/metadata_full_clean.json` (for GSD pipeline compatibility)
- Extended meta manifest: `data/manifests/MANIFEST_full_meta.parquet` (altitude/pitch with fallback fields)
