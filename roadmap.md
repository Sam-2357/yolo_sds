# Clean-SDS: Dataset Conversion & Enrichment Roadmap

**Goal**  
Convert the original SeaDronesSee (SDS) data (images + JSON) into a family of reproducible YOLO datasets (full-res + three lower-res variants), with clean labels, richer metadata (sun angle, weather, etc.), and per-image GSD across resolutions to support a low-res model + full-res policy-zoom deployment.

**Principles**
- Each stage is atomic and testable; do not proceed until the prior stage is green.
- All transforms are captured in manifests and are reproducible (no manual edits in place).
- Every dataset variant ships with a `data.yaml`, a `MANIFEST.parquet`, and validation reports.

---

## Repository Pointers (current)

- **Original images**: `data/original_images/{train,val,test}/`
- **Original metadata**: `data/original_metadata/{instances_train.json, instances_val.json, instances_test_nogt.json}`
- **Working/cache**: `tmp/`
- **Derived datasets**: `outputs/yolo/…` (images + labels)
- **Cleaned metadata tables**: `outputs/clean_metadata/{train_clean.csv,val_clean.csv,test_clean.csv}`
- **Reports & logs**: `outputs/reports/`
- **Configs**: `configs/` (e.g., `camera_intrinsics.csv`, `sds_yolo.yaml`)
- **Scripts**: `scripts/` (e.g., `clean_sds.py`)
- **Docs**: `docs/` (this file)

> Notes:
> - `instances_test_nogt.json` is COCO-structured (has `info/licenses/categories/images`) but **no annotations** (as the name suggests). :contentReference[oaicite:0]{index=0}  
> - Train/val JSONs are COCO detection files (images + annotations + categories). :contentReference[oaicite:1]{index=1}

---

## M0 — Data Audit (one-time)

**Purpose**: Freeze the starting point and verify what we actually have before transforming anything.

**Inputs**
- `data/original_images/{train,val,test}/`
- `data/original_metadata/instances_{train,val}.json`
- `data/original_metadata/instances_test_nogt.json`

**Tasks**
1. Enumerate all images per split; compute md5, width/height, and a resolution histogram.
2. Parse each JSON; list counts, category map, and (for train/val) label counts.
3. Cross-check that each JSON image filename resolves to exactly one file on disk (by basename if necessary).

**Outputs**
- `outputs/reports/m0_data_audit.md`
- `outputs/working/MANIFEST_raw.parquet` (columns: `split,image_id,basename,orig_relpath,ext,width_px,height_px,md5,notes`)

**Acceptance tests**
- [ ] All images are readable (0 corrupted files).
- [ ] JSONs parse; categories and image counts look sane.
- [ ] ≥ 99.9% of JSON-referenced images resolve to disk (the rest investigated).

---

## M1 — Canonicalize **test** JSON to compressed `.jpg`

**Purpose**: Align `instances_test_nogt.json` (often authored for uncompressed images) to the compressed `.jpg` files you actually have.

**Inputs**
- `data/original_metadata/instances_test_nogt.json`
- `data/original_images/test/*.jpg`

**Tasks**
1. Build a robust mapping `JSON file_name → actual .jpg` (allow `.png→.jpg`).
2. Probe on-disk `.jpg` to confirm `width/height`; if JSON differs, correct it.
3. Produce a canonical manifest for test images.

**Outputs**
- `outputs/working/MANIFEST_test_canonical.parquet`  
  (`image_id, orig_filename, canonical_basename, jpg_relpath, width_px, height_px, md5, notes`)
- `outputs/working/instances_test_nogt_canonical.json` (same structure, fixed filenames/sizes)
- `outputs/reports/m1_alignment_report.md` (unmatched files, duplicates, size mismatches)

**Acceptance tests**
- [ ] 100% of JSON images resolve to a single `.jpg`.
- [ ] JSON `width/height` match the probed sizes for all rows.
- [ ] No duplicate basenames after canonicalization.

**Definition of Done**  
`instances_test_nogt_canonical.json` + manifest become the **single source of truth** for test.

---

## M2 — Organize **full-resolution** images for YOLO (no resize)

**Purpose**: Make a clean image tree YOLO can read, without changing pixels.

**Inputs**
- `outputs/working/MANIFEST_test_canonical.parquet` (test)
- `data/original_images/{train,val}/` (train/val already match the compressed set)

**Tasks**
- Symlink (or copy) images into:
  - `outputs/yolo/images/train/`
  - `outputs/yolo/images/val/`
  - `outputs/yolo/images/test/`
- Record split & destination path in a new manifest.

**Outputs**
- `outputs/working/MANIFEST_full.parquet`  
  (adds `split,yolo_image_relpath` columns)
- `outputs/reports/m2_image_org_report.md`

**Acceptance tests**
- [ ] Image counts match between original and YOLO trees.
- [ ] No resize took place (sizes unchanged; spot-check md5 when copied).

---

## M3 — Convert COCO labels → YOLO format (full-res)

**Purpose**: Generate YOLO `.txt` labels for **train/val** and empty `.txt` for test (no GT).

**Inputs**
- `data/original_metadata/instances_{train,val}.json` (COCO with annotations) :contentReference[oaicite:2]{index=2}
- `outputs/working/instances_test_nogt_canonical.json` (test, no annotations) :contentReference[oaicite:3]{index=3}
- `outputs/working/MANIFEST_full.parquet`

**Tasks**
1. Build a stable class map (COCO `id→name` ordered by id; drop `ignored`=0).  
2. Convert COCO `bbox[x,y,w,h]` → YOLO `[cls, x_c/W, y_c/H, w/W, h/H]` (clip to bounds).
3. Write empty label files for test images (required by many loaders).

**Outputs**
- `outputs/yolo/labels/{train,val,test}/*.txt`
- `configs/sds_yolo.yaml` (auto-updated with `path`, `train/val/test`, `names`)
- `outputs/working/MANIFEST_full_labels.parquet` (adds `num_boxes,class_hist_json`)

**Acceptance tests**
- [ ] One label file per image across splits (empty for test).
- [ ] All normalized numbers ∈ [0,1]; no zero/negative area boxes.
- [ ] Random overlays for ~100 images saved to `outputs/reports/overlays_full/`.

**Definition of Done**  
The **full-res YOLO dataset** (images + labels + YAML) is trainable by Ultralytics.

---

## M4 — Label/metadata cleaning (full-res)

**Purpose**: Remove or fix problematic labels and unify classes.

**Default rules (tune as needed)**
- Drop boxes with `w<1 px` or `h<1 px` or `area<4 px²` (pre-normalized).
- Clip boxes to image bounds; re-normalize.
- Keep true-negative images unless proven erroneous.
- Canonicalize class names; confirm the category set is consistent across splits.

**Inputs**
- `outputs/working/MANIFEST_full_labels.parquet`
- `outputs/yolo/labels/{train,val}/`

**Outputs**
- `outputs/working/MANIFEST_full_clean.parquet` (`clean_status, dropped_reason,…`)
- Cleaned labels (in place) or `labels_clean/` if immutability preferred
- `outputs/reports/m4_cleaning_report.md` (before/after counts)

**Acceptance tests**
- [ ] No NaNs/inf in label files; all values in range.
- [ ] Box count diffs and per-class diffs reviewed/approved.

---

## M5 — Multi-resolution YOLO variants (three lower-res sets)

**Purpose**: Produce three space/time-efficient training sets; preserve exact mapping back to full-res.

**Design choice**
- **Default**: Fix a **long-side L** per set (e.g., **2048**, **1536**, **1024**), preserve aspect ratio, **no letterbox**.  
  Trainers will still letterbox internally at chosen `imgsz`. This keeps data simple while recording scale precisely.

**Inputs**
- `outputs/working/MANIFEST_full_clean.parquet`
- Full-res images/labels

**Tasks (per L in {2048,1536,1024})**
1. Compute scale `s = L / max(W,H)`.
2. Resize image by `s` (no letterbox) into `outputs/yolo/L{L}/images/...`.
3. Re-write labels using the new `W,H` (since YOLO is normalized, just ensure bounds and epsilon tolerance).
4. Emit `data.yaml` and a manifest with `scale_to_full = 1/s, W_L, H_L`.

**Outputs (per set)**
- `outputs/yolo/L{L}/images/…`
- `outputs/yolo/L{L}/labels/…`
- `outputs/yolo/L{L}/data.yaml`
- `outputs/working/MANIFEST_L{L}.parquet`
- `outputs/reports/m5_L{L}_qa.md` (+ overlays)

**Acceptance tests (per set)**
- [ ] `max(W,H) == L` for all images; aspect preserved.
- [ ] Labels valid in [0,1]; class hist unchanged.
- [ ] Overlays look correct; several random spot checks pass.

---

## M6 — External metadata enrichment (sun angle, weather, etc.)

**Purpose**: Augment each image with contextual features for later experiments.

**Assumptions**
- We can derive `timestamp` and `(lat, lon)` from SDS per-image `meta` (when present); mark rows without these as `enrichment_status='missing_source'`.

**Features to compute/collect**
- `sun_elevation_deg`, `sun_azimuth_deg`
- `weather_{cloud_cover, precip_mm, air_temp_C, wind_mps, visibility_km}` (nearest-hour obs or reanalysis)
- `weather_code` (categorical)
- `moon_phase` (optional)

**Inputs**
- `outputs/clean_metadata/{train_clean.csv,val_clean.csv,test_clean.csv}`
- Any EXIF/sidecars if available

**Outputs**
- `outputs/working/METADATA_enriched.parquet` (join key = `image_id`)
- `outputs/reports/m6_enrichment_coverage.md` (coverage %, provenance)

**Acceptance tests**
- [ ] ≥ target % enriched (to be set once we see coverage).
- [ ] Units/angles consistent and documented.

---

## M7 — Per-image GSD (full-res + derived resolutions)

**Purpose**: Attach ground sample distance to each image/resolution using altitude & intrinsics when known.

**Method**
- If sensor geometry known:  
  \( \text{GSD}_{full} \approx \frac{H_{AGL} \cdot \text{pixel\_size}}{f} \)  (or equivalent sensor-width formulation).
- For each lower-res set with scale `s` relative to full:  
  \( \text{GSD}_{L} = \text{GSD}_{full} / s \).

**Inputs**
- `configs/camera_intrinsics.csv` (fill as you learn more)
- `outputs/working/MANIFEST_full_clean.parquet` (needs `AGL` or HAT+offset)
- `outputs/working/MANIFEST_L{L}.parquet` (scale factors)

**Outputs**
- `outputs/working/GSD.parquet` (image_id, GSD_full, GSD_L2048, GSD_L1536, GSD_L1024, method, notes)
- `outputs/reports/m7_gsd_report.md` (distribution, sanity checks)

**Acceptance tests**
- [ ] No negative/zero GSD values.
- [ ] `GSD_L ≈ GSD_full / s` within tolerance.

---

## M8 — Packaging, versioning, final QA

**Purpose**: Make each dataset variant drop-in usable for training and policy-zoom experiments.

**Outputs (per variant: `full`, `L2048`, `L1536`, `L1024`)**
- `outputs/yolo/<variant>/images/...`
- `outputs/yolo/<variant>/labels/...`
- `outputs/yolo/<variant>/data.yaml`
- `outputs/yolo/<variant>/README.md` (how to use, class map, stats)
- `outputs/reports/<variant>_final_qa.md`
- `docs/DATASET_INDEX.md` (lists all variants, sizes, hashes)

**Acceptance tests**
- [ ] Ultralytics loads each `data.yaml` without error.
- [ ] Image/label file parity (counts match; no missing).
- [ ] Manifests and reports committed; tags created.

**Versioning**
- Dataset tags: `clean-sds-vX.Y-<variant>` (e.g., `v0.1-L1536`).
- Keep manifests immutable; re-runs bump version.

---

## Cross-cutting conventions

**YOLO contract**
- One `.txt` per image; empty file allowed.
- Normalized floats in `[0,1]`, format: `class x_center y_center width height`.
- Basenames match exactly between `images/` and `labels/`.
- `configs/sds_yolo.yaml` reflects the final class list and paths.

**Manifests (minimum columns)**
- Identity: `image_id, split, canonical_basename`
- Paths: `source_relpath, yolo_image_relpath`
- Geometry: `width_px, height_px`
- Label stats: `num_boxes, class_counts_json`
- Scaling: `scale_from_full, scale_to_full`
- Enrichment: `sun_elevation_deg, cloud_cover, …`
- GSD: `gsd_full, gsd_variant, gsd_method`
- QA: `clean_status, issues, md5`

**QA utilities reused across stages**
- File parity checks
- Label bounds checks
- Random overlay thumbnails (per split/variant)
- Resolution & class histograms
- Manifest schema validation

**Defaults (can change later)**
- Lower-res long-sides: **2048**, **1536**, **1024**
- No letterbox during dataset creation (simple rescale); trainers can letterbox internally
- Preserve aspect ratio
- Keep true negatives (empty labels) unless proven erroneous

---

## Risks & mitigations

- **Filename drift / duplicates** → canonicalize via manifests; fail fast on collisions.  
- **Mixed or missing time/geo** → record `enrichment_status`; don’t block pipeline; enrich opportunistically.  
- **Tiny / edge boxes** → enforce cleaning rules; record drops with reasons.  
- **Storage growth** → prefer symlinks; if copying, fix JPEG quality; record sizes in `docs/DATASET_INDEX.md`.

---

## Progress tracker

> Mark items as complete; link reports as they land.

### M0 — Data Audit
- [ ] Readability check (images & JSON)
- [ ] `outputs/working/MANIFEST_raw.parquet`
- [ ] `outputs/reports/m0_data_audit.md`

### M1 — Canonicalize Test
- [ ] Mapping JSON → `.jpg` complete
- [ ] `MANIFEST_test_canonical.parquet`
- [ ] `instances_test_nogt_canonical.json`
- [ ] `m1_alignment_report.md`

### M2 — Full-Res Images Organized
- [ ] Images mirrored to `outputs/yolo/images/{train,val,test}`
- [ ] `MANIFEST_full.parquet`
- [ ] `m2_image_org_report.md`

### M3 — YOLO Labels (Full-Res)
- [ ] `outputs/yolo/labels/{train,val,test}`
- [ ] `configs/sds_yolo.yaml`
- [ ] Overlays + QA report

### M4 — Cleaning
- [ ] `MANIFEST_full_clean.parquet`
- [ ] Cleaning report

### M5 — Lower-Res Variants
- [ ] L2048 images+labels+yaml+QA
- [ ] L1536 images+labels+yaml+QA
- [ ] L1024 images+labels+yaml+QA

### M6 — Enrichment
- [ ] `METADATA_enriched.parquet`
- [ ] Coverage report

### M7 — GSD
- [ ] `GSD.parquet`
- [ ] GSD report

### M8 — Packaging & Final QA
- [ ] Per-variant README + final QA
- [ ] `docs/DATASET_INDEX.md`
- [ ] Tags created

---

## Immediate next step

Start with **M0 (Audit)** and **M1 (Canonicalize Test)**. When M1 is green, proceed to M2/M3 (order flexible), then M4. Only after M4 should we generate the lower-res variants (M5) and proceed to enrichment (M6) and GSD (M7).
