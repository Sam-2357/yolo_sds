# Chapter X — Dataset Preparation, GSD Computation, and Horizon‑Bias Calibration

This chapter documents the end‑to‑end process used to prepare the SeaDronesSee (SDS) dataset at full resolution, compute ground sampling density (GSD) per image, and calibrate a sensor‑specific horizon bias in the onboard telemetry. The goal is to ensure that the GSD signal we feed into downstream learning is physically meaningful and not distorted by telemetry drift.

The work lives in this repository and is reproducible using the provided scripts and notebook:
- Notebook: `notebooks/horizon_bias_analysis.ipynb`
- Scripts: `scripts/horizon_analysis.py`, `scripts/inspect_mission_outliers.py`, `scripts/view_flagged_overlays.py`
- Consolidated outputs for analysis: `outputs/gsd_overlays_mavic_sample_run1/`

## 1. Overview and Motivation

SDS imagery spans multiple drones and cameras. Our paper focuses on the Mavic + Hasselblad L1D‑20c payload because it has usable altitude and gimbal telemetry needed for per‑image GSD. Initial overlays revealed a systematic offset between predicted and true horizons that grows with gimbal pitch. If uncorrected, GSD derived from this telemetry is biased, which in turn can harm training that relies on scale.

We therefore:
1) prepared a clean, full‑resolution YOLOv8‑ready dataset; 2) derived a geometric method for per‑image GSD; 3) measured horizon residuals via annotation; and 4) calibrated a pitch‑dependent correction to the telemetry before computing GSD.

## 2. Dataset Preparation (Full‑Resolution, YOLOv8‑Ready)

- Images and labels: `data/images/{train,val,test}` and `data/labels/{train,val,test}` (all `.jpg`).
- Dataset YAML: `data/sds_yolo.yaml` (Ultralytics format; `path: .`).
- Camera intrinsics & metadata manifest: `data/camera_intrinsics.csv`, `data/metadata_full_clean.json`, `data/manifests/*`.
- Ultralytics integration: training helpers in the `Makefile` and `scripts/yolo_train.py`.

Key preparation steps (summarised):
- Converted original COCO annotations to YOLO labels (one `.txt` per image; test has empty files as required by YOLO).
- Canonicalised filenames, verified image integrity, and wrote manifests with image size and telemetry.
- Consolidated the dataset under `data/` and removed downscaled variants to keep the scope strictly full‑resolution.

## 3. Per‑Image GSD Computation (Geometry)

We compute local sampling metrics from pinhole geometry using metadata and camera intrinsics:
- Intrinsics K are built from focal length and sensor size (`camera_intrinsics.csv`), scaled to the image width/height.
- Orientation is built from yaw, DJI‑convention pitch (0° = horizon, −90° = nadir), and optional roll to form camera‑to‑world rotation `R_wc`.
- For pixel `(u,v)`, the world ray is `d = M · [u, v, 1]^T` where `M = R_wc · (F · K⁻¹)`, with `F` flipping the image `v` axis to world up.
- We sample a grid of pixel centers using variable‑height vertical bins (denser near the horizon) and compute the Jacobian to get:
  - `g_u, g_v` in m/px (horizontal/vertical local sampling), and
  - `A` in m²/px (local pixel area).

The analysis/overlay pipeline is implemented in `scripts/gsd_batch_overlays.py` and reused by `scripts/horizon_analysis.py` to draw grid/rulers and the predicted horizon.

## 4. Measuring Horizon Residuals (Annotation Campaign)

### 4.1 Pilot and Sample Size
- Population (Mavic + Hasselblad, train/val with altitude + pitch): N = 5 885 images.
- Pilot σ ≈ 1.92° (pitch correction) led to n ≈ 335 for ±0.2° at 95 % confidence (with finite‑population correction). See `docs/normal_distribution_sampling.md` for the derivation.

### 4.2 Tooling and Protocol
- Script: `scripts/horizon_analysis.py` generates overlays and launches an annotator. A padded top/bottom band lets the annotator place a “virtual” horizon when it lies above the frame edge.
- Status controls: save (`s`), skip (`n`), flag (`f`), reset (`r`), quit (`q`).
- Consolidated results: `outputs/gsd_overlays_mavic_sample_run1/horizon_measurements.csv` and `diagnostics.csv`.

### 4.3 Sample and Summary
- Annotated frames: 438 (out of 444 total rows; 4 skipped, 2 unannotated at cut‑off).
- Residual δ = (actual − predicted horizon center), in px:
  - mean −103.9 px, median −98.5 px, σ ≈ 125.5 px, mean |δ| ≈ 113.4 px.
- Pitch correction (deg), per‑frame from the Jacobian: mean −2.17°, median −2.07°.
- Correlation: `corr(δ, pitch)` dominates altitude or speed, confirming pitch is the primary driver.

Figures/tables: see notebook sections “Distribution of horizon pixel error”, “Delta by pitch bins”, “Correlation matrix”, and the residual histograms under “Bias model comparison”.

## 5. Calibrating Telemetry (Horizon‑Bias Correction)

We tested three bias models using the annotated set. Residuals are recomputed as
`δ_after = δ − slope_px_per_deg · bias_model(pitch)`.

- Constant (global) bias: use median pitch correction (≈ −2.07°). Simple, but under‑corrects high angles and over‑corrects hovers.
- Piecewise bias: apply the median correction per pitch bin (derived from the pitch‑bin table). Typical medians observed:
  - 0–5°: ~ −0.5°, 5–10°: ~ −1.1°, 10–15°: ~ −2.1°, 15–20°: ~ −2.8°, 20–25°: ~ −3.1°.
- Linear bias: fit `δ ≈ intercept + slope · pitch` and back out a per‑frame bias via the local Jacobian. The fit explains ~18–25 % of variance (R² ≈ 0.18–0.25 depending on subset).

Empirically, pitch bins remove the step change between low‑ and high‑angle frames more effectively than a single slope, while remaining easy to implement.

### 5.1 Selected Strategy
We adopt a **pitch‑binned bias** for Mavic + Hasselblad telemetry (three to five bins give similar benefits). This removes the dominant trend without over‑correcting low angles, and it’s robust to outliers.

## 6. Calibration vs. “Biasing the Detector”

We are **calibrating metadata**, not training the detector to a specific camera. The images and labels remain unchanged. The GSD computation depends on accurate pitch and altitude; correcting those readings is akin to calibrating focal length or barometric height. For new platforms, we re‑run the same horizon analysis to estimate their offsets. If the telemetry is accurate, no correction is applied.

This separation preserves generalisation: the trained model will consume correct GSD for any platform that provides calibrated metadata. The correction is thus part of **sensor calibration**, not a learned prior.

## 7. Outliers

A small number of frames remain extreme after correction (e.g., heavy roll, ambiguous horizon, reflections). We:
- retain them so the detector sees “hard” cases;
- mark them for QA and exclude/weight them down when fitting the bias (so they don’t dominate the calibration);
- note their mission/time clusters (`meta_capture_time`) for future re‑annotation.

## 8. Integration into Training

- Pre‑processing: apply the chosen pitch‑binned correction to telemetry before computing GSD features used downstream.
- Training: YOLOv8 training remains standard; GSD can be used for scale normalisation, curriculum thresholds, or as a side‑input depending on the experimental design (documented in results chapters).

## 9. Reproducibility and Paths

- Notebook: `notebooks/horizon_bias_analysis.ipynb` (produces summary tables, bin stats, and residual histograms for the three models).
- Scripts: `scripts/horizon_analysis.py` (annotation & overlay generation), `scripts/inspect_mission_outliers.py`, `scripts/view_flagged_overlays.py`.
- Data: `data/` (images, labels, `sds_yolo.yaml`), telemetry: `data/metadata_full_clean.json`.
- Consolidated results: `outputs/gsd_overlays_mavic_sample_run1/`.

## 10. Limitations and Future Work

- Residuals shrink but do not vanish; horizon geometry is sensitive near the horizon, and pitch/altitude noise is non‑Gaussian.
- A small mission subset remains hard. Future work: robust horizon detection, roll compensation, and per‑mission telemetry health checks.
- If future platforms supply better IMU/GNSS fusion, the calibration step may reduce to a constant or vanish.

## 11. Checklist for the Paper

- [ ] Cite dataset, tools (Ultralytics YOLOv8), and geometry references.
- [ ] Include the sample‑size derivation (`docs/normal_distribution_sampling.md`).
- [ ] Insert figures from the notebook: distribution of residuals, pitch‑bin table, correlation matrix, model comparison histograms.
- [ ] State the selected bias scheme and coefficients (bins and medians) clearly.
- [ ] Describe outlier handling and mission clustering.
- [ ] Emphasise calibration rationale and portability to new platforms.
