"""Annotate a specific list of frames for horizon analysis.

Usage example:
    python scripts/annotate_specific_frames.py \
        --list outputs/flagged_skipped_list.csv \
        --out-dir outputs/gsd_overlays_mavic_sample_flagged_run1

This reuses the horizon overlay generation and annotation logic so you can mop
up previously skipped/flagged frames without touching the random sampler.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from horizon_analysis import (  # type: ignore
    SampleEntry,
    compute_gsd_grid,
    draw_overlay_with_rulers,
    estimate_pitch_delta,
    horizon_can_cross_fov,
    horizon_y_at_center,
    load_metadata,
    summarize_annotations,
    write_measurements,
    annotate_samples,
    K_from_mm,
    predicted_horizon_abc,
)


def load_file_list(path: Path) -> List[str]:
    df = pd.read_csv(path)
    if "file" not in df.columns:
        raise ValueError("List file must contain a 'file' column")
    return df["file"].dropna().astype(str).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate specific frames for horizon analysis.")
    parser.add_argument("--list", type=Path, required=True,
                        help="CSV file with a 'file' column listing frames to annotate.")
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata_full_clean.json"))
    parser.add_argument("--images",   type=Path, default=Path("data/images"))
    parser.add_argument("--out-dir",  type=Path, default=Path("outputs/gsd_overlays_specific"))
    parser.add_argument("--f-mm",        type=float, default=10.26)
    parser.add_argument("--sensor-w-mm", type=float, default=13.2)
    parser.add_argument("--sensor-h-mm", type=float, default=8.8)
    parser.add_argument("--pitch-bias-deg", type=float, default=0.0)
    parser.add_argument("--horizon-tolerance-px", type=int, default=100)
    parser.add_argument("--pad-fraction", type=float, default=0.35)
    parser.add_argument("--nx", type=int, default=5)
    parser.add_argument("--ny", type=int, default=20)

    args = parser.parse_args()

    file_list = load_file_list(args.list)
    if not file_list:
        print("No files in the provided list; nothing to annotate.")
        return

    metadata = load_metadata(args.metadata)
    image_root = args.images

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir
    if out_dir.exists() and any(out_dir.iterdir()):
        out_dir = out_dir / f"run_{timestamp}"
        print(f"Output directory exists; writing annotated run to {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    diagnostics: List[Dict[str, object]] = []
    samples: List[SampleEntry] = []

    for key in file_list:
        record = metadata.get(key)
        if not isinstance(record, dict):
            print(f"[WARN] No metadata for {key}; skipping")
            continue

        img_path = image_root / key
        if not img_path.exists():
            print(f"[WARN] Image not found: {img_path}")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Failed to load image: {img_path}")
            continue
        h, w = img.shape[:2]

        alt = record.get("altitude_m") or record.get("altitude")
        pitch_raw = record.get("gimbal_pitch_deg") or record.get("gimbal_pitch")
        if alt is None or float(alt) <= 0.0 or pitch_raw is None:
            print(f"[WARN] Missing altitude/pitch for {key}; skipping")
            continue
        alt = float(alt)
        pitch_raw = float(pitch_raw)

        K = K_from_mm(args.f_mm, args.sensor_w_mm, args.sensor_h_mm, w, h)
        grid = compute_gsd_grid(w, h, alt, pitch_raw, K,
                                 NX=args.nx, NY=args.ny, pitch_bias_deg=args.pitch_bias_deg)

        sea_fraction = float(np.isfinite(grid.A).sum()) / float(args.nx * args.ny)
        a, b, c = predicted_horizon_abc(grid.M)
        horizon_possible = horizon_can_cross_fov(grid.M, w, h, eps=1e-6)
        y_center = horizon_y_at_center(grid.M, w)

        diagnostics.append({
            "file": key,
            "altitude_m": alt,
            "pitch_raw_deg": pitch_raw,
            "sea_fraction": sea_fraction,
            "horizon_possible": int(horizon_possible),
            "predicted_center_px": y_center,
        })

        overlay = draw_overlay_with_rulers(img, grid, H_agl_m=alt,
                                           show_predicted_horizon=True,
                                           horizon_tolerance_px=args.horizon_tolerance_px)

        in_ext = Path(key).suffix.lower() or ".jpg"
        out_path = out_dir / f"{Path(key).stem}_overlay{in_ext}"
        if in_ext in (".jpg", ".jpeg"):
            cv2.imwrite(str(out_path), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        else:
            cv2.imwrite(str(out_path), overlay)

        pad = max(0, int(round(args.pad_fraction * h)))

        samples.append(SampleEntry(
            name=key,
            record=record,
            image_path=img_path,
            overlay_path=out_path,
            width=w,
            height=h,
            altitude=alt,
            pitch_raw=pitch_raw,
            intrinsic=K,
            horizon_coeffs=(a, b, c),
            predicted_center=y_center,
            horizon_possible=True,
            sea_fraction=sea_fraction,
            base_bias=args.pitch_bias_deg,
            nx=args.nx,
            ny=args.ny,
            pad_top=pad,
            pad_bottom=pad,
        ))

    if not samples:
        print("No valid samples prepared; exiting.")
        return

    print(f"Prepared {len(samples)} frames for annotation in {out_dir}")

    annotations = annotate_samples(samples, out_dir)
    write_measurements(out_dir, diagnostics, annotations)
    summarize_annotations(out_dir, annotations)

    print("\nAnnotation outputs:")
    print(f"  - {out_dir / 'diagnostics.csv'}")
    print(f"  - {out_dir / 'horizon_measurements.csv'}")
    print(f"  - {out_dir / 'analysis_summary.json'}")


if __name__ == "__main__":
    main()

