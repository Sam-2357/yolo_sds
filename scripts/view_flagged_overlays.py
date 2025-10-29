"""Visualize flagged horizon measurements with overlay panels.

Usage example:
    python scripts/view_flagged_overlays.py \
        --csv outputs/flagged_frames.csv \
        --overlays-root outputs/gsd_overlays_mavic_sample_run1 \
        --extra-roots outputs/gsd_overlays_mavic_sample \
                      outputs/gsd_overlays_flagged_review
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Optional

import cv2
import numpy as np
import pandas as pd


def load_records(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "file" not in df.columns:
        raise ValueError("CSV must contain a 'file' column")
    return df


def locate_overlay(file_name: str, roots: Iterable[Path]) -> Optional[Path]:
    stem = Path(file_name).stem
    exts = (".jpg", ".jpeg", ".png")

    for root in roots:
        for ext in exts:
            candidate = root / f"{stem}_overlay{ext}"
            if candidate.exists():
                return candidate
        for run_dir in sorted(root.glob("run_*/")):
            for ext in exts:
                candidate = run_dir / f"{stem}_overlay{ext}"
                if candidate.exists():
                    return candidate
    return None


def make_caption(row: pd.Series) -> str:
    parts = [f"file: {row['file']}"]
    if pd.notna(row.get("delta_center_px")):
        parts.append(f"delta: {row['delta_center_px']:.1f}px")
    if pd.notna(row.get("pitch_raw_deg")):
        parts.append(f"pitch: {row['pitch_raw_deg']:.1f}°")
    if pd.notna(row.get("altitude_m")):
        parts.append(f"alt: {row['altitude_m']:.1f} m")
    return " | ".join(parts)


def display_records(df: pd.DataFrame, roots: List[Path]) -> None:
    if df.empty:
        print("No records to display.")
        return

    idx = 0
    total = len(df)
    window = "Flagged Horizon Overlays"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    while True:
        row = df.iloc[idx]
        overlay_path = locate_overlay(row["file"], roots)
        img = cv2.imread(str(overlay_path)) if overlay_path else None

        if img is None:
            print(f"[WARN] Overlay not found for {row['file']}")
            canvas = 255 * np.ones((720, 1280, 3), dtype=np.uint8)
            cv2.putText(canvas, f"Missing overlay: {row['file']}", (40, 360),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        else:
            canvas = img.copy()

        caption = make_caption(row)
        cv2.putText(canvas, caption, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2, cv2.LINE_AA)
        status = row.get("status", "")
        cv2.putText(canvas, f"[{idx+1}/{total}] status: {status}",
                    (10, canvas.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1, cv2.LINE_AA)

        cv2.imshow(window, canvas)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord('q'), ord('Q'), 27):  # ESC
            break
        elif key in (ord('n'), ord('N'), ord(' '), 83):  # right arrow
            idx = (idx + 1) % total
        elif key in (ord('p'), ord('P'), 81):  # left arrow
            idx = (idx - 1) % total

    cv2.destroyWindow(window)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize flagged horizon overlays with metadata.")
    parser.add_argument("--csv", type=Path, default=Path("outputs/flagged_frames.csv"),
                        help="CSV listing frames to inspect.")
    parser.add_argument("--overlays-root", type=Path,
                        default=Path("outputs/gsd_overlays_mavic_sample_run1"),
                        help="Primary directory containing overlay images.")
    parser.add_argument("--extra-roots", type=Path, nargs="*",
                        help="Additional directories to search for overlays.")

    args = parser.parse_args()

    df = load_records(args.csv)
    search_roots = [args.overlays_root]
    if args.extra_roots:
        search_roots.extend(args.extra_roots)

    print(f"Loaded {len(df)} records from {args.csv}")
    print("Searching overlay directories:")
    for root in search_roots:
        print(f"  - {root}")

    display_records(df, search_roots)


if __name__ == "__main__":
    main()

