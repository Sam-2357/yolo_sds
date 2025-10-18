"""
Label cleaning pipeline for the SDS YOLO dataset.

Current scope:
  * Remove bounding boxes whose normalized width or height falls below
    the provided thresholds (default 0.01).
  * Write cleaned label files to `outputs/yolo/labels_clean/{split}`.
  * Produce an updated manifest with per-image statistics:
      - `num_boxes_clean`
      - `dropped_boxes`
      - `class_hist_clean_json`
  * Emit a markdown report summarizing the cleaning results.

Future extensions (M5+) can plug additional cleaning steps here.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from tqdm import tqdm


LABEL_ROOT = Path("outputs/yolo/labels")
CLEAN_LABEL_ROOT = Path("outputs/yolo/labels_clean")
MANIFEST_PATH = Path("outputs/working/MANIFEST_full_labels.parquet")
CLEAN_MANIFEST_PATH = Path("outputs/working/MANIFEST_full_clean.parquet")
REPORT_PATH = Path("outputs/reports/m4_cleaning_report.md")


@dataclass
class CleaningStats:
    total_boxes: int = 0
    dropped_boxes: int = 0
    per_class_kept: Counter = None
    per_class_dropped: Counter = None

    def __post_init__(self) -> None:
        if self.per_class_kept is None:
            self.per_class_kept = Counter()
        if self.per_class_dropped is None:
            self.per_class_dropped = Counter()


def parse_labels(path: Path) -> List[Tuple[int, float, float, float, float]]:
    """Read a YOLO label file and return list of (cls, x, y, w, h)."""
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not path.exists():
        return boxes
    with path.open("r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                continue
            cls, x, y, w, h = parts
            boxes.append((int(cls), float(x), float(y), float(w), float(h)))
    return boxes


def filter_boxes(
    boxes: Iterable[Tuple[int, float, float, float, float]],
    width_px: int,
    height_px: int,
    min_width: float,
    min_height: float,
    min_pixel: float,
    min_area: float,
) -> Tuple[List[str], Counter, Counter]:
    """Apply filtering rules and return cleaned YOLO lines and stats."""
    kept_lines: List[str] = []
    kept_counter: Counter = Counter()
    dropped_counter: Counter = Counter()
    for cls, x, y, w, h in boxes:
        width_fail = min_width > 0 and w < min_width
        height_fail = min_height > 0 and h < min_height
        pixel_w = w * width_px
        pixel_h = h * height_px
        pixel_fail = min_pixel > 0 and (pixel_w < min_pixel or pixel_h < min_pixel)
        area_fail = min_area > 0 and (pixel_w * pixel_h < min_area)
        if width_fail or height_fail or pixel_fail or area_fail:
            dropped_counter[cls] += 1
            continue
        kept_counter[cls] += 1
        kept_lines.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return kept_lines, kept_counter, dropped_counter


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clean_labels(
    min_width: float,
    min_height: float,
    min_pixel: float,
    min_area: float,
) -> Tuple[pd.DataFrame, CleaningStats]:
    manifest = pd.read_parquet(MANIFEST_PATH)
    ensure_dir(CLEAN_LABEL_ROOT)

    aggregate_stats = CleaningStats()
    cleaned_rows: List[Dict[str, object]] = []

    for split in ["train", "val", "test"]:
        ensure_dir(CLEAN_LABEL_ROOT / split)

    for row in tqdm(manifest.itertuples(), total=len(manifest), desc="Cleaning labels"):
        split = row.split
        label_relpath = getattr(row, "label_relpath", None)
        if not label_relpath:
            # test split uses empty labels; ensure file exists in clean dir
            clean_path = CLEAN_LABEL_ROOT / split / f"{row.basename}.txt"
            clean_path.touch()
            cleaned_rows.append(
                {
                    "split": split,
                    "image_id": row.image_id,
                    "basename": row.basename,
                    "label_relpath_clean": clean_path.relative_to(Path.cwd()).as_posix(),
                    "num_boxes_clean": 0,
                    "dropped_boxes": 0,
                    "class_hist_clean_json": json.dumps({}),
                }
            )
            continue

        label_path = Path(label_relpath)
        if not label_path.is_absolute():
            label_path = Path.cwd() / label_path
        boxes = parse_labels(label_path)

        cleaned_lines, kept_counter, dropped_counter = filter_boxes(
            boxes,
            width_px=row.width_px,
            height_px=row.height_px,
            min_width=min_width,
            min_height=min_height,
            min_pixel=min_pixel,
            min_area=min_area,
        )

        aggregate_stats.total_boxes += len(boxes)
        aggregate_stats.dropped_boxes += sum(dropped_counter.values())
        aggregate_stats.per_class_kept.update(kept_counter)
        aggregate_stats.per_class_dropped.update(dropped_counter)

        clean_path = CLEAN_LABEL_ROOT / split / label_path.name
        with clean_path.open("w") as fh:
            fh.write("\n".join(cleaned_lines))

        if clean_path.is_absolute():
            clean_rel = clean_path.relative_to(Path.cwd()).as_posix()
        else:
            clean_rel = clean_path.as_posix()
        cleaned_rows.append(
            {
                "split": split,
                "image_id": row.image_id,
                "basename": row.basename,
                "label_relpath_clean": clean_rel,
                "num_boxes_clean": sum(kept_counter.values()),
                "dropped_boxes": sum(dropped_counter.values()),
                "class_hist_clean_json": json.dumps(kept_counter),
            }
        )

    cleaned_manifest = pd.DataFrame(cleaned_rows)
    return cleaned_manifest, aggregate_stats


def merge_manifests(clean_manifest: pd.DataFrame) -> pd.DataFrame:
    orig = pd.read_parquet(MANIFEST_PATH)
    merged = orig.merge(
        clean_manifest,
        on=["split", "image_id", "basename"],
        how="left",
    )
    return merged


def write_report(
    stats: CleaningStats,
    min_width: float,
    min_height: float,
    min_pixel: float,
    min_area: float,
    report_path: Path,
) -> None:
    kept_total = stats.total_boxes - stats.dropped_boxes
    lines = [
        "# M4 — Label Cleaning Report",
        "",
        f"- Input boxes: {stats.total_boxes}",
        f"- Dropped boxes: {stats.dropped_boxes} ({(stats.dropped_boxes / stats.total_boxes * 100 if stats.total_boxes else 0):.1f}%)",
        f"- Kept boxes: {kept_total}",
        "## Thresholds",
        f"- Normalized width ≥ {min_width if min_width > 0 else 'n/a'}",
        f"- Normalized height ≥ {min_height if min_height > 0 else 'n/a'}",
        f"- Pixel width/height ≥ {min_pixel if min_pixel > 0 else 'n/a'}",
        f"- Pixel area ≥ {min_area if min_area > 0 else 'n/a'}",
        "",
        "## Per-class summary",
        "| Class | Kept | Dropped | Drop % |",
        "|-------|------|---------|--------|",
    ]
    all_classes = sorted(set(stats.per_class_kept.keys()) | set(stats.per_class_dropped.keys()))
    for cls in all_classes:
        kept = stats.per_class_kept.get(cls, 0)
        dropped = stats.per_class_dropped.get(cls, 0)
        total = kept + dropped
        drop_pct = (dropped / total * 100) if total else 0.0
        lines.append(f"| {cls} | {kept} | {dropped} | {drop_pct:.1f}% |")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean SDS YOLO labels.")
    parser.add_argument("--min-width", type=float, default=0.0, help="Minimum normalized width to keep a bounding box (0 to disable).")
    parser.add_argument("--min-height", type=float, default=0.0, help="Minimum normalized height to keep a bounding box (0 to disable).")
    parser.add_argument("--min-pixel", type=float, default=1.0, help="Minimum pixel width/height to keep a bounding box (0 to disable).")
    parser.add_argument("--min-area", type=float, default=4.0, help="Minimum pixel area to keep a bounding box (0 to disable).")
    args = parser.parse_args()

    CLEAN_LABEL_ROOT.mkdir(parents=True, exist_ok=True)

    clean_manifest, stats = clean_labels(
        min_width=args.min_width,
        min_height=args.min_height,
        min_pixel=args.min_pixel,
        min_area=args.min_area,
    )
    merged_manifest = merge_manifests(clean_manifest)
    CLEAN_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged_manifest.to_parquet(CLEAN_MANIFEST_PATH, index=False)

    write_report(
        stats,
        min_width=args.min_width,
        min_height=args.min_height,
        min_pixel=args.min_pixel,
        min_area=args.min_area,
        report_path=REPORT_PATH,
    )


if __name__ == "__main__":
    main()
