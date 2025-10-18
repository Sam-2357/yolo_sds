"""
Organize full-resolution SDS images into a YOLO-friendly tree without resizing.

Outputs:
- outputs/yolo/images/{train,val,test}/ (symlinks or copies)
- outputs/working/MANIFEST_full.parquet
- outputs/reports/m2_image_org_report.md
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
from tqdm import tqdm


RAW_MANIFEST = Path("outputs/working/MANIFEST_raw.parquet")
TEST_MANIFEST = Path("outputs/working/MANIFEST_test_canonical.parquet")

YOLO_ROOT = Path("outputs/yolo/images")
REPORT_OUT = Path("outputs/reports/m2_image_org_report.md")
MANIFEST_OUT = Path("outputs/working/MANIFEST_full.parquet")


def load_manifest(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def ensure_dirs(split_names: Iterable[str]) -> Dict[str, Path]:
    YOLO_ROOT.mkdir(parents=True, exist_ok=True)
    split_dirs: Dict[str, Path] = {}
    for split in split_names:
        target = YOLO_ROOT / split
        target.mkdir(parents=True, exist_ok=True)
        split_dirs[split] = target
    return split_dirs


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    if mode == "symlink":
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())
    elif mode == "copy":
        if dst.exists():
            if dst.samefile(src):
                return
            dst.unlink()
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unknown mode {mode}")


def build_full_manifest(
    raw_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mode: str = "symlink",
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    split_dirs = ensure_dirs(["train", "val", "test"])

    for split in ["train", "val"]:
        subset = raw_df[raw_df["split"] == split].copy()
        subset["source_path"] = subset["orig_relpath"].apply(Path)
        frames.append(subset)

    test_subset = test_df.copy()
    test_subset["split"] = "test"
    test_subset["orig_relpath"] = test_subset["jpg_relpath"]
    if "canonical_basename" in test_subset.columns:
        test_subset["basename"] = test_subset["canonical_basename"]
    else:
        test_subset["basename"] = test_subset["orig_filename"].apply(
            lambda x: Path(x).stem if isinstance(x, str) else None
        )
    test_subset["source_path"] = test_subset["orig_relpath"].apply(Path)
    frames.append(test_subset)

    combined = pd.concat(frames, ignore_index=True)

    yolo_relpaths: List[str] = []
    actions: List[str] = []
    for row in tqdm(combined.itertuples(), total=len(combined), desc="materializing"):
        split = row.split
        source_path = Path(row.source_path)
        if not source_path.is_absolute():
            source_path = Path.cwd() / source_path
        filename = source_path.name
        dest = split_dirs[split] / filename

        link_or_copy(source_path, dest, mode)
        if dest.is_absolute():
            rel_dest = dest.relative_to(Path.cwd()).as_posix()
        else:
            rel_dest = dest.as_posix()
        yolo_relpaths.append(rel_dest)
        actions.append(mode)

    combined["yolo_image_relpath"] = yolo_relpaths
    combined["materialization_mode"] = actions
    # Ensure basename column populated for all rows
    if "basename" not in combined.columns or combined["basename"].isna().any():
        combined["basename"] = combined["source_path"].apply(lambda p: Path(p).stem)

    cols = [
        "split",
        "image_id",
        "basename",
        "orig_relpath",
        "yolo_image_relpath",
        "width_px",
        "height_px",
        "md5",
        "materialization_mode",
    ]
    if "basename" not in combined.columns and "orig_filename" in combined.columns:
        combined["basename"] = combined["orig_filename"].apply(lambda x: Path(x).stem)

    return combined[cols]


def write_report(df: pd.DataFrame, report_path: Path) -> None:
    lines = [
        "# M2 — Full-Resolution Image Organization",
        "",
        "## Summary",
        f"- Total images materialized: {len(df)}",
    ]
    for split, group in df.groupby("split"):
        lines.append(f"- {split}: {len(group)} images")

    lines.append("")
    lines.append("## Materialization mode counts")
    mode_counts = df["materialization_mode"].value_counts()
    for mode, count in mode_counts.items():
        lines.append(f"- {mode}: {count}")

    lines.append("")
    lines.append("## Sample entries")
    sample = df.head(5)[
        ["split", "basename", "orig_relpath", "yolo_image_relpath", "materialization_mode"]
    ]
    lines.append("```")
    lines.extend(sample.to_string(index=False).splitlines())
    lines.append("```")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Organize full-resolution images for YOLO.")
    parser.add_argument(
        "--mode",
        choices=["symlink", "copy"],
        default="symlink",
        help="Whether to symlink or copy images into the YOLO tree.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=MANIFEST_OUT,
        help="Output manifest path.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=REPORT_OUT,
        help="Report path.",
    )
    args = parser.parse_args()

    raw_df = load_manifest(RAW_MANIFEST)
    test_df = load_manifest(TEST_MANIFEST)
    full_manifest = build_full_manifest(raw_df, test_df, mode=args.mode)

    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    full_manifest.to_parquet(args.manifest_out, index=False)
    write_report(full_manifest, args.report_out)


if __name__ == "__main__":
    main()
