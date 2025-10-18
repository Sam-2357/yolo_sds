"""
Generate multi-resolution YOLO datasets for SDS.

For each requested long-side (e.g. 2048, 1536, 1024) we:
  * Resize full-resolution images while preserving aspect ratio (no upscaling).
  * Copy the cleaned label files (normalized YOLO format).
  * Emit a manifest with resized dimensions and scale factors.
  * Produce a handful of overlay QA images as sanity checks.

Usage:
    python scripts/resize_sds.py --long-sides 2048 1536 1024
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm


FULL_MANIFEST = Path("outputs/working/MANIFEST_full_clean.parquet")
FULL_IMAGE_ROOT = Path(".")  # paths in manifest are already relative to cwd
CLEAN_LABEL_ROOT = Path("outputs/yolo/labels_clean")
YOLO_ROOT = Path("outputs/yolo")
MANIFEST_TEMPLATE = "outputs/working/MANIFEST_L{L}.parquet"
QA_DIR_TEMPLATE = Path("outputs/reports/m5_L{L}_qa")

RNG = random.Random(42)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resize_image(
    src_path: Path,
    dst_path: Path,
    target_long: int,
) -> Tuple[int, int, float]:
    """
    Resize an image so that max(width, height) == target_long (unless already smaller).
    Returns (new_width, new_height, scale).
    """
    with Image.open(src_path) as img:
        width, height = img.size
        long_side = max(width, height)
        if long_side <= target_long:
            # No resizing; just copy
            ensure_dir(dst_path.parent)
            img.save(dst_path, quality=95)
            return width, height, 1.0

        scale = target_long / long_side
        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))
        resized = img.resize((new_width, new_height), Image.BICUBIC)
        ensure_dir(dst_path.parent)
        resized.save(dst_path, quality=95)
    return new_width, new_height, scale


def copy_label(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if src.exists():
        dst.write_text(src.read_text())
    else:
        dst.touch()


def load_boxes(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return boxes
    with label_path.open("r") as fh:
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


def draw_overlay(
    image_path: Path,
    label_path: Path,
    dest_path: Path,
) -> None:
    boxes = load_boxes(label_path)
    if not boxes:
        return
    with Image.open(image_path) as img:
        draw = ImageDraw.Draw(img)
        width, height = img.size
        colors = ["red", "lime", "cyan", "yellow", "magenta"]
        for cls, x, y, w, h in boxes:
            cx = x * width
            cy = y * height
            bw = w * width
            bh = h * height
            x1 = cx - bw / 2
            y1 = cy - bh / 2
            x2 = cx + bw / 2
            y2 = cy + bh / 2
            color = colors[cls % len(colors)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        ensure_dir(dest_path.parent)
        img.save(dest_path)


def generate_overlays(
    manifest: pd.DataFrame,
    qa_dir: Path,
    sample_size: int,
) -> None:
    candidates = manifest[manifest["split"].isin(["train", "val"])]
    if candidates.empty:
        return
    basenames = candidates["basename"].unique().tolist()
    RNG.shuffle(basenames)
    for basename in basenames[: min(sample_size, len(basenames))]:
        row = candidates[candidates["basename"] == basename].iloc[0]
        split = row["split"]
        image_path = Path(row["image_relpath_resized"])
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        label_path = Path(row["label_relpath_resized"])
        if not label_path.is_absolute():
            label_path = Path.cwd() / label_path
        overlay_path = qa_dir / f"{basename}.jpg"
        draw_overlay(image_path, label_path, overlay_path)


def process_long_side(long_side: int, qa_samples: int) -> None:
    manifest = pd.read_parquet(FULL_MANIFEST)
    records: List[Dict[str, object]] = []

    image_root = YOLO_ROOT / f"L{long_side}" / "images"
    label_root = YOLO_ROOT / f"L{long_side}" / "labels"
    ensure_dir(image_root)
    ensure_dir(label_root)

    for row in tqdm(manifest.itertuples(), total=len(manifest), desc=f"L{long_side}"):
        split = row.split
        orig_image_path = Path(row.yolo_image_relpath)
        if not orig_image_path.is_absolute():
            orig_image_path = Path.cwd() / orig_image_path
        suffix = orig_image_path.suffix or ".jpg"
        dest_image_path = image_root / split / f"{row.basename}{suffix}"

        new_width, new_height, scale = resize_image(orig_image_path, dest_image_path, long_side)

        src_label_path = CLEAN_LABEL_ROOT / split / f"{row.basename}.txt"
        dest_label_path = label_root / split / f"{row.basename}.txt"
        copy_label(src_label_path, dest_label_path)

        if dest_image_path.is_absolute():
            image_rel = dest_image_path.relative_to(Path.cwd()).as_posix()
        else:
            image_rel = dest_image_path.as_posix()
        if dest_label_path.is_absolute():
            label_rel = dest_label_path.relative_to(Path.cwd()).as_posix()
        else:
            label_rel = dest_label_path.as_posix()
        records.append(
            {
                "split": split,
                "image_id": row.image_id,
                "basename": row.basename,
                "orig_relpath": row.orig_relpath,
                "orig_width_px": row.width_px,
                "orig_height_px": row.height_px,
                "resized_width_px": new_width,
                "resized_height_px": new_height,
                "scale": scale,
                "scale_to_full": 1.0 / scale if scale > 0 else 1.0,
                "image_relpath_resized": image_rel,
                "label_relpath_resized": label_rel,
                "num_boxes_clean": row.num_boxes_clean,
                "class_hist_clean_json": row.class_hist_clean_json,
            }
        )

    out_manifest = pd.DataFrame(records)
    manifest_path = Path(MANIFEST_TEMPLATE.format(L=long_side))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.to_parquet(manifest_path, index=False)

    qa_dir = Path(f"outputs/reports/m5_L{long_side}_qa")
    ensure_dir(qa_dir)
    generate_overlays(out_manifest, qa_dir, qa_samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate resized SDS YOLO datasets.")
    parser.add_argument(
        "--long-sides",
        type=int,
        nargs="+",
        default=[2048, 1536, 1024],
        help="Target long-side values to generate.",
    )
    parser.add_argument(
        "--qa-samples",
        type=int,
        default=50,
        help="Number of overlay samples to produce per dataset.",
    )
    args = parser.parse_args()

    for long_side in args.long_sides:
        process_long_side(long_side, args.qa_samples)


if __name__ == "__main__":
    main()
