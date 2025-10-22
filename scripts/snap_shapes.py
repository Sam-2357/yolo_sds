"""
Snap images to stride-friendly rectangular shapes for fixed-shape inference.

Policy
- Allowed shapes (all multiples of 32):
  * 16:9 landscape:   (1152, 2048), (864, 1536), (576, 1024)
  * 16:9 portrait:    (2048, 1152), (1536, 864), (1024, 576)
  * 3:2 landscape:    (1024, 1536)
  * 2:3 portrait:     (1536, 1024)
- Aspect group is chosen by nearest ratio among {16:9, 3:2, 9:16, 2:3} and orientation.
- No upscaling: pick the largest target (h,w) such that h <= H and w <= W.
  If none fit, keep original dims (record upscale_needed=True) and copy image.
- Labels are normalized YOLO; copy unchanged.

Outputs
- images/labels under `outputs/yolo/SNAP/{HxW}/{split}/`
- manifest `outputs/working/MANIFEST_SNAP_{HxW}.parquet`
- YAML `configs/sds_yolo_SNAP_{HxW}.yaml`
- QA overlays `outputs/reports/m5_snap_{HxW}_qa/`
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm


FULL_MANIFEST = Path("outputs/working/MANIFEST_full_clean.parquet")
CLEAN_LABEL_ROOT = Path("outputs/yolo/labels_clean")
SNAP_ROOT = Path("outputs/yolo/SNAP")

RNG = random.Random(42)


@dataclass
class ShapeSpec:
    h: int
    w: int
    name: str  # e.g., "1152x2048"
    aspect: float


def stride_shapes() -> List[ShapeSpec]:
    shapes = [
        (1152, 2048), (864, 1536), (576, 1024),  # 16:9 landscape
        (2048, 1152), (1536, 864), (1024, 576),  # 16:9 portrait
        (1024, 1536),  # 3:2 landscape
        (1536, 1024),  # 2:3 portrait
    ]
    out = []
    for h, w in shapes:
        out.append(ShapeSpec(h=h, w=w, name=f"{h}x{w}", aspect=w / h))
    return out


def nearest_aspect_group(w: int, h: int) -> str:
    r = w / h if h > 0 else 1.0
    # reference ratios
    groups = {
        "16:9": 16 / 9,
        "3:2": 3 / 2,
        "9:16": 9 / 16,
        "2:3": 2 / 3,
    }
    return min(groups, key=lambda k: abs(r - groups[k]))


def candidate_shapes(group: str) -> List[ShapeSpec]:
    shapes = stride_shapes()
    if group == "16:9":
        return [s for s in shapes if s.w > s.h]  # landscape 16:9
    if group == "9:16":
        return [s for s in shapes if s.h > s.w and math.isclose(s.w / s.h, 9 / 16, rel_tol=1e-3)]
    if group == "3:2":
        return [s for s in shapes if s.w > s.h and math.isclose(s.w / s.h, 3 / 2, rel_tol=1e-3)]
    if group == "2:3":
        return [s for s in shapes if s.h > s.w and math.isclose(s.w / s.h, 2 / 3, rel_tol=1e-3)]
    return shapes


def select_shape(w: int, h: int) -> Tuple[Optional[ShapeSpec], bool]:
    group = nearest_aspect_group(w, h)
    cands = candidate_shapes(group)
    # sort by area descending to pick largest that fits
    cands.sort(key=lambda s: s.h * s.w, reverse=True)
    for s in cands:
        if s.h <= h and s.w <= w:
            return s, False
    # none fit without upscaling
    return None, True


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def copy_or_resize(src: Path, dst: Path, target: Optional[ShapeSpec]) -> Tuple[int, int, float]:
    with Image.open(src) as img:
        W, H = img.size
        if target is None:
            # keep original
            ensure_dir(dst.parent)
            img.save(dst, quality=95)
            return W, H, 1.0
        if W == target.w and H == target.h:
            ensure_dir(dst.parent)
            img.save(dst, quality=95)
            return W, H, 1.0
        # resize strictly to target
        resized = img.resize((target.w, target.h), Image.BICUBIC)
        ensure_dir(dst.parent)
        resized.save(dst, quality=95)
        scale = max(target.w / W, target.h / H)
        return target.w, target.h, scale


def load_boxes(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return boxes
    with label_path.open("r") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, x, y, w, h = parts
            boxes.append((int(cls), float(x), float(y), float(w), float(h)))
    return boxes


def draw_overlay(img_path: Path, lbl_path: Path, out_path: Path) -> None:
    boxes = load_boxes(lbl_path)
    if not boxes:
        return
    with Image.open(img_path) as im:
        W, H = im.size
        d = ImageDraw.Draw(im)
        colors = ["red", "lime", "cyan", "yellow", "magenta"]
        for cls, x, y, w, h in boxes:
            cx, cy = x * W, y * H
            bw, bh = w * W, h * H
            x1, y1 = cx - bw / 2, cy - bh / 2
            x2, y2 = cx + bw / 2, cy + bh / 2
            d.rectangle([x1, y1, x2, y2], outline=colors[cls % len(colors)], width=2)
        ensure_dir(out_path.parent)
        im.save(out_path)


def build_snap(sample_overlays: int = 20) -> None:
    df = pd.read_parquet(FULL_MANIFEST)
    records_by_shape: Dict[str, List[dict]] = {}

    for row in tqdm(df.itertuples(), total=len(df), desc="SNAP"):
        W, H = int(row.width_px), int(row.height_px)
        src_image = Path(row.yolo_image_relpath)
        if not src_image.is_absolute():
            src_image = Path.cwd() / src_image
        suffix = src_image.suffix or ".jpg"
        shape, upscale_needed = select_shape(W, H)
        if shape is None:
            # keep original dims
            shape_id = f"{H}x{W}"  # original
            out_root = SNAP_ROOT / shape_id
            target_h, target_w = H, W
        else:
            shape_id = shape.name
            out_root = SNAP_ROOT / shape_id
            target_h, target_w = shape.h, shape.w

        dst_image = out_root / "images" / row.split / f"{row.basename}{suffix}"
        new_w, new_h, scale = copy_or_resize(src_image, dst_image, shape)

        src_label = CLEAN_LABEL_ROOT / row.split / f"{row.basename}.txt"
        dst_label = out_root / "labels" / row.split / f"{row.basename}.txt"
        ensure_dir(dst_label.parent)
        if src_label.exists():
            dst_label.write_text(src_label.read_text())
        else:
            dst_label.touch()

        # ensure relative paths are stable
        img_rel = dst_image.as_posix() if not dst_image.is_absolute() else dst_image.relative_to(Path.cwd()).as_posix()
        lbl_rel = dst_label.as_posix() if not dst_label.is_absolute() else dst_label.relative_to(Path.cwd()).as_posix()
        rec = {
            "split": row.split,
            "image_id": row.image_id,
            "basename": row.basename,
            "orig_width_px": W,
            "orig_height_px": H,
            "target_h": target_h,
            "target_w": target_w,
            "resized_width_px": new_w,
            "resized_height_px": new_h,
            "scale": scale,
            "scale_to_full": (1.0 / scale) if scale > 0 else 1.0,
            "shape_id": shape_id,
            "upscale_needed": bool(upscale_needed),
            "image_relpath_snap": img_rel,
            "label_relpath_snap": lbl_rel,
            "num_boxes_clean": row.num_boxes_clean,
            "class_hist_clean_json": row.class_hist_clean_json,
        }
        records_by_shape.setdefault(shape_id, []).append(rec)

    # Write per-shape manifests, YAMLs, and QA overlays
    for shape_id, rows in records_by_shape.items():
        out_df = pd.DataFrame(rows)
        man_path = Path(f"outputs/working/MANIFEST_SNAP_{shape_id}.parquet")
        man_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(man_path, index=False)

        # YAML
        snap_path = SNAP_ROOT / shape_id
        yaml_path = Path(f"configs/sds_yolo_SNAP_{shape_id}.yaml")
        yaml = [
            f"path: {snap_path.as_posix()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "",
            "nc: 5",
            "names:",
            "  0: swimmer",
            "  1: boat",
            "  2: jetski",
            "  3: life_saving_appliances",
            "  4: buoy",
            "",
            f"notes: >\n  SNAP fixed shape {shape_id} (multiples of 32)",
        ]
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        yaml_path.write_text("\n".join(yaml))

        # QA overlays
        qa_dir = Path(f"outputs/reports/m5_snap_{shape_id}_qa")
        qa_dir.mkdir(parents=True, exist_ok=True)
        # sample overlays
        candidates = out_df[out_df["split"].isin(["train", "val"])]
        basenames = candidates["basename"].unique().tolist()
        RNG.shuffle(basenames)
        for b in basenames[: min(sample_overlays, len(basenames))]:
            row = candidates[candidates["basename"] == b].iloc[0]
            img_path = Path(row["image_relpath_snap"]) if Path(row["image_relpath_snap"]).is_absolute() else Path.cwd() / row["image_relpath_snap"]
            lbl_path = Path(row["label_relpath_snap"]) if Path(row["label_relpath_snap"]).is_absolute() else Path.cwd() / row["label_relpath_snap"]
            draw_overlay(img_path, lbl_path, qa_dir / f"{b}.jpg")


def main() -> None:
    p = argparse.ArgumentParser(description="Snap images to stride-friendly rectangular shapes.")
    p.add_argument("--qa-samples", type=int, default=20, help="Overlay samples per shape")
    args = p.parse_args()
    build_snap(sample_overlays=args.qa_samples)


if __name__ == "__main__":
    main()
