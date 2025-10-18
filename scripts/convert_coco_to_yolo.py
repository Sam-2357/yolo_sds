"""
Convert COCO annotations to YOLO label files for the full-resolution dataset.

Outputs:
- outputs/yolo/labels/{train,val,test}/*.txt
- outputs/working/MANIFEST_full_labels.parquet
- configs/sds_yolo.yaml
- outputs/reports/overlays_full/*.jpg
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm


TRAIN_JSON = Path("data/original_metadata/instances_train.json")
VAL_JSON = Path("data/original_metadata/instances_val.json")
TEST_JSON = Path("outputs/working/instances_test_nogt_canonical.json")
FULL_MANIFEST = Path("outputs/working/MANIFEST_full.parquet")

LABEL_ROOT = Path("outputs/yolo/labels")
OVERLAY_DIR = Path("outputs/reports/overlays_full")
MANIFEST_OUT = Path("outputs/working/MANIFEST_full_labels.parquet")
YOLO_YAML = Path("configs/sds_yolo.yaml")

RNG = random.Random(42)


def load_coco(path: Path) -> Dict:
    with path.open("r") as fh:
        return json.load(fh)


def build_class_map(train_meta: Dict, val_meta: Dict) -> Dict[int, Tuple[int, str]]:
    categories = {cat["id"]: cat["name"] for cat in train_meta["categories"]}
    class_ids = sorted(k for k in categories if k != 0)
    class_map = {}
    for idx, cat_id in enumerate(class_ids):
        class_map[cat_id] = (idx, categories[cat_id])
    # ensure val dataset doesn't introduce new categories
    for cat in val_meta["categories"]:
        if cat["id"] == 0:
            continue
        if cat["id"] not in class_map:
            idx = len(class_map)
            class_map[cat["id"]] = (idx, cat["name"])
    return class_map


def clip_and_convert_bbox(bbox: List[float], width: int, height: int):
    x, y, w, h = bbox
    x1 = max(0.0, min(x, width))
    y1 = max(0.0, min(y, height))
    x2 = max(0.0, min(x + w, width))
    y2 = max(0.0, min(y + h, height))
    if x2 <= x1 or y2 <= y1:
        return None
    w_clipped = x2 - x1
    h_clipped = y2 - y1
    x_center = (x1 + x2) / 2.0
    y_center = (y1 + y2) / 2.0
    return (
        x_center / width,
        y_center / height,
        w_clipped / width,
        h_clipped / height,
        x1,
        y1,
        x2,
        y2,
    )


def write_label_file(path: Path, rows: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        fh.write("\n".join(rows))


def convert_split(
    split: str,
    coco_data: Dict,
    manifest: pd.DataFrame,
    class_map: Dict[int, Tuple[int, str]],
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    image_lookup = {img["id"]: img for img in coco_data.get("images", [])}
    annotations = defaultdict(list)
    for ann in coco_data.get("annotations", []):
        annotations[ann["image_id"]].append(ann)

    manifest_rows = []
    label_stats = {}
    for row in tqdm(
        manifest.itertuples(), total=len(manifest), desc=f"labels:{split}"
    ):
        image_id = row.image_id
        basename = Path(row.yolo_image_relpath).stem
        label_path = LABEL_ROOT / split / f"{basename}.txt"
        boxes = []
        if split in {"train", "val"}:
            coco_image = image_lookup.get(image_id)
            if not coco_image:
                raise KeyError(f"Image id {image_id} missing in {split} annotations")
            width = coco_image["width"]
            height = coco_image["height"]
            class_hist = defaultdict(int)
            for ann in annotations.get(image_id, []):
                cat_id = ann["category_id"]
                if cat_id not in class_map:
                    continue
                converted = clip_and_convert_bbox(ann["bbox"], width, height)
                if not converted:
                    continue
                x_c, y_c, w_norm, h_norm, *_ = converted
                x_c = np.clip(x_c, 0.0, 1.0)
                y_c = np.clip(y_c, 0.0, 1.0)
                w_norm = np.clip(w_norm, 0.0, 1.0)
                h_norm = np.clip(h_norm, 0.0, 1.0)
                if w_norm <= 0 or h_norm <= 0:
                    continue
                cls_idx = class_map[cat_id][0]
                boxes.append(f"{cls_idx} {x_c:.6f} {y_c:.6f} {w_norm:.6f} {h_norm:.6f}")
                class_hist[cls_idx] += 1
            label_stats[basename] = class_hist
        else:
            class_hist = {}
            label_stats[basename] = class_hist

        write_label_file(label_path, boxes)
        if label_path.is_absolute():
            rel_label = label_path.relative_to(Path.cwd()).as_posix()
        else:
            rel_label = label_path.as_posix()
        manifest_rows.append(
            {
                "split": split,
                "image_id": image_id,
                "basename": basename,
                "label_relpath": rel_label,
                "num_boxes": len(boxes),
                "class_hist_json": json.dumps(label_stats[basename]),
            }
        )
    return pd.DataFrame(manifest_rows), label_stats


def update_yaml(path: Path, class_map: Dict[int, Tuple[int, str]]) -> None:
    names = {idx: name for _, (idx, name) in sorted(class_map.items(), key=lambda x: x[1][0])}
    data = {
        "path": "outputs/yolo",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        yaml_lines = [
            f"path: {data['path']}",
            f"train: {data['train']}",
            f"val: {data['val']}",
            f"test: {data['test']}",
            "names:",
        ]
        for idx, name in names.items():
            yaml_lines.append(f"  {idx}: {name}")
        fh.write("\n".join(yaml_lines))


def create_overlays(manifest: pd.DataFrame, max_samples: int = 100):
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    candidates = manifest[manifest["split"].isin(["train", "val"])]
    basenames = candidates["basename"].unique().tolist()
    RNG.shuffle(basenames)
    selected = basenames[: max_samples or len(basenames)]
    for basename in selected:
        entry = candidates[candidates["basename"] == basename].iloc[0]
        image_path = Path("outputs/yolo/images") / entry["split"] / f"{basename}.jpg"
        label_path = Path(entry["label_relpath"])
        if not image_path.exists() or not label_path.exists():
            continue
        with Image.open(image_path) as img:
            draw = ImageDraw.Draw(img)
            width, height = img.size
            with label_path.open("r") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    _, x_c, y_c, w_norm, h_norm = parts
                    x_c = float(x_c) * width
                    y_c = float(y_c) * height
                    w = float(w_norm) * width
                    h = float(h_norm) * height
                    x1 = x_c - w / 2
                    y1 = y_c - h / 2
                    x2 = x_c + w / 2
                    y2 = y_c + h / 2
                    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            img.save(OVERLAY_DIR / f"{basename}.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert COCO annotations to YOLO labels.")
    parser.add_argument(
        "--max-overlays",
        type=int,
        default=100,
        help="Number of overlay samples to generate.",
    )
    args = parser.parse_args()

    train_meta = load_coco(TRAIN_JSON)
    val_meta = load_coco(VAL_JSON)
    test_meta = load_coco(TEST_JSON)
    class_map = build_class_map(train_meta, val_meta)

    manifest = pd.read_parquet(FULL_MANIFEST)
    split_groups = {split: df.copy() for split, df in manifest.groupby("split")}

    LABEL_ROOT.mkdir(parents=True, exist_ok=True)
    (LABEL_ROOT / "train").mkdir(parents=True, exist_ok=True)
    (LABEL_ROOT / "val").mkdir(parents=True, exist_ok=True)
    (LABEL_ROOT / "test").mkdir(parents=True, exist_ok=True)

    split_results = []
    result_train, hist_train = convert_split("train", train_meta, split_groups["train"], class_map)
    split_results.append(result_train)
    result_val, hist_val = convert_split("val", val_meta, split_groups["val"], class_map)
    split_results.append(result_val)
    # test has no annotations; reuse test_meta for validation
    result_test, hist_test = convert_split("test", test_meta, split_groups["test"], class_map)
    split_results.append(result_test)

    full_labels_manifest = manifest.merge(
        pd.concat(split_results, ignore_index=True),
        on=["split", "image_id", "basename"],
        how="left",
    )

    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    full_labels_manifest.to_parquet(MANIFEST_OUT, index=False)

    update_yaml(YOLO_YAML, class_map)
    create_overlays(full_labels_manifest, max_samples=args.max_overlays)


if __name__ == "__main__":
    main()
