"""
Builds a manifest of the raw SDS images with geometry and hash metadata.

Outputs `outputs/working/MANIFEST_raw.parquet` with columns:
split,image_id,basename,orig_relpath,ext,width_px,height_px,md5,notes
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
from PIL import Image
from tqdm import tqdm


SPLIT_TO_JSON = {
    "train": "data/original_metadata/instances_train.json",
    "val": "data/original_metadata/instances_val.json",
    "test": "data/original_metadata/instances_test_nogt.json",
}

# Alternate extensions to try when the metadata filename does not exist on disk.
EXT_FALLBACKS = {
    ".png": [".jpg", ".jpeg"],
    ".jpg": [".png"],
    ".jpeg": [".jpg"],
}


def compute_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_image_path(base_dir: Path, filename: str) -> tuple[Optional[Path], List[str]]:
    """Return the path to the image, applying extension fallbacks if needed."""
    notes: List[str] = []
    candidate = base_dir / filename
    if candidate.exists():
        return candidate, notes

    suffix = Path(filename).suffix.lower()
    for alt_ext in EXT_FALLBACKS.get(suffix, []):
        alt_candidate = candidate.with_suffix(alt_ext)
        if alt_candidate.exists():
            notes.append(f"extension_mismatch:{suffix}->{alt_ext}")
            return alt_candidate, notes

    notes.append("missing_file")
    return None, notes


def read_image_size(path: Path) -> tuple[Optional[int], Optional[int], List[str]]:
    """Open the image to confirm readability and retrieve its dimensions."""
    notes: List[str] = []
    try:
        with Image.open(path) as img:
            img.load()
            return img.width, img.height, notes
    except Exception as exc:  # noqa: BLE001
        notes.append(f"unreadable:{exc.__class__.__name__}")
        return None, None, notes


def iter_manifest_rows() -> Iterable[Dict[str, object]]:
    data_root = Path("data/original_images")
    for split, json_path in SPLIT_TO_JSON.items():
        with Path(json_path).open("r") as fh:
            meta = json.load(fh)

        image_entries = meta.get("images", [])
        base_dir = data_root / split
        for entry in tqdm(image_entries, desc=f"{split} images"):
            image_id = entry.get("id")
            filename = entry.get("file_name", "")
            basename = Path(filename).stem
            relpath = base_dir / filename

            notes: List[str] = []
            resolved_path, path_notes = resolve_image_path(base_dir, filename)
            notes.extend(path_notes)
            used_path = resolved_path if resolved_path is not None else relpath

            if resolved_path is None:
                row = {
                    "split": split,
                    "image_id": image_id,
                    "basename": basename,
                    "orig_relpath": str(relpath.as_posix()),
                    "ext": Path(filename).suffix.lower(),
                    "width_px": None,
                    "height_px": None,
                    "md5": None,
                    "notes": ";".join(notes) if notes else "",
                }
                yield row
                continue

            width_px, height_px, size_notes = read_image_size(resolved_path)
            notes.extend(size_notes)

            md5_hash: Optional[str] = None
            if width_px is not None and height_px is not None:
                md5_hash = compute_md5(resolved_path)
            else:
                notes.append("md5_skipped")

            if resolved_path.is_absolute():
                rel_manifest = resolved_path.relative_to(Path.cwd()).as_posix()
            else:
                rel_manifest = resolved_path.as_posix()

            row = {
                "split": split,
                "image_id": image_id,
                "basename": basename,
                "orig_relpath": rel_manifest,
                "ext": resolved_path.suffix.lower(),
                "width_px": width_px,
                "height_px": height_px,
                "md5": md5_hash,
                "notes": ";".join(notes) if notes else "",
            }
            yield row


def build_manifest(output_path: Path) -> None:
    rows = list(iter_manifest_rows())
    df = pd.DataFrame(rows)
    df.sort_values(["split", "image_id"], inplace=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the raw SDS image manifest.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/working/MANIFEST_raw.parquet"),
        help="Destination parquet file.",
    )
    args = parser.parse_args()
    build_manifest(args.output)


if __name__ == "__main__":
    main()
