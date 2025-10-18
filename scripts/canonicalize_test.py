"""
Canonicalize the test split metadata to reference on-disk JPG files.
This script resolves every JSON filename to the real .jpg, verifies image readability, recomputes size + MD5, and writes all required artifacts.
Outputs:
- outputs/working/MANIFEST_test_canonical.parquet
- outputs/working/instances_test_nogt_canonical.json
- outputs/reports/m1_alignment_report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
from tqdm import tqdm


TEST_JSON = Path("data/original_metadata/instances_test_nogt.json")
IMAGE_ROOT = Path("data/original_images/test")

MANIFEST_OUT = Path("outputs/working/MANIFEST_test_canonical.parquet")
JSON_OUT = Path("outputs/working/instances_test_nogt_canonical.json")
REPORT_OUT = Path("outputs/reports/m1_alignment_report.md")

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


def resolve_path(filename: str) -> Tuple[Optional[Path], List[str]]:
    notes: List[str] = []
    candidate = IMAGE_ROOT / filename
    if candidate.exists():
        return candidate, notes

    suffix = Path(filename).suffix.lower()
    for alt in EXT_FALLBACKS.get(suffix, []):
        alt_candidate = candidate.with_suffix(alt)
        if alt_candidate.exists():
            notes.append(f"extension_mismatch:{suffix}->{alt_candidate.suffix.lower()}")
            return alt_candidate, notes

    notes.append("missing_file")
    return None, notes


def probe_image(path: Path) -> Tuple[Optional[int], Optional[int], List[str]]:
    notes: List[str] = []
    try:
        with Image.open(path) as img:
            img.load()
            return img.width, img.height, notes
    except Exception as exc:  # noqa: BLE001
        notes.append(f"unreadable:{exc.__class__.__name__}")
        return None, None, notes


def load_test_metadata() -> Dict[str, object]:
    with TEST_JSON.open("r") as fh:
        return json.load(fh)


def write_json(path: Path, data: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        json.dump(data, fh)


def make_manifest() -> Tuple[pd.DataFrame, Dict[str, object], Dict[str, List[str]]]:
    meta = load_test_metadata()
    images = meta.get("images", [])

    manifest_rows: List[Dict[str, object]] = []
    canonical_images: List[Dict[str, object]] = []
    report_stats = {
        "total": len(images),
        "missing": 0,
        "unreadable": 0,
        "size_updates": 0,
        "extension_mismatch": 0,
    }
    note_counts: Dict[str, int] = {}

    for entry in tqdm(images, desc="test images"):
        image_id = entry.get("id")
        orig_filename = entry.get("file_name", "")
        original_width = entry.get("width")
        original_height = entry.get("height")

        resolved_path, notes = resolve_path(orig_filename)
        canonical_filename = orig_filename

        if resolved_path is None:
            report_stats["missing"] += 1
            manifest_rows.append(
                {
                    "image_id": image_id,
                    "orig_filename": orig_filename,
                    "canonical_basename": Path(orig_filename).stem,
                    "jpg_relpath": str((IMAGE_ROOT / orig_filename).as_posix()),
                    "width_px": None,
                    "height_px": None,
                    "md5": None,
                    "notes": ";".join(notes),
                }
            )
            canonical_images.append(entry)
            continue

        if notes:
            report_stats["extension_mismatch"] += 1
            canonical_filename = resolved_path.name

        width_px, height_px, probe_notes = probe_image(resolved_path)
        notes.extend(probe_notes)
        if probe_notes:
            report_stats["unreadable"] += 1

        md5_hash: Optional[str] = None
        if width_px is not None and height_px is not None:
            md5_hash = compute_md5(resolved_path)

        if (
            width_px is not None
            and height_px is not None
            and (width_px != original_width or height_px != original_height)
        ):
            report_stats["size_updates"] += 1
            notes.append(
                f"size_updated:{original_width}x{original_height}->{width_px}x{height_px}"
            )

        # Update canonical image entry
        canonical_entry = dict(entry)
        canonical_entry["file_name"] = canonical_filename
        if width_px is not None and height_px is not None:
            canonical_entry["width"] = width_px
            canonical_entry["height"] = height_px
        canonical_images.append(canonical_entry)

        note_str = ";".join(notes)
        if note_str:
            note_counts[note_str] = note_counts.get(note_str, 0) + 1

        manifest_rows.append(
            {
                "image_id": image_id,
                "orig_filename": orig_filename,
                "canonical_basename": Path(canonical_filename).stem,
                "jpg_relpath": resolved_path.relative_to(Path.cwd()).as_posix()
                if resolved_path.is_absolute()
                else resolved_path.as_posix(),
                "width_px": width_px,
                "height_px": height_px,
                "md5": md5_hash,
                "notes": note_str,
            }
        )

    # Replace images with canonicalized list
    meta["images"] = canonical_images
    return pd.DataFrame(manifest_rows), meta, {"stats": report_stats, "notes": note_counts}


def ensure_unique_basenames(df: pd.DataFrame) -> List[str]:
    duplicates = (
        df["canonical_basename"]
        .value_counts()
        .loc[lambda s: s > 1]
        .index.tolist()
    )
    return duplicates


def write_report(report_info: Dict[str, object], dupes: List[str], report_path: Path) -> None:
    stats = report_info["stats"]
    notes = report_info["notes"]
    lines = [
        "# M1 — Test Alignment Report",
        "",
        "## Summary metrics",
        f"- Total JSON images: {stats['total']}",
        f"- Missing files: {stats['missing']}",
        f"- Unreadable files: {stats['unreadable']}",
        f"- Extension mismatches resolved: {stats['extension_mismatch']}",
        f"- Width/height updates applied: {stats['size_updates']}",
        "",
        "## Notes encountered",
    ]
    if notes:
        for note, count in sorted(notes.items(), key=lambda x: x[0]):
            lines.append(f"- `{note}` → {count}")
    else:
        lines.append("- (none)")

    lines.append("")
    lines.append("## Duplicate basenames after canonicalization")
    if dupes:
        for dup in dupes:
            lines.append(f"- {dup}")
    else:
        lines.append("- None")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonicalize test metadata to JPG files.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_OUT,
        help="Output parquet manifest.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=JSON_OUT,
        help="Output canonical JSON path.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORT_OUT,
        help="Alignment report output path.",
    )
    args = parser.parse_args()

    df, meta, report_info = make_manifest()
    duplicates = ensure_unique_basenames(df)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values("image_id").to_parquet(args.manifest, index=False)
    write_json(args.json_out, meta)
    write_report(report_info, duplicates, args.report)


if __name__ == "__main__":
    main()
