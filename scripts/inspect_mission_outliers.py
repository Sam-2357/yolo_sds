"""Inspect horizon outliers by mission.

This script cross-references annotated horizon measurements with the full
clean metadata to find other frames captured in the same time window, drone,
and camera. Use it to diagnose groups of frames that produce large horizon
errors.

Example usage:
    python scripts/inspect_mission_outliers.py \
        --measurements outputs/gsd_overlays_mavic_sample_run1/horizon_measurements.csv \
        --metadata data/metadata_full_clean.json \
        --delta-threshold 200 \
        --report outputs/mission_outlier_report.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd


@dataclass
class FrameRecord:
    key: str
    meta: Dict

    @property
    def capture_time(self) -> Optional[str]:
        return self.meta.get("capture_time")

    @property
    def drone(self) -> Optional[str]:
        return self.meta.get("drone_model")

    @property
    def camera(self) -> Optional[str]:
        return self.meta.get("camera_model")

    @property
    def pitch(self) -> Optional[float]:
        return self.meta.get("gimbal_pitch_deg")

    @property
    def altitude(self) -> Optional[float]:
        return self.meta.get("altitude_m")


def load_clean_metadata(path: Path) -> Dict[str, FrameRecord]:
    data = json.loads(path.read_text())
    images = data.get("images", {})
    return {key: FrameRecord(key=key, meta=val) for key, val in images.items()}


def load_measurements(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "delta_center_px" not in df.columns:
        raise ValueError("Measurements file missing 'delta_center_px' column")
    return df


def mission_key(record: FrameRecord, precision: int = 13) -> str:
    """Build a mission key using capture time prefix, drone, and camera."""
    capture = record.capture_time or "unknown"
    prefix = capture[:precision]
    drone = record.drone or "unknown_drone"
    camera = record.camera or "unknown_camera"
    return f"{prefix}|{drone}|{camera}"


def build_mission_map(records: Iterable[FrameRecord], precision: int = 13) -> Dict[str, List[FrameRecord]]:
    missions: Dict[str, List[FrameRecord]] = defaultdict(list)
    for rec in records:
        missions[mission_key(rec, precision=precision)].append(rec)
    return missions


def gather_outliers(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    mask = (df.get("status") == "annotated") & df["delta_center_px"].notna()
    return df.loc[mask & (df["delta_center_px"].abs() >= threshold)].copy()


def split_from_file(path: str) -> Optional[str]:
    if "/" not in path:
        return None
    return path.split("/", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect horizon outliers by mission/time window.")
    parser.add_argument("--measurements", type=Path, required=True,
                        help="Path to horizon_measurements.csv with annotation results.")
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata_full_clean.json"),
                        help="Path to metadata_full_clean.json.")
    parser.add_argument("--delta-threshold", type=float, default=200.0,
                        help="Absolute pixel error threshold to flag outliers (default 200).")
    parser.add_argument("--splits", default="train,val",
                        help="Comma-separated list of splits to include (default train,val).")
    parser.add_argument("--mission-precision", type=int, default=13,
                        help="Number of characters from capture_time to define a mission (default 13: YYYY-MM-DDTHH).")
    parser.add_argument("--report", type=Path,
                        help="Optional path to write a JSON report summarizing missions and outliers.")

    args = parser.parse_args()

    measurements = load_measurements(args.measurements)
    clean_records = load_clean_metadata(args.metadata)

    include_splits = {s.strip() for s in args.splits.split(",") if s.strip()}
    if not include_splits:
        include_splits = {"train", "val"}

    filtered_records = [rec for rec in clean_records.values() if rec.meta.get("split") in include_splits]
    mission_map = build_mission_map(filtered_records, precision=args.mission_precision)

    outliers = gather_outliers(measurements, threshold=args.delta_threshold)
    if outliers.empty:
        print(f"No outliers with |delta| >= {args.delta_threshold} found.")
        return

    print(f"Outliers found: {len(outliers)} (threshold {args.delta_threshold} px)")

    report: Dict[str, object] = {
        "threshold_px": args.delta_threshold,
        "mission_precision": args.mission_precision,
        "missions": [],
    }

    for _, row in outliers.sort_values(by="delta_center_px", key=lambda s: s.abs(), ascending=False).iterrows():
        file_path = row["file"]
        split = split_from_file(file_path)
        record = clean_records.get(file_path)
        if record is None:
            print(f"  [WARN] Missing clean metadata for {file_path}")
            continue

        key = mission_key(record, precision=args.mission_precision)
        mission_records = mission_map.get(key, [])
        print("\nMission:", key)
        print("  Outlier:", file_path, f"delta={row['delta_center_px']:.2f}px", f"pitch={row['pitch_raw_deg']}")
        print("  Members in mission:")

        mission_report = {
            "mission_key": key,
            "drone_model": record.drone,
            "camera_model": record.camera,
            "capture_prefix": record.capture_time[:args.mission_precision] if record.capture_time else None,
            "outlier": {
                "file": file_path,
                "delta_px": row["delta_center_px"],
                "pitch_raw_deg": row.get("pitch_raw_deg"),
                "altitude_m": row.get("altitude_m"),
            },
            "members": [],
        }

        for member in sorted(mission_records, key=lambda r: r.capture_time or ""):
            member_delta = None
            member_pitch_correction = None
            member_row = measurements.loc[measurements["file"] == member.key]
            if not member_row.empty:
                member_delta = float(member_row.iloc[0]["delta_center_px"]) if pd.notna(member_row.iloc[0]["delta_center_px"]) else None
                pc = member_row.iloc[0].get("pitch_delta_deg")
                member_pitch_correction = float(pc) if pd.notna(pc) else None

            info = {
                "file": member.key,
                "capture_time": member.capture_time,
                "pitch_raw_deg": member.pitch,
                "altitude_m": member.altitude,
                "delta_px": member_delta,
                "pitch_delta_deg": member_pitch_correction,
            }
            mission_report["members"].append(info)
            note = f"    - {member.key}"
            if member_delta is not None:
                note += f" | delta={member_delta:.2f}px"
            if member.pitch is not None:
                note += f" | pitch={member.pitch}°"
            print(note)

        report["missions"].append(mission_report)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nReport written to {args.report}")


if __name__ == "__main__":
    main()

