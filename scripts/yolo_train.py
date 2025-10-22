from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train Ultralytics YOLOv8 on the SDS dataset"
    )
    p.add_argument(
        "--model",
        default="yolov8s.pt",
        help="Model checkpoint or YAML (e.g., yolov8s.pt, yolov8m.yaml)",
    )
    p.add_argument(
        "--data",
        default="configs/sds_yolo.yaml",
        help="Dataset YAML path (Ultralytics format)",
    )
    p.add_argument("--imgsz", type=int, default=1536, help="Image size")
    p.add_argument("--epochs", type=int, default=60, help="Training epochs")
    p.add_argument("--batch", type=int, default=16, help="Batch size")
    p.add_argument(
        "--device",
        default="0",
        help="GPU index or 'cpu' (e.g., 0 or cpu)",
    )
    p.add_argument("--workers", type=int, default=8, help="Dataloader workers")
    p.add_argument("--project", default="runs", help="Ultralytics project dir")
    p.add_argument(
        "--name",
        default="sds_yolov8_train",
        help="Run name under project",
    )
    p.add_argument(
        "--resume", action="store_true", help="Resume training if possible"
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic training",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Ensure dataset YAML exists
    if not Path(args.data).exists():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    model = YOLO(args.model)

    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        resume=args.resume,
        seed=args.seed,
        deterministic=args.deterministic,
        # Common SDS defaults; tweak here if needed:
        optimizer="auto",
    )


if __name__ == "__main__":
    main()

