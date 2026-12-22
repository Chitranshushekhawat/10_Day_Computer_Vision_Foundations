import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a pretrained Ultralytics classifier on local images."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("cropped_images"),
        help="Folder containing images (default: cropped_images)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of images to classify",
    )
    parser.add_argument(
        "--model",
        default="yolo11n-cls.pt",
        help="Ultralytics classification model",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("day2_predictions.csv"),
        help="CSV file for prediction results",
    )
    return parser.parse_args()


def find_images(source: Path, limit: int) -> list[Path]:
    if not source.exists():
        raise FileNotFoundError(f"Image source does not exist: {source}")

    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file: {source}")
        return [source]

    images = sorted(
        path
        for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No supported images found in: {source}")

    return images[:limit]


def main() -> None:
    args = parse_args()
    if args.limit < 1:
        raise ValueError("--limit must be at least 1")

    images = find_images(args.source, args.limit)
    model = YOLO(args.model)
    results = model.predict(source=[str(path) for path in images], verbose=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "image",
                "top1_label",
                "top1_confidence",
                "top5_labels",
                "top5_confidences",
            ],
        )
        writer.writeheader()

        for image_path, result in zip(images, results, strict=True):
            top5_labels = [result.names[index] for index in result.probs.top5]
            top5_confidences = [
                float(confidence) for confidence in result.probs.top5conf
            ]
            writer.writerow(
                {
                    "image": image_path.as_posix(),
                    "top1_label": result.names[result.probs.top1],
                    "top1_confidence": float(result.probs.top1conf),
                    "top5_labels": "|".join(top5_labels),
                    "top5_confidences": "|".join(
                        f"{confidence:.6f}" for confidence in top5_confidences
                    ),
                }
            )

    print(f"Classified {len(images)} images.")
    print(f"Predictions saved to: {args.output}")


if __name__ == "__main__":
    main()
