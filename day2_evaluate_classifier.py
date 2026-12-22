import argparse
import csv
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a classifier on labeled images."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Folder with one subfolder per class",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            "runs/classify/day2_runs/day2_cifar2/weights/best.pt"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("day2_domain_predictions.csv"),
    )
    parser.add_argument("--limit", type=int, default=20)
    return parser.parse_args()


def find_images(source: Path, limit: int) -> list[tuple[Path, str]]:
    if not source.exists():
        raise FileNotFoundError(f"Image source does not exist: {source}")

    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in source.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            relative_path = path.relative_to(source)
            if len(relative_path.parts) < 2:
                raise ValueError(
                    f"Image must be inside a class folder: {path}"
                )
            grouped[relative_path.parts[0]].append(path)

    if not grouped:
        raise FileNotFoundError(f"No supported images found in: {source}")

    labels = sorted(grouped)
    for label in labels:
        grouped[label].sort()

    if limit <= 0:
        return [
            (path, label)
            for label in labels
            for path in grouped[label]
        ]

    per_class = max(1, limit // len(labels))
    selected = [
        (path, label)
        for label in labels
        for path in grouped[label][:per_class]
    ]

    if len(selected) < limit:
        remaining = limit - len(selected)
        selected.extend(
            (path, label)
            for label in labels
            for path in grouped[label][per_class : per_class + remaining]
        )

    return selected[:limit]


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model does not exist: {args.model}")

    images = find_images(args.source, args.limit)
    model = YOLO(str(args.model))
    results = model.predict(
        source=[str(path) for path, _ in images],
        verbose=False,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    correct = 0
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "image",
                "true_label",
                "predicted_label",
                "confidence",
                "correct",
            ],
        )
        writer.writeheader()

        for (image_path, true_label), result in zip(
            images,
            results,
            strict=True,
        ):
            predicted_label = result.names[result.probs.top1]
            is_correct = predicted_label == true_label
            correct += int(is_correct)
            writer.writerow(
                {
                    "image": image_path.as_posix(),
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "confidence": float(result.probs.top1conf),
                    "correct": is_correct,
                }
            )

    accuracy = correct / len(images)
    print(f"Evaluated {len(images)} images.")
    print(f"Top-1 accuracy: {accuracy:.4f}")
    print(f"Predictions saved to: {args.output}")


if __name__ == "__main__":
    main()
