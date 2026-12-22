import argparse
import csv
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a two-class Ultralytics classifier."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("day2_cifar2"),
        help="Prepared classification dataset",
    )
    parser.add_argument(
        "--model",
        default="yolo11n-cls.pt",
        help="Base classification model",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("day2_runs"),
        help="Training output folder",
    )
    parser.add_argument("--name", default="day2_cifar2")
    return parser.parse_args()


def create_accuracy_callback(history: list[dict[str, float | int]]):
    def on_fit_epoch_end(trainer) -> None:
        model = trainer.model
        model.eval()
        correct = 0
        total = 0

        try:
            with torch.no_grad():
                for batch in trainer.train_loader:
                    images = batch["img"].to(trainer.device)
                    targets = batch["cls"].to(trainer.device).long().view(-1)
                    outputs = model(images)
                    logits = outputs[0] if isinstance(outputs, tuple) else outputs
                    predictions = logits.argmax(dim=1)
                    correct += int((predictions == targets).sum().item())
                    total += targets.numel()
        finally:
            model.train()

        if trainer.epoch + 1 > trainer.epochs:
            return

        history.append(
            {
                "epoch": trainer.epoch + 1,
                "train_accuracy": correct / total,
                "validation_accuracy": float(
                    trainer.metrics["metrics/accuracy_top1"]
                ),
            }
        )

        history_path = Path(trainer.save_dir) / "accuracy_history.csv"
        with history_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=[
                    "epoch",
                    "train_accuracy",
                    "validation_accuracy",
                ],
            )
            writer.writeheader()
            writer.writerows(history)

    return on_fit_epoch_end


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset does not exist: {args.data}. Run day2_prepare_cifar2.py first."
        )

    history: list[dict[str, float | int]] = []
    model = YOLO(args.model)
    model.add_callback("on_fit_epoch_end", create_accuracy_callback(history))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=0,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        plots=True,
    )

    print(f"Training complete. Results: {args.project / args.name}")


if __name__ == "__main__":
    main()
