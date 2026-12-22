import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot training and validation accuracy."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "runs/classify/day2_runs/day2_cifar2/accuracy_history.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "runs/classify/day2_runs/day2_cifar2/accuracy.png"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.input.open(newline="", encoding="utf-8") as input_file:
        rows = list(csv.DictReader(input_file))

    if not rows:
        raise ValueError(f"No accuracy rows found in: {args.input}")

    epochs = [int(row["epoch"]) for row in rows]
    train_accuracy = [float(row["train_accuracy"]) for row in rows]
    validation_accuracy = [
        float(row["validation_accuracy"]) for row in rows
    ]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accuracy, marker="o", label="Training accuracy")
    plt.plot(
        epochs,
        validation_accuracy,
        marker="o",
        label="Validation accuracy",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output)
    plt.close()

    print(f"Accuracy plot saved to: {args.output}")


if __name__ == "__main__":
    main()
