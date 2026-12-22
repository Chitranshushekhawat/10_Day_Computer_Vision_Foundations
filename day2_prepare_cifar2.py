import argparse
import random
import shutil
from pathlib import Path

from torchvision.datasets import CIFAR10


CLASS_NAMES = {0: "airplane", 1: "automobile"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a two-class CIFAR-10 dataset for Ultralytics."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("day2_cifar2"),
        help="Output dataset folder",
    )
    parser.add_argument(
        "--download-root",
        type=Path,
        default=Path("day2_cifar10_raw"),
        help="Folder for the downloaded CIFAR-10 archive",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing prepared dataset",
    )
    return parser.parse_args()


def selected_indices(dataset: CIFAR10) -> list[int]:
    return [
        index
        for index, label in enumerate(dataset.targets)
        if label in CLASS_NAMES
    ]


def save_images(
    dataset: CIFAR10,
    indices: list[int],
    output_dir: Path,
) -> None:
    for index in indices:
        image, label = dataset[index]
        destination = output_dir / CLASS_NAMES[label] / f"{index:05d}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination)


def main() -> None:
    args = parse_args()
    if args.output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{args.output} already exists; use --overwrite to replace it"
            )
        shutil.rmtree(args.output)

    train_dataset = CIFAR10(
        root=args.download_root,
        train=True,
        download=True,
    )
    test_dataset = CIFAR10(
        root=args.download_root,
        train=False,
        download=True,
    )

    train_indices = selected_indices(train_dataset)
    random.Random(42).shuffle(train_indices)
    validation_start = int(len(train_indices) * 0.8)
    train_split = train_indices[:validation_start]
    validation_split = train_indices[validation_start:]
    test_split = selected_indices(test_dataset)

    save_images(train_dataset, train_split, args.output / "train")
    save_images(train_dataset, validation_split, args.output / "val")
    save_images(test_dataset, test_split, args.output / "test")

    print(f"Train images: {len(train_split)}")
    print(f"Validation images: {len(validation_split)}")
    print(f"Test images: {len(test_split)}")
    print(f"Dataset saved to: {args.output}")


if __name__ == "__main__":
    main()
