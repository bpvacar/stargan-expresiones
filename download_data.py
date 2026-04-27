"""Download and verify CelebA dataset."""
import os
import sys
import torchvision

import config


def main():
    print("Downloading CelebA dataset...")
    print(f"Target directory: {config.DATA_DIR}")
    os.makedirs(config.DATA_DIR, exist_ok=True)

    # Download using torchvision (uses gdown internally)
    dataset = torchvision.datasets.CelebA(
        root=config.DATA_DIR,
        split="all",
        download=True,
    )

    print(f"\nDataset downloaded successfully!")
    print(f"Total images: {len(dataset)}")

    # Verify attributes
    attr_names = dataset.attr_names
    print(f"\nTotal attributes: {len(attr_names)}")
    print("\nSelected expression attributes:")
    for attr in config.SELECTED_ATTRS:
        idx = attr_names.index(attr)
        positive = (dataset.attr[:, idx] == 1).sum().item()
        total = len(dataset)
        print(f"  {attr}: {positive}/{total} positive ({100*positive/total:.1f}%)")


if __name__ == "__main__":
    main()
