"""CelebA dataset wrapper selecting 5 expression-related attributes."""
import torch
from torch.utils.data import DataLoader
import torchvision

import config
from .transforms import get_train_transform, get_test_transform


class CelebAExpressionDataset(torch.utils.data.Dataset):
    """Wraps torchvision CelebA, returning only selected expression attributes."""

    def __init__(self, split="train", transform=None):
        celeba_split = "train" if split == "train" else ("valid" if split == "val" else "test")
        self.celeba = torchvision.datasets.CelebA(
            root=config.DATA_DIR,
            split=celeba_split,
            download=False,
        )
        # Find indices of selected attributes
        all_attr_names = self.celeba.attr_names
        self.attr_indices = [all_attr_names.index(a) for a in config.SELECTED_ATTRS]
        self.transform = transform

    def __len__(self):
        return len(self.celeba)

    def __getitem__(self, idx):
        img, attrs = self.celeba[idx]
        # Select only expression attributes and convert to float
        label = attrs[self.attr_indices].float()
        if self.transform:
            img = self.transform(img)
        return img, label


def get_celeba_loader(split="train", batch_size=None, shuffle=None):
    """Create a DataLoader for CelebA expression dataset."""
    if batch_size is None:
        batch_size = config.BATCH_SIZE

    if split == "train":
        transform = get_train_transform()
        if shuffle is None:
            shuffle = True
    else:
        transform = get_test_transform()
        if shuffle is None:
            shuffle = False

    dataset = CelebAExpressionDataset(split=split, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        pin_memory=False,
        drop_last=True,
    )
    return loader
