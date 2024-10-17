from pathlib import Path
from dataclasses import dataclass

from loguru import logger

import numpy as np
import torch

from torch.utils.data import DataLoader

from ..util import MemmapDataset


DIM = 3
torch.manual_seed(42)


def generate_split(num_samples: int, dim: int):
    input = torch.randn(num_samples, dim, dim)
    target = torch.det(input) / 10

    return input, target


def generate_dataset(output_folder: Path):
    logger.info(f"Generating O3 dataset in output folder: {output_folder}")
    output_folder.mkdir(exist_ok=True, parents=True)

    for split, num_samples in [("train", 2**16), ("val", 2**14), ("test", 2**14)]:
        input, target = generate_split(num_samples, DIM)
        input_file = output_folder / f"{split}_input.npy"
        target_file = output_folder / f"{split}_target.npy"

        np.save(input_file, input)
        np.save(target_file, target)


@dataclass
class DatasetLoader:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader


@dataclass
class O3Dataset:
    dataset_folder: Path
    num_samples: int = 256
    batch_size: int = 32

    def __post_init__(self):
        self.datasets = {}

        for split in ["train", "val", "test"]:
            input = self.dataset_folder / f"{split}_input.npy"
            target = self.dataset_folder / f"{split}_target.npy"
            dataset = MemmapDataset([input, target], num_samples=self.num_samples)

            self.datasets[split] = dataset

    @property
    def train_dataset(self):
        return self.datasets["train"]

    @property
    def val_dataset(self):
        return self.datasets["val"]

    @property
    def test_dataset(self):
        return self.datasets["test"]

    def dataset_loader(self) -> DatasetLoader:
        return DatasetLoader(
            self.train_loader(),
            self.val_loader(),
            self.test_loader(),
        )

    def train_loader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=1,
        )

    def val_loader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=1,
        )

    def test_loader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=1,
        )
