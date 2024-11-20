from pathlib import Path
from dataclasses import dataclass, field
from typing import TypeVar

from loguru import logger

import numpy as np
import torch

from torch.utils.data import DataLoader

from yalgebra.data.util import MemmapDataset, T
from yalgebra.models.dataclass_module import postinitfield


DIM = 3
_ = torch.manual_seed(42)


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
    train_loader: DataLoader[list[T]]
    val_loader: DataLoader[list[T]]
    test_loader: DataLoader[list[T]]


U = TypeVar("U", bound=np.memmap[tuple[int, int], np.dtype[np.float32]])


@dataclass
class O3Dataset:
    dataset_folder: Path
    num_samples: int = 256
    batch_size: int = 32

    loader: DatasetLoader = postinitfield()

    def __post_init__(self):
        def load_split(split: str):
            input = self.dataset_folder / f"{split}_input.npy"
            target = self.dataset_folder / f"{split}_target.npy"
            dataset: MemmapDataset = MemmapDataset(
                [input, target], num_samples=self.num_samples
            )
            return dataset

        train = load_split("train")
        val = load_split("val")
        test = load_split("test")

        self.loader = DatasetLoader(
            DataLoader(
                train,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=1,
            ),
            DataLoader(
                val,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=1,
            ),
            DataLoader(
                test,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=1,
            ),
        )
