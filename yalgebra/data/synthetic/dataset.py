from pathlib import Path
from typing import TypeVar

import numpy as np

from torch.utils.data import DataLoader

from yalgebra.data.util import MemmapDataset, T
from yalgebra.dataclasses import nn_dataclass, postinitfield


@nn_dataclass
class DatasetLoader:
    train_loader: DataLoader[list[T]]
    val_loader: DataLoader[list[T]]
    test_loader: DataLoader[list[T]]


U = TypeVar("U", bound=np.memmap[tuple[int, int], np.dtype[np.float32]])


@nn_dataclass
class GenericDataset:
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


class O3Dataset(GenericDataset):
    pass
