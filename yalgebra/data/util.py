from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap  # pyright: ignore[reportUnknownVariableType]

import torch
from torch import Tensor
from torch.utils.data import Dataset

from typing import TypeVar

from yalgebra.dataclasses import nn_dataclass, postinitfield


T = np.memmap[tuple[int, ...], np.dtype[np.float32]]


@nn_dataclass
class MemmapDataset(Dataset[list[T]]):
    paths: list[Path]
    num_samples: int | None = None

    memmaps: list[T] = postinitfield()
    length: int = postinitfield(repr=True)

    def __post_init__(self):
        assert len(self.paths) > 1, (
            "You must provide at least one dataset for a MemmapDataset"
        )

        memmaps: list[T] = [open_memmap(path, mode="r") for path in self.paths]
        memmap_length = memmaps[0].shape[0]
        assert all([m.shape[0] == memmap_length for m in memmaps]), "Bad data"

        if self.num_samples is not None and self.num_samples < memmap_length:
            self.length = self.num_samples
        else:
            self.length = memmap_length

        self.memmaps = memmaps

    def __len__(self):
        return self.length

    def __getitem__(self, index: int) -> list[Tensor]:
        item: list[T] = [torch.tensor(m[index]) for m in self.memmaps]
        return item
