from pathlib import Path

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.format import open_memmap  # pyright: ignore[reportUnknownVariableType]
from torch.utils.data import Dataset


from typing import override, TypeVar


T = TypeVar("T", bound=np.memmap[tuple[int, ...], np.dtype[np.float32]])


@dataclass
class MemmapDataset(Dataset[list[T]]):
    paths: list[Path]
    max_num_samples: int | None = None

    memmaps: list[T] = field(init=False)
    length: int = field(init=False)

    def __post_init__(self):
        assert (
            len(self.paths) > 1
        ), "You must provide at least one dataset for a MemmapDataset"

        memmaps: list[T] = [open_memmap(path, mode="r") for path in self.paths]
        memmap_length = memmaps[0].shape[0]
        assert all([m.shape[0] == memmap_length for m in memmaps]), "Bad data"

        if self.max_num_samples is not None and self.max_num_samples < memmap_length:
            self.length = self.max_num_samples
        else:
            self.length = memmap_length

        self.memmaps = memmaps

    def __len__(self):
        return self.length

    @override
    def __getitem__(self, index: int) -> list[T]:
        item: list[T] = [m[index] for m in self.memmaps]
        return item
