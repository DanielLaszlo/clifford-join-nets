from typing import List, Optional
from pathlib import Path

from dataclasses import dataclass

import numpy as np
from numpy.lib.format import open_memmap
from torch.utils.data import Dataset


@dataclass
class MemmapDataset(Dataset):
    paths: List[Path]
    num_samples: Optional[int]

    def __post_init__(self):
        assert (
            len(self.paths) > 1
        ), "You must provide at least one dataset for a MemmapDataset"

        self.memmaps = [open_memmap(path, mode="r") for path in self.paths]

        num_samples = self.memmaps[0].shape[0]
        assert all([m.shape[0] == num_samples for m in self.memmaps])

        if self.num_samples is not None:
            self.memmaps = [m[0 : self.num_samples] for m in self.memmaps]
            self.length = self.num_samples
        else:
            self.length = num_samples

    def __len__(self):
        return self.length

    def __getitem__(self, index) -> List:
        return [m[index].astype(np.float32) for m in self.memmaps]
