from pathlib import Path
from typing import TypeVar

from loguru import logger

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from yalgebra.data.util import MemmapDataset, T
from yalgebra.dataclasses import nn_dataclass, postinitfield
from yalgebra.models.algebra.metric.basis import ShortLexBasis
from yalgebra.models.algebra.metric.products import RightComplementDual, compile_join


DIM = 3
N = 2


def join(data: torch.Tensor):
    """
    data: samples, n, dim
    result: samples, dim, 2**dim
    """

    basis = ShortLexBasis(
        signature=(0, 1, 1, 1), basis_vector_names=("e0", "e1", "e2", "e3")
    )
    join = compile_join(basis)

    dual = RightComplementDual(basis)

    blades = basis.blades_of_grade(1)

    data = F.pad(data, (1, 0), value=1)
    mv = dual(basis.embed(data, blades))
    res = join.multiply(mv[:, 0], mv[:, 1])

    # bivectors = basis.blades_of_grade(2)
    # dense = bivectors(res)

    return res


def generate_split(num_samples: int, dim: int, n: int):
    input = torch.randn(num_samples, n, dim)
    target = join(input)
    __import__('pdb').set_trace()

    return input, target


def generate_dataset(output_folder: Path):
    _ = torch.manual_seed(42)
    logger.info(f"Generating O3 dataset in output folder: {output_folder}")
    output_folder.mkdir(exist_ok=True, parents=True)

    for split, num_samples in [("train", 2**16), ("val", 2**14), ("test", 2**14)]:
        input, target = generate_split(num_samples, DIM, N)
        input_file = output_folder / f"{split}_input.npy"
        target_file = output_folder / f"{split}_target.npy"

        np.save(input_file, input)
        np.save(target_file, target)


if __name__ == "__main__":
    num_samples = 10
    input, target = generate_split(num_samples, DIM, N)
    __import__('pdb').set_trace()
