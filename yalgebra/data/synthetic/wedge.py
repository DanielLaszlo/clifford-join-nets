from pathlib import Path

import numpy as np
import torch

from loguru import logger

from yalgebra.models.algebra.metric.basis import ShortLexBasis
from yalgebra.models.algebra.metric.products import GeometricProduct


def generate_split(num_samples: int, signature: tuple[int, ...] = (0, 1, 1)):
    dim = 2 ** len(signature)
    basis = ShortLexBasis(signature)
    gp = GeometricProduct(basis)

    wedge = gp.construct_omt()

    input = torch.randn(num_samples, 2, dim)
    target = wedge.multiply(input[:, 0], input[:, 1]).unsqueeze(-2)

    return input, target


def generate_wedge_dataset(output_folder: Path, signature: tuple[int, ...] = (0, 1, 1)):
    _ = torch.manual_seed(42)

    logger.info(f"Generating WEDGE dataset in output folder: {output_folder}")
    output_folder.mkdir(exist_ok=True, parents=True)

    for split, num_samples in [("train", 2**14), ("val", 2**12), ("test", 2**12)]:
        input, target = generate_split(num_samples, signature)
        input_file = output_folder / f"{split}_input.npy"
        target_file = output_folder / f"{split}_target.npy"

        np.save(input_file, input)
        np.save(target_file, target)


def generate_wedge_dataset_1d(output_folder: Path):
    return generate_wedge_dataset(output_folder, signature=(0, 1))
