from pathlib import Path

import numpy as np
import torch

from loguru import logger

from yalgebra.models.algebra.metric.basis import ShortLexBasis
from yalgebra.models.algebra.metric.products import RightComplementDual


def generate_split(num_samples: int, signature: tuple[int, ...]):
    dim = 2 ** len(signature)

    basis = ShortLexBasis(signature)
    dual = RightComplementDual(basis)

    input = torch.randn(num_samples, 1, dim)
    target = dual.forward(input)

    return input, target


def generate_dual_dataset(output_folder: Path):
    _ = torch.manual_seed(42)
    signature = (0, 1, 1)

    logger.info(f"Generating DUAL dataset in output folder: {output_folder}")
    output_folder.mkdir(exist_ok=True, parents=True)

    for split, num_samples in [("train", 2**14), ("val", 2**12), ("test", 2**12)]:
        input, target = generate_split(num_samples, signature)
        input_file = output_folder / f"{split}_input.npy"
        target_file = output_folder / f"{split}_target.npy"

        np.save(input_file, input)
        np.save(target_file, target)


def generate_euclidean_dual_dataset(output_folder: Path):
    _ = torch.manual_seed(42)
    signature = (1, 1, 1)

    logger.info(f"Generating Euclidean DUAL dataset in output folder: {output_folder}")
    output_folder.mkdir(exist_ok=True, parents=True)

    for split, num_samples in [("train", 2**14), ("val", 2**12), ("test", 2**12)]:
        input, target = generate_split(num_samples, signature)
        input_file = output_folder / f"{split}_input.npy"
        target_file = output_folder / f"{split}_target.npy"

        np.save(input_file, input)
        np.save(target_file, target)
