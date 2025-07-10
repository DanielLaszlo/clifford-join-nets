from pathlib import Path

import numpy as np
import torch

from loguru import logger

from yalgebra.models.algebra.metric.basis import Blades, ShortLexBasis


def generate_split(num_samples: int):
    signature = (1, 1, 1)
    dim = 2 ** len(signature)
    basis_vector_names = ("e0", "e1", "e2")
    basis = ShortLexBasis(signature, basis_vector_names)

    pseudoscalar = Blades.from_basis_blade(basis.pseudoscalar)

    input = torch.randn(num_samples, 1, dim)
    target = basis.embed(torch.ones(num_samples, 1, 1), pseudoscalar)

    return input, target


def generate_pseudoscalar_dataset(output_folder: Path):
    _ = torch.manual_seed(42)

    logger.info(f"Generating PSEUDOSCALAR dataset in output folder: {output_folder}")
    output_folder.mkdir(exist_ok=True, parents=True)

    for split, num_samples in [("train", 2**14), ("val", 2**12), ("test", 2**12)]:
        input, target = generate_split(num_samples)
        input_file = output_folder / f"{split}_input.npy"
        target_file = output_folder / f"{split}_target.npy"

        np.save(input_file, input)
        np.save(target_file, target)
