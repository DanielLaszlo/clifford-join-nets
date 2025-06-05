from pathlib import Path

from loguru import logger

import numpy as np
import torch
import torch.nn.functional as F

from yalgebra.debug.multivectors import print_multivector
from yalgebra.models.algebra.metric.basis import ShortLexBasis
from yalgebra.models.algebra.metric.products import (
    PGAJoin,
    RightComplementDual,
    compile_join,
)


def generate_split(num_samples: int):
    """ """

    # TODO: Think about this more, what do we actually want to join here?

    signature = (0, 1, 1, 1)
    basis_vector_names = ("e0", "e1", "e2", "e3")
    dim = 2 ** len(signature)

    input = torch.randn(num_samples, 2, dim)

    basis = ShortLexBasis(signature, basis_vector_names)

    join = compile_join(PGAJoin(basis))

    dual = RightComplementDual(basis)

    blades = basis.blades_of_grade(1)

    data = torch.randn(num_samples, 2, len(signature) - 1)

    data = F.pad(data, (1, 0), value=1)
    mv = dual(basis.embed(data, blades))
    target = join.multiply(mv[:, 0], mv[:, 1])

    # print_multivector(mv[0][0], [b.name for b in basis.blades])
    # bivectors = basis.blades_of_grade(2)
    # dense = bivectors(res)

    return input, target


def generate_join_dataset(output_folder: Path):
    _ = torch.manual_seed(42)
    logger.info(f"Generating O3 dataset in output folder: {output_folder}")
    output_folder.mkdir(exist_ok=True, parents=True)

    for split, num_samples in [("train", 2**16), ("val", 2**14), ("test", 2**14)]:
        input, target = generate_split(num_samples)
        input_file = output_folder / f"{split}_input.npy"
        target_file = output_folder / f"{split}_target.npy"

        np.save(input_file, input)
        np.save(target_file, target)
