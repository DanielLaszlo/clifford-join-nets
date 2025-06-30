from pathlib import Path

from loguru import logger

import numpy as np
import torch
import torch.nn.functional as F

from yalgebra.debug.multivectors import print_multivector
from yalgebra.models.algebra.metric.basis import ShortLexBasis
from yalgebra.models.algebra.metric.products import (
    EuclideanJoin,
    GeometricProduct,
    PGAJoin,
    RightComplementDual,
    compile_join,
)


def generate_split(num_samples: int):
    signature = (0, 1, 1)
    dim = 2 ** len(signature)
    basis_vector_names = ("e0", "e1", "e2")
    basis = ShortLexBasis(signature, basis_vector_names)
    join = compile_join(PGAJoin(basis))

    # dual = RightComplementDual(basis)
    # blades = basis.blades_of_grade(1)
    # data = torch.randn(num_samples, 2, len(signature) - 1)
    # data = F.pad(data, (1, 0), value=1)
    # mv = dual(basis.embed(data, blades))

    input = torch.randn(num_samples, 2, dim)
    target = join.multiply(input[:, 0], input[:, 1]).unsqueeze(-2)

    dual = RightComplementDual(basis)
    gp = GeometricProduct(basis)
    meet = gp.construct_omt()
    undual = dual.mapping.inverse()

    x = dual.forward(input)
    y = meet.forward(x[:, 0], x[:, 1])
    z = undual.forward(y)
    __import__('pdb').set_trace()


    # print_multivector(mv[0][0], [b.name for b in basis.blades])
    # bivectors = basis.blades_of_grade(2)
    # dense = bivectors(res)

    return input, target


def generate_euclidean_split(num_samples: int):
    signature = (1, 1, 1)
    dim = 2 ** len(signature)
    basis_vector_names = ("e0", "e1", "e2")
    basis = ShortLexBasis(signature, basis_vector_names)
    join = compile_join(EuclideanJoin(basis))

    # dual = RightComplementDual(basis)
    # blades = basis.blades_of_grade(1)
    # data = torch.randn(num_samples, 2, len(signature) - 1)
    # data = F.pad(data, (1, 0), value=1)
    # mv = dual(basis.embed(data, blades))

    input = torch.randn(num_samples, 2, dim)
    target = join.multiply(input[:, 0], input[:, 1]).unsqueeze(-2)

    # print_multivector(mv[0][0], [b.name for b in basis.blades])
    # bivectors = basis.blades_of_grade(2)
    # dense = bivectors(res)

    return input, target


def generate_join_dataset(output_folder: Path):
    _ = torch.manual_seed(42)
    logger.info(f"Generating JOIN dataset in output folder: {output_folder}")
    output_folder.mkdir(exist_ok=True, parents=True)

    for split, num_samples in [("train", 2**14), ("val", 2**12), ("test", 2**12)]:
        input, target = generate_split(num_samples)
        input_file = output_folder / f"{split}_input.npy"
        target_file = output_folder / f"{split}_target.npy"

        np.save(input_file, input)
        np.save(target_file, target)


def generate_euclidean_join_dataset(output_folder: Path):
    _ = torch.manual_seed(42)
    logger.info(f"Generating EUCLIDEAN JOIN dataset in output folder: {output_folder}")
    output_folder.mkdir(exist_ok=True, parents=True)

    for split, num_samples in [("train", 2**14), ("val", 2**12), ("test", 2**12)]:
        input, target = generate_euclidean_split(num_samples)
        input_file = output_folder / f"{split}_input.npy"
        target_file = output_folder / f"{split}_target.npy"

        np.save(input_file, input)
        np.save(target_file, target)
