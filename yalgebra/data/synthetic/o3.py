from pathlib import Path

from loguru import logger

import numpy as np
import torch


DIM = 3


def generate_split(num_samples: int, dim: int):
    input = torch.randn(num_samples, dim, dim)
    target = torch.det(input) / 10

    return input, target


def generate_dataset(output_folder: Path):
    _ = torch.manual_seed(42)
    logger.info(f"Generating O3 dataset in output folder: {output_folder}")
    output_folder.mkdir(exist_ok=True, parents=True)

    for split, num_samples in [("train", 2**16), ("val", 2**14), ("test", 2**14)]:
        input, target = generate_split(num_samples, DIM)
        input_file = output_folder / f"{split}_input.npy"
        target_file = output_folder / f"{split}_target.npy"

        np.save(input_file, input)
        np.save(target_file, target)
