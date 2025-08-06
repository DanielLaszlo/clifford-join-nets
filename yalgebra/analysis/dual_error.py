from pathlib import Path
from typing import cast

import numpy as np
import torch

from yalgebra.experiments.config import Config
from yalgebra.experiments.dual_learnability import load_dual_learnability_experiment
from yalgebra.models.algebra.metric.basis import ShortLexBasis
from yalgebra.models.algebra.metric.products import RightComplementDual
from yalgebra.models.simple import FCGPDual


path = Path("experiments/dual-learnability-lolqkrrl/checkpoints/2025-08-07_01-38-05")

config_file = Path("configs/dual-learnability.yaml")
config = Config.from_file(config_file)
config.device = "cpu"

experiment = load_dual_learnability_experiment(config)

model: FCGPDual = cast(FCGPDual, experiment.model.eval())

basis = ShortLexBasis(signature=(0, 1, 1))
dual = RightComplementDual(basis)

mv = torch.from_numpy(np.array([[[0, 1, 2, 3, 0, 4, 5, 6]]], dtype=np.float32))
mvd = dual(mv)

dataset = experiment.dataset.test_loader

batch = next(iter(dataset))

batch[0].shape
mv = batch[0][:10]
mvd = batch[1][:10]


l, losses = model.forward(mv, mvd)

losses.losses.max()
