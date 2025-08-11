from pathlib import Path
from typing import cast

import numpy as np
import torch

from yalgebra.experiments.config import Config
from yalgebra.experiments.dual_learnability import (
    load_dual_learnability_experiment,
    load_euclidean_dual_learnability_experiment,
)
from yalgebra.models.algebra.metric.basis import ShortLexBasis
from yalgebra.models.algebra.metric.products import RightComplementDual
from yalgebra.models.simple import FCGPDual


path = Path("experiments/dual-learnability-lolqkrrl/checkpoints/2025-08-07_01-38-05")
signature = (0, 1, 1)
config_file = Path("configs/dual-learnability.yaml")

path = Path(
    "experiments/euclidean-dual-learnability-vmorxnqp/checkpoints/2025-08-11_13-27-24"
)
signature = (1, 1, 1)
config_file = Path("configs/euclidean-dual-learnability.yaml")

config = Config.from_file(config_file)
config.device = "cpu"

experiment = load_dual_learnability_experiment(config)

experiment = load_euclidean_dual_learnability_experiment(config)

model: FCGPDual = cast(FCGPDual, experiment.model.eval())

basis = ShortLexBasis(signature)
dual = RightComplementDual(basis)

dataset = experiment.dataset.test_loader

batch = next(iter(dataset))

batch[0].shape
mv = batch[0][:4]
mvd = batch[1][:4]


l, losses = model.forward(mv, mvd)

model.fcgp.forward(mv)

losses.losses.max()

losses.losses.sum()
