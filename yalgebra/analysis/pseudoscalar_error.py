from pathlib import Path
from typing import cast

import numpy as np
import torch

from yalgebra.experiments.config import Config
from yalgebra.experiments.pseudoscalar_learnability import load_pseudoscalar
from yalgebra.models.algebra.metric.basis import Blades, ShortLexBasis
from yalgebra.models.simple import FCGPPseudoscalar


path = Path(
    "experiments/pseudoscalar-learnability-toykpxum/checkpoints/2025-08-10_16-07-38"
)

config_file = Path("configs/pseudoscalar-learnability.yaml")
config = Config.from_file(config_file)
config.device = "cpu"

experiment = load_pseudoscalar(config)

model: FCGPPseudoscalar = cast(FCGPPseudoscalar, experiment.model.eval())

basis = ShortLexBasis(signature=(1, 1, 1))
pseudoscalar = Blades.from_basis_blade(basis.pseudoscalar)

mv = torch.from_numpy(np.array([[[0, 1, 2, 3, 0, 4, 5, 6]]], dtype=np.float32))

dataset = experiment.dataset.test_loader

batch = next(iter(dataset))

batch[0].shape
mv = batch[0][:10]
mvt = batch[1][:10]


l, losses = model.forward(mv, mvt)

losses.losses.max()
model.model.kernel_layer.weight.max()
model.model.kernel_layer.linear_right.weight
