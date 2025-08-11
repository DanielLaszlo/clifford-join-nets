from pathlib import Path
from typing import cast

import torch
import numpy as np

from yalgebra.experiments.config import Config
from yalgebra.experiments.wedge_learnability import load_wedge_learnability_experiment
from yalgebra.models.algebra.metric.basis import ShortLexBasis
from yalgebra.models.algebra.metric.products import GeometricProduct
from yalgebra.models.simple import FCGPWrapper


path = Path("experiments/wedge-learnability-rvzsvqut/checkpoints/2025-08-06_19-54-18")
path = Path("experiments/wedge-learnability-weights-per-mv-rsytstuz/checkpoints/2025-08-11_16-41-38")

config_file = Path("configs/wedge-learnability.yaml")
config = Config.from_file(config_file)
config.device = "cpu"

experiment = load_wedge_learnability_experiment(config)
model: FCGPWrapper = cast(FCGPWrapper, experiment.model.eval())

basis = ShortLexBasis(signature=(0, 1, 1))

gp = GeometricProduct(basis)

wedge = gp.construct_omt()

dataset = experiment.dataset.test_loader

batch = next(iter(dataset))

batch[0].shape
batch[1].shape

mv = batch[0][:4]
mvt = batch[1][:4]

e1 = [0] * 8
e1[1] = 4
e2 = [0] * 8
e2[2] = 4

mv = torch.from_numpy(np.array([[e1, e2]], dtype=np.float32))

mvt = wedge.forward(mv[0, 0], mv[0, 1]).unsqueeze(0).unsqueeze(0)

l, losses = model.forward(mv, mvt)

losses.losses.max()

model.fcgp.kernel_layer.serialize_weights()

def serialize_weights(self):
    indices = self.product_paths.nonzero().detach().cpu().numpy().tolist()
    values = self.weight.squeeze().detach().cpu().numpy().tolist()

    print(f"weight_indices = {indices}")
    print(f"weight_values = {values}")

serialize_weights(model.fcgp.kernel_layer)

model.fcgp.kernel_layer.linear_left.weight

model.fcgp.kernel_layer.linear_right.weight

model.fcgp.kernel_layer.linear_right.weight.shape

model.fcgp.kernel_layer.linear_right.forward(mv)

model.fcgp.kernel_layer.linear_right.weight.shape

lrw = model.fcgp.kernel_layer.linear_right.weight

model.algebra.basis.expand_grades_to_blades(lrw, dims=(-1,)).shape

model.fcgp.kernel_layer.expand_weight().shape

"nmb"


