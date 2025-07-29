from pathlib import Path

import torch
from torch import nn

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.models.simple import FCGPWrapper


path = Path(
    # "/home/dani/thesis/code/yalgebra/experiments/wedge-learnability-wyvvlsou/checkpoints/2025-06-18_17-17-33"
    "/home/dani/thesis/code/yalgebra/experiments/wedge-learnability-krrmxwqy/checkpoints/2025-06-19_14-37-25"
)


def load_model(path: Path) -> dict:
    state_dict = torch.load(path, map_location=torch.device("cpu"))
    return state_dict


def model_krrmxwqy():
    algebra = Algebra(signature=(0, 1, 1))
    return FCGPWrapper(algebra)


state_dict = load_model(path)

weights = state_dict["model"]["fcgp.weight"]

model = model_krrmxwqy()

model.fcgp.kernel_layer.product_paths[:] = True

model.fcgp.kernel_layer.weight = nn.Parameter(weights)

model.fcgp.kernel_layer.expand_weight()


w.shape
