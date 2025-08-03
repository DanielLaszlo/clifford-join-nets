from pathlib import Path

import torch
from torch import nn

import numpy as np

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.models.simple import FCGPWrapper


# path = Path(
#     # "/home/dani/thesis/code/yalgebra/experiments/wedge-learnability-wyvvlsou/checkpoints/2025-06-18_17-17-33"
#     # "/home/dani/thesis/code/yalgebra/experiments/wedge-learnability-krrmxwqy/checkpoints/2025-06-19_14-37-25"
#     "/home/dani/thesis/code/yalgebra/experiments/wedge-learnability-yxtmsoyk/checkpoints/2025-08-01_18-19-02"
# )

path = Path("experiments/wedge-learnability-ryvpnmkz/checkpoints/2025-08-03_14-39-38")


def load_checkpoint(path: Path) -> dict:
    state_dict = torch.load(path, map_location=torch.device("cpu"))
    return state_dict


def model_krrmxwqy():
    algebra = Algebra(signature=(0, 1, 1))
    model = FCGPWrapper(algebra)
    weights = state_dict["model"]["fcgp.weight"]
    model = model_krrmxwqy()
    model.fcgp.kernel_layer.product_paths[:] = True
    model.fcgp.kernel_layer.weight = nn.Parameter(weights)
    model.fcgp.kernel_layer.expand_weight()
    return model


def model_yxtmsoyk(state_dict: dict):
    algebra = Algebra(signature=(0, 1, 1))
    model = FCGPWrapper(algebra)
    model.load_state_dict(state_dict["model"])
    return model


def model_ryvpnmkz(checkpoint_path: Path):
    state_dict = load_checkpoint(checkpoint_path)
    algebra = Algebra(signature=(0, 1))
    model = FCGPWrapper(algebra)
    model.load_state_dict(state_dict["model"])
    return model

model = model_ryvpnmkz(path)

weights = model.fcgp.kernel_layer.weight
weights.shape

model.fcgp.kernel_layer.product_paths.nonzero().shape

weights.sum(1).flatten()



weights = model.fcgp.kernel_layer.expand_weight().sum(0).sum(0)



lweights = model.fcgp.kernel_layer.linear_right.weight

lweights.mean(-1)

lweights.shape

weights.sum(1)


def main_1():
    state_dict = load_checkpoint(path)

    model = model_yxtmsoyk(state_dict)

    weights = model.fcgp.kernel_layer.weight

    n = weights.detach().numpy()

    model.fcgp.kernel_layer.expand_weight()

    np.histogram(n)

    nz = model.fcgp.kernel_layer.product_paths.nonzero()
