from dataclasses import dataclass

from yalgebra.models.algebra import Algebra

from torch import nn


@dataclass
class MVLinear(nn.Module):
    algebra: Algebra
    in_features: int
    out_features: int
    subspaces: bool = True
    bias: bool = True

    def __post_init__(self):
        pass
