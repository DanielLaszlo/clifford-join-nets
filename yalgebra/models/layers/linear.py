from dataclasses import dataclass
import math

from yalgebra.models.algebra import Algebra

import torch
from torch import nn


@dataclass
class MVLinear(nn.Module):
    algebra: Algebra
    in_features: int
    out_features: int
    use_subspaces: bool = True
    is_biased: bool = True

    def __post_init__(self):
        super().__init__(self)
        self.weight = nn.Parameter(
            torch.empty(
                self.out_features,
                self.in_features,
                self.algebra.n_subspaces,
                names=("O", "I", "S"),
            )
        )
        self.bias = nn.Parameter(torch.empty(self.out_features))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.normal_(self.weight, std=1 / math.sqrt(self.in_features))
        torch.nn.init.zeros_(self.bias)

    def forward(self, x):
        """
        x: (B,F,S) Batch,Features,Subspaces
        w: (  F,O) Features,Out Features
        b: (    O) Out Features
        ---
        y: (B,O,S) Batch,OutFeatures,Subspaces
        y = x @ w + b
        """
        # y = torch.einsum("bm...i, nm->bn...i", x, self.weight)
        y = torch.einsum("bm...s, oi->bo...s", x, self.weight)
        b = self.algebra.embed(self.bias, self.b_dims)
        y[..., 0] += self.bias
        return y + b
