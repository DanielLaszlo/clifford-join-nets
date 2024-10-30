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
    use_per_subspace_weights: bool = True
    use_bias: bool = True

    def __post_init__(self):
        super().__init__()

        if self.use_per_subspace_weights:
            self.weight = nn.Parameter(
                torch.empty(
                    self.out_features,
                    self.in_features,
                    self.algebra.n_subspaces,
                )
            )
            # WARN: We are not actually using subspaces for bias at all
            # if self.use_bias:
            #     self.bias = nn.Parameter(
            #         torch.empty(
            #             1,
            #             self.out_features,
            #             self.algebra.n_subspaces,
            #         )
            #     )
        else:
            self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))

        if self.use_bias:
            self.bias = nn.Parameter(torch.empty(1, self.out_features))

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.normal_(self.weight, std=1 / math.sqrt(self.in_features))

        if self.use_bias:
            torch.nn.init.zeros_(self.bias)

    def forward(self, x):
        """
        x: (B,I,S) Batch,InFeatures,Subspaces
        w: (  I,O,[S]) InFeatures,Out Features,[Subspaces]
        b: (    O) Out Features
        ---
        y: (B,O,S) Batch,OutFeatures,Subspaces
        y = x @ w + b
        """
        if self.use_per_subspace_weights:
            weight = self.weight.repeat_interleave(self.algebra.subspaces, dim=-1)
            y = torch.einsum("bi...s, ois->bo...s", x, weight)
        else:
            weight = self.weight
            y = torch.einsum("bi...s,oi->bo...s", x, weight)

        if self.use_bias:
            bias = self.algebra.embed(self.bias[..., None], [0])
        else:
            bias = 0

        y += bias
        return y


def test1(algebra: Algebra):
    ic("Running test1")
    layer = MVLinear(
        algebra=algebra,
        in_features=2,
        out_features=3,
        use_bias=True,
        use_per_subspace_weights=True,
    )
    ic(layer)

    input = algebra.example(batch_size=2, features=2)

    ic(input, input.shape)
    output = layer.forward(input)
    ic(output, output.shape)


def test2(algebra: Algebra):
    ic("Running test2")
    layer = MVLinear(
        algebra=algebra,
        in_features=2,
        out_features=3,
        use_bias=False,
        use_per_subspace_weights=False,
    )
    ic(layer)

    input = algebra.example(batch_size=2, features=2)

    ic(input, input.shape)
    output = layer.forward(input)
    ic(output, output.shape)


def test3(algebra: Algebra):
    ic("Running test3")
    layer = MVLinear(
        algebra=algebra,
        in_features=2,
        out_features=4,
        use_bias=True,
        use_per_subspace_weights=False,
    )
    ic(layer)

    input = algebra.example(batch_size=3, features=2)

    ic(input, input.shape)
    output = layer.forward(input)
    ic(output, output.shape)


def test4(algebra: Algebra):
    ic("Running test3")
    layer = MVLinear(
        algebra=algebra,
        in_features=2,
        out_features=4,
        use_bias=False,
        use_per_subspace_weights=True,
    )
    ic(layer)

    input = algebra.example(batch_size=3, features=2)

    ic(input, input.shape)
    output = layer.forward(input)
    ic(output, output.shape)


if __name__ == "__main__":
    from icecream import ic

    algebra = Algebra([1, 1])
    ic(algebra)

    test1(algebra)
    test2(algebra)
    test3(algebra)
