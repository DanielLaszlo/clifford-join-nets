from dataclasses import dataclass, field
import math

import torch
from torch import Tensor
from torch.nn import Parameter

from yalgebra.models.algebra import Algebra
from yalgebra.models.dataclass_module import DataclassModule, postinitfield


@dataclass(eq=False)
class MVLinear(DataclassModule):
    algebra: Algebra = field(repr=False)
    in_features: int
    out_features: int

    use_per_subspace_weights: bool = True
    use_bias: bool = True

    weight: Parameter = postinitfield(repr=True)
    bias: Parameter | None = postinitfield(repr=True)

    def __post_init__(self):
        if self.use_per_subspace_weights:
            self.weight = Parameter(
                torch.empty(
                    self.out_features,
                    self.in_features,
                    self.algebra.n_subspaces,
                )
            )
            # WARN: We are not actually using subspaces for bias at all
        else:
            self.weight = Parameter(torch.empty(self.out_features, self.in_features))

        if self.use_bias:
            self.bias = Parameter(torch.empty(1, self.out_features, 1))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        _ = torch.nn.init.normal_(self.weight, std=1 / math.sqrt(self.in_features))

        if self.bias is not None:
            _ = torch.nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        x: (B,I,M) Batch,InFeatures,M
        w: (  I,O,[S]) InFeatures,Out Features,[Subspaces]
        b: (    O) Out Features
        ---
        y: (B,O,S) Batch,OutFeatures,Subspaces
        y = x @ w + b
        """
        if self.use_per_subspace_weights:
            weight = self.algebra.basis.expand_grades_to_blades(self.weight)
            # weight = self.weight.repeat_interleave(self.algebra.subspaces, dim=-1)
            # NOTE: the indices here stand for b: batch, i: input feature, o: output feature, m: multivector components
            y = torch.einsum("bi...m, oim->bo...m", x, weight)
        else:
            weight = self.weight
            y = torch.einsum("bi...s,oi->bo...s", x, weight)

        if self.bias is not None:
            grade0 = self.algebra.basis.blades_of_grade(0)
            bias = self.algebra.basis.embed(self.bias, grade0)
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

    algebra = Algebra((1, 1))
    ic(algebra)

    test1(algebra)
    test2(algebra)
    test3(algebra)
    test4(algebra)
