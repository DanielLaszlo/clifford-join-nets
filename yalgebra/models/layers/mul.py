import math

import torch
from torch import Tensor
from torch.nn import Buffer, Parameter, Identity, Module

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.dataclasses import nn_dataclass, field, postinitfield
from yalgebra.models.algebra.metric.products import (
    GeometricProduct,
    MultiplicationTable,
)
from yalgebra.models.layers.gp import FullyConnectedSteerableGeometricProductLayer
from yalgebra.models.layers.linear import MVLinear
from yalgebra.models.layers.normalization import NormalizationLayer


@nn_dataclass
class FullyConnectedSteerableKernelLayer(Module):
    algebra: Algebra = field(repr=False)
    multiplication_table: MultiplicationTable

    in_features: int
    out_features: int

    normalization_init: float | None = 0.0

    normalization_layer: NormalizationLayer | Identity = postinitfield(repr=True)

    linear_right: MVLinear = postinitfield(repr=True)
    linear_left: MVLinear = postinitfield(repr=True)

    weight: Parameter = postinitfield(repr=True)
    product_paths: Buffer = postinitfield(repr=False)
    expanded_weight: Tensor = postinitfield(repr=True)

    def __post_init__(self):
        if self.normalization_init is not None:
            self.normalization_layer = NormalizationLayer(
                algebra=self.algebra,
                in_features=self.in_features,
                init=self.normalization_init,
            )
        else:
            self.normalization_layer = Identity()

        self.linear_right = MVLinear(
            algebra=self.algebra,
            in_features=self.in_features,
            out_features=self.in_features,
            use_per_subspace_weights=True,
            use_bias=False,
        )

        self.linear_left = MVLinear(
            self.algebra,
            self.in_features,
            self.out_features,
            use_per_subspace_weights=True,
            use_bias=True,
        )

        self.product_paths = Buffer(self.multiplication_table.product_paths)

        self.weight = Parameter(
            torch.empty(
                self.out_features,
                self.in_features,
                int(self.product_paths.sum().item()),
            )
        )
        ns = self.algebra.n_subspaces
        self.expanded_weight = torch.zeros(
            (self.out_features, self.in_features, ns, ns, ns)
        )
        self.init_parameters()
        __import__('pdb').set_trace()

    def init_parameters(self):
        # TODO: Is this initialization valid?
        _ = torch.nn.init.normal_(
            self.weight, std=1 / math.sqrt(self.in_features * self.algebra.n_subspaces)
        )

    def expand_weight(self):
        # TODO: this is quite inefficient, product_paths could be replaced by grade[operand_indices]
        n_subspaces = self.algebra.n_subspaces
        weight = torch.zeros(
            (
                self.out_features,
                self.in_features,
                n_subspaces,
                n_subspaces,
                n_subspaces,
            ),
            dtype=self.weight.dtype,
            device=self.weight.device,
        )
        # TODO: there has to be a better way to doing this
        weight[:, :, self.product_paths] = self.weight
        expanded_weight = self.algebra.basis.expand_grades_to_blades(
            weight, dims=(-1, -2, -3)
        )
        return expanded_weight

    def forward(self, mv: Tensor):
        cayley = self.multiplication_table.cayley
        weight = self.expand_weight()

        mv_right: Tensor = self.linear_right(mv)
        mv_left: Tensor = self.linear_left(mv)

        product = torch.einsum("bni,ijk,mnijk,bnk->bmj", mv, cayley, weight, mv_right)
        return (mv_left + product) / math.sqrt(2)


if __name__ == "__main__":
    from icecream import ic

    algebra = Algebra(signature=(1, 1, 1))
    ic(algebra)

    in_features = 10
    out_features = 20

    mv = algebra.example(batch_size=16, features=in_features)
    ic(mv.shape)
    torch.manual_seed(42)
    layer = FullyConnectedSteerableGeometricProductLayer(
        algebra,
        in_features,
        out_features,
    )
    ic(layer)

    y: Tensor = layer(mv)

    ic(y)

    geometric_product = GeometricProduct(algebra.basis)

    torch.manual_seed(42)
    layer2 = FullyConnectedSteerableKernelLayer(
        algebra,
        geometric_product.multiplication_table,
        in_features,
        out_features,
    )

    z = layer2(mv)
    __import__('pdb').set_trace()
