from dataclasses import dataclass, field
import math

import torch
from torch import Tensor
from torch.nn import Parameter, Identity

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.models.dataclass_module import DataclassModule, postinitfield
from yalgebra.models.layers.linear import MVLinear
from yalgebra.models.layers.normalization import NormalizationLayer


@dataclass(eq=False)
class FullyConnectedSteerableGeometricProductLayer(DataclassModule):
    algebra: Algebra = field(repr=False)
    in_features: int
    out_features: int
    # include_first_order: bool = True  # NOTE: this has always been set to true in the previous code
    normalization_init: float | None = 0.0

    normalization_layer: NormalizationLayer | Identity = postinitfield(repr=True)
    linear_right: MVLinear = postinitfield(repr=True)
    linear_left: MVLinear = postinitfield(repr=True)
    product_paths: Tensor = postinitfield(repr=True)
    weight: Parameter = postinitfield(repr=True)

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

        # TODO: Why use_bias here but not before?
        self.linear_left = MVLinear(
            self.algebra,
            self.in_features,
            self.out_features,
            use_per_subspace_weights=True,
            use_bias=True,
        )

        self.product_paths = self.algebra.geometric_product_paths

        self.weight = Parameter(
            torch.empty(
                self.out_features,
                self.in_features,
                int(self.product_paths.sum().item()),
            )
        )
        self.init_parameters()

    def init_parameters(self):
        # TODO: Is this initialization valid?
        _ = torch.nn.init.normal_(
            self.weight, std=1 / math.sqrt(self.in_features * self.algebra.n_subspaces)
        )

    def expand_weight(self):
        # TODO: this is quite inefficient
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
        return self.algebra.cayley.cayley * expanded_weight

    def forward(self, mv: Tensor):
        weight = self.expand_weight()
        mv_right: Tensor = self.linear_right(mv)
        mv_left: Tensor = self.linear_left(mv)

        product = torch.einsum("bni,mnijk,bnk->bmj", mv, weight, mv_right)
        return (mv_left + product) / math.sqrt(2)


if __name__ == "__main__":
    from icecream import ic

    algebra = Algebra(signature=(1, 1, 1))
    ic(algebra)  # pyright: ignore[reportUnusedCallResult]

    in_features = 10
    out_features = 20

    mv = algebra.example(batch_size=16, features=in_features)
    ic(mv.shape)  # pyright: ignore[reportUnusedCallResult]
    layer = FullyConnectedSteerableGeometricProductLayer(
        algebra,
        in_features,
        out_features,
    )
    ic(layer)  # pyright: ignore[reportUnusedCallResult]

    y: Tensor = layer(mv)

    ic(y)  # pyright: ignore[reportUnusedCallResult]
