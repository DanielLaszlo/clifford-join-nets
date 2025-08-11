import torch
from torch import Tensor
from torch.nn import Module

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.dataclasses import nn_dataclass, field, postinitfield
from yalgebra.models.algebra.metric.products import GeometricProduct
from yalgebra.models.layers.mul import FullyConnectedSteerableKernelLayer


@nn_dataclass
class FullyConnectedSteerableGeometricProductLayer(Module):
    algebra: Algebra = field(repr=False)
    in_features: int
    out_features: int
    # include_first_order: bool = True  # NOTE: this has always been set to true in the previous code
    normalization_init: float | None = 0.0
    use_per_subspace_weights: bool = True

    kernel_layer: FullyConnectedSteerableKernelLayer = postinitfield()

    def __post_init__(self):
        geometric_product_mt = self.algebra.geometric_product.multiplication_table
        self.kernel_layer = FullyConnectedSteerableKernelLayer(
            self.algebra,
            multiplication_table=geometric_product_mt,
            in_features=self.in_features,
            out_features=self.out_features,
            normalization_init=self.normalization_init,
            use_per_subspace_weights=self.use_per_subspace_weights,
        )

    def forward(self, mv: Tensor):
        return self.kernel_layer(mv)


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
