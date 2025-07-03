from torch import Tensor
from torch.nn import Module

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.dataclasses import nn_dataclass, field, postinitfield
from yalgebra.models.layers.mul import FullyConnectedSteerableKernelLayer


@nn_dataclass
class FullyConnectedSteerableGeometricProductJoinLayer(Module):
    algebra: Algebra = field(repr=False)
    in_features: int
    out_features: int
    # include_first_order: bool = True  # NOTE: this has always been set to true in the previous code
    normalization_init: float | None = 0.0

    kernel_layer: FullyConnectedSteerableKernelLayer = postinitfield(repr=False)

    def __post_init__(self):
        join_mt = self.algebra.join
        geometric_product_mt = self.algebra.geometric_product.multiplication_table
        merged_mt = join_mt.add(geometric_product_mt)
        self.kernel_layer = FullyConnectedSteerableKernelLayer(
            algebra=self.algebra,
            multiplication_table=merged_mt,
            in_features=self.in_features,
            out_features=self.out_features,
            normalization_init=self.normalization_init,
        )

    def forward(self, mv: Tensor):
        y = self.kernel_layer(mv)
        return y
