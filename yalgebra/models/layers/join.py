from torch import Tensor
from torch.nn import Module

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.dataclasses import nn_dataclass, field, postinitfield
from yalgebra.models.layers.mul import FullyConnectedSteerableKernelLayer


@nn_dataclass
class FullyConnectedSteerableJoinLayer(Module):
    algebra: Algebra = field(repr=False)
    in_features: int
    out_features: int
    # include_first_order: bool = True  # NOTE: this has always been set to true in the previous code
    normalization_init: float | None = 0.0

    kernel_layer: FullyConnectedSteerableKernelLayer = postinitfield(repr=False)

    def __post_init__(self):
        join_mt = self.algebra.join
        self.kernel_layer = FullyConnectedSteerableKernelLayer(
            algebra=self.algebra,
            multiplication_table=join_mt,
            in_features=self.in_features,
            out_features=self.out_features,
            normalization_init=self.normalization_init,
        )

    def forward(self, mv: Tensor):
        y = self.kernel_layer(mv)
        return y


if __name__ == "__main__":
    from icecream import ic

    algebra = Algebra(signature=(1, 1, 1))
    ic(algebra)

    in_features = 10
    out_features = 20

    mv = algebra.example(batch_size=16, features=in_features)
    ic(mv.shape)
    layer = FullyConnectedSteerableJoinLayer(
        algebra,
        in_features,
        out_features,
    )
    ic(layer)

    y: Tensor = layer(mv)

    ic(y)
