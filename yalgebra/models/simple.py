import torch
from torch import Tensor
from torch.nn import MSELoss, Parameter, Sequential, Module

from yalgebra.dataclasses import nn_dataclass, postinitfield
from yalgebra.models.algebra.algebra import Algebra
from yalgebra.models.algebra.metric.products import MultiplicationTable
from yalgebra.models.layers.gp import FullyConnectedSteerableGeometricProductLayer

from .base import Loss


@nn_dataclass
class WedgeAndBias(Module):
    algebra: Algebra

    wedge: MultiplicationTable = postinitfield()
    bias: Parameter = postinitfield()
    loss: MSELoss = postinitfield()

    def __post_init__(self):
        self.wedge = self.algebra.geometric_product.construct_omt()
        self.bias = Parameter(torch.ones(1))
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor):
        y = self.wedge(mv[:, 0], mv[:, 1]) + self.bias
        loss = self.loss(y, target)

        return loss.mean(), Loss(loss)


@nn_dataclass
class SimpleMLP(Module):
    algebra: Algebra

    in_features: int = 3
    hidden_features: int = 32
    num_layers: int = 6
    out_features: int = 1

    net: Sequential = postinitfield()
    loss: MSELoss = postinitfield()

    def __post_init__(self):
        first_layer = FullyConnectedSteerableGeometricProductLayer(
            algebra=self.algebra,
            in_features=self.in_features,
            out_features=self.out_features,
        )
        self.net = Sequential(first_layer)
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor) -> tuple[Tensor, Loss]:
        predictions: Tensor = self.net(mv)
        loss: Tensor = self.loss(predictions, target)

        return loss.mean(), Loss(loss)


if __name__ == "__main__":
    from icecream import ic

    from yalgebra.models.algebra.metric.basis import ShortLexBasis
    from yalgebra.models.algebra.metric.products import GeometricProduct

    signature = (0, 1, 1, 1)
    algebra = Algebra(signature)
    model = SimpleMLP(algebra=algebra, in_features=2, out_features=1)
    ic(model)

    input_mv = torch.randn(8, 2, 16)

    basis = ShortLexBasis(signature)
    gp = GeometricProduct(basis)

    wedge = gp.construct_omt()

    target = wedge.multiply(input_mv[:, :1], input_mv[:, 1:])
    loss: Loss = model(input_mv, target)

    ic(loss)

    ic(list(model.parameters()))
