from dataclasses import dataclass, field
from typing import override

import torch
from torch import nn, Tensor
from torch.nn import MSELoss

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.models.dataclass_module import DataclassModule
from yalgebra.models.layers.gp import FullyConnectedSteerableGeometricProductLayer
from yalgebra.models.layers.mvsilu import MVSiLU

from .base import Loss


# NOTE: if eq=True (by default), @dataclass will set __hash__ to None, marking this class explicitly unhashable, which conflicts with pytorch's mechanisms
@dataclass(eq=False)
class O3CGMLP(DataclassModule):
    in_features: int = 3
    hidden_features: int = 32
    out_features: int = 1
    num_layers: int = 6
    init_normalization: float = 0.0

    algebra: Algebra = field(init=False)
    net: nn.Sequential = field(init=False)
    loss: nn.MSELoss = field(init=False)

    def __post_init__(self):
        super().__init__()

        self.algebra = Algebra((1, 1, 1))

        first_layer = FullyConnectedSteerableGeometricProductLayer(
            algebra=self.algebra,
            in_features=self.in_features,
            out_features=self.hidden_features,
        )

        hidden_layers = [
            MVSiLU(algebra=self.algebra, channels=self.hidden_features)
            for _ in range(self.num_layers - 1)
        ]

        last_layer = FullyConnectedSteerableGeometricProductLayer(
            algebra=self.algebra,
            in_features=self.hidden_features,
            out_features=self.out_features,
        )

        self.net = nn.Sequential(first_layer, *hidden_layers, last_layer)
        self.loss = MSELoss(reduction="none")

    @override
    def forward(self, mv: Tensor, target: Tensor) -> Loss:
        grade1 = self.algebra.basis.blades_of_grade(1)
        mv = self.algebra.embed(mv, grade1)
        predictions: Tensor = self.net(mv)
        pseudoscalar_grade = self.algebra.basis.unique_grades[-1]
        blades = self.algebra.basis.blades_of_grade(pseudoscalar_grade)
        y = blades.select(predictions)

        # Squeeze the channel
        y = y.squeeze()

        loss: Tensor = self.loss(y, target)
        return Loss(loss.mean(), loss)


if __name__ == "__main__":
    from icecream import ic

    model = O3CGMLP()
    ic(model)  # pyright: ignore[reportUnusedCallResult]

    points = torch.randn(62, 3, 3)
    products = torch.det(points) / 10
    loss: Loss = model(points, products)

    ic(loss)  # pyright: ignore[reportUnusedCallResult]

    ic(list(model.parameters()))  # pyright: ignore[reportUnusedCallResult]
