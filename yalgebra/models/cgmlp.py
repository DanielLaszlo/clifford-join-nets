from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.nn import MSELoss, Sequential

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.models.dataclass_module import DataclassModule, postinitfield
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

    algebra: Algebra = postinitfield(repr=True)
    net: Sequential = postinitfield()
    loss: MSELoss = postinitfield()

    def __post_init__(self):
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

        self.net = Sequential(first_layer, *hidden_layers, last_layer)
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor) -> tuple[Tensor, Loss]:
        grade1 = self.algebra.basis.blades_of_grade(1)

        mv = self.algebra.basis.embed(mv, grade1)
        predictions: Tensor = self.net(mv)
        pseudoscalar_grade = self.algebra.basis.unique_grades[-1]
        blades = self.algebra.basis.blades_of_grade(pseudoscalar_grade)
        y = blades.select(predictions)

        # Squeeze the channel
        y = y.squeeze()

        loss: Tensor = self.loss(y, target)
        return loss,mean(), Loss(loss)


if __name__ == "__main__":
    from icecream import ic

    model = O3CGMLP()
    ic(model)  # pyright: ignore[reportUnusedCallResult]

    points = torch.randn(62, 3, 3)
    products = torch.det(points) / 10
    loss: Loss = model(points, products)

    ic(loss)  # pyright: ignore[reportUnusedCallResult]

    ic(list(model.parameters()))  # pyright: ignore[reportUnusedCallResult]
