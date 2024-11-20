from dataclasses import dataclass, field
from enum import Enum

import torch
from torch import Tensor
from torch.nn import Parameter

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.models.dataclass_module import DataclassModule, postinitfield


class Invariant(Enum):
    NORM = "norm"
    MAG2 = "mag2"


@dataclass(eq=False)
class MVSiLU(DataclassModule):
    algebra: Algebra
    channels: int

    invariant: Invariant = Invariant.NORM

    a: Parameter = postinitfield(repr=True)
    b: Parameter = postinitfield(repr=True)

    def __post_init__(self):
        self.a = Parameter(torch.ones(1, self.channels, self.algebra.n_subspaces))
        self.b = Parameter(torch.zeros(1, self.channels, self.algebra.n_subspaces))

    def _norms_except_scalar(self, mv: Tensor):
        return self.algebra.norms(mv, grades=self.algebra.basis.unique_grades[1:])

    def _mag2s_except_scalar(self, mv: Tensor):
        return self.algebra.qs(mv, grades=self.algebra.basis.unique_grades[1:])

    def forward(self, mv: Tensor):
        if self.invariant == Invariant.NORM:
            norms = self._norms_except_scalar(mv)
        elif self.invariant == Invariant.MAG2:
            norms = self._mag2s_except_scalar(mv)
        else:
            raise ValueError(f"Invalid invariant: {self.invariant}")

        scalar = mv[..., :1]
        norms = torch.cat([scalar, *norms], dim=-1)

        scaled = self.a * norms + self.b
        scaled_mv = self.algebra.basis.expand_grades_to_blades(scaled)
        y = mv * torch.sigmoid(scaled_mv)
        return y


if __name__ == "__main__":
    from icecream import ic

    algebra = Algebra(signature=(1, 1, 1, 1))
    C = 10
    m = MVSiLU(algebra=algebra, channels=C, invariant=Invariant.NORM)

    y = m.forward(algebra.example(batch_size=32, features=C))

    ic(algebra)  # pyright: ignore[reportUnusedCallResult]
    ic(m)  # pyright: ignore[reportUnusedCallResult]
    ic(y)  # pyright: ignore[reportUnusedCallResult]
