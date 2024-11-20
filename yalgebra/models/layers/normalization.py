from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.nn import Parameter

from yalgebra.models.algebra.algebra import Algebra
from yalgebra.models.dataclass_module import DataclassModule, postinitfield

EPS = 1e-6


@dataclass(eq=False)
class NormalizationLayer(DataclassModule):
    algebra: Algebra = field(repr=False)
    in_features: int
    init: float = field(default=0.0, repr=False)

    a: Parameter = postinitfield()

    def __post_init__(self):
        size = (self.in_features, self.algebra.n_subspaces)
        self.a = Parameter(torch.full(size=size, fill_value=self.init))

    def forward(self, x: Tensor):
        """
        x: (B,I,S) Batch,Input Features,Subspaces
        """

        norms = self.algebra.norms(x)
        norms = torch.cat(norms, dim=-1)
        s_a = torch.sigmoid(self.a)
        norms = 1 + s_a * (norms - 1)  # NOTE: Interpolates between 1 and the norm
        norms = self.algebra.basis.expand_grades_to_blades(norms)
        normalized = x / (norms + EPS)

        return normalized
