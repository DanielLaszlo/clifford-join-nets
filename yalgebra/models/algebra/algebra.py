import math
from dataclasses import dataclass, field
from typing import List

import torch
from torch import nn

from yalgebra.models.algebra.metric import ShortLexBasisBladeOrder


@dataclass
class Algebra:
    """
    signature describes what the basis vectors square to
    """

    signature: List[int]
    num_basis_vectors: int = field(init=False, repr=False)
    representation_length: int = field(init=False, repr=False)
    metric: torch.Tensor = field(init=False, repr=False)
    subspaces: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self):
        super().__init__()

        self.num_basis_vectors = len(self.signature)
        self.basis_blade_order = ShortLexBasisBladeOrder(self.num_basis_vectors)
        self.grades = list(range(self.num_basis_vectors + 1))

        # in a multivector each of the basis vectors are either active or inactive
        self.representation_length = 2**self.num_basis_vectors

        self.metric = torch.as_tensor(self.signature)
        # comb(n, k) = the number of ways we can select k basis vectors out of n
        self.subspaces = torch.tensor(
            [math.comb(self.num_basis_vectors, g) for g in self.grades]
        )

    def example(self, batch_size: int, features: int):
        return torch.ones(batch_size, features, self.representation_length)

    def embed(self, tensor: torch.Tensor, tensor_index: List[int]):
        """ """
        # TODO: this feels quite wasteful, and sparse...
        mv = torch.zeros(
            *tensor.shape[:-1],
            self.representation_length,
            device=tensor.device,
            dtype=tensor.dtype
        )

        mv[..., tensor_index] = tensor
        return mv

    @property
    def n_subspaces(self):
        """
        This is the number of subspaces in this algebra, i.e. [scalar, vector, bivector, trivector, ...]
        It's basically dim + 1 (+1 comes from the scalar part)
        """
        return self.num_basis_vectors + 1


if __name__ == "__main__":
    from icecream import ic

    a = Algebra(signature=[1, 1, 1])
    ic(a)
