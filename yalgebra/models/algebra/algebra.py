import math
from dataclasses import dataclass, field
from typing import List

import torch

from .metric import MultiplicationTable, ShortLexBasisBladeOrder, Blades


postinitfield = field(init=False, repr=False)


@dataclass
class GradeSelection:
    representation_length: int
    subspaces: torch.Tensor  # e.g. [1,3,3,1]
    grade_to_slice: torch.Tensor = postinitfield  # e.g. [0:1, 1:4, 4:7, 7:8]
    # grade_to_indices: List[torch.Tensor] = postinitfield

    def __post_init__(self):
        # e.g. [1,4,7,8]
        ends = self.subspaces.cumsum(0)
        # e.g. [0,1,4,7]
        starts = torch.zeros_like(ends)
        starts[1:] = ends[:-1]
        # e.g. tensor([[0, 1],
        #              [1, 4],
        #              [4, 7],
        #              [7, 8]])
        self.grade_to_slice = torch.stack([starts, ends], dim=1)
        self.grade_to_blades = [
            Blades(torch.arange(start.item(), end.item()))
            for start, end in self.grade_to_slice
        ]
        # indices = torch.arange(self.representation_length)
        # self.grade_to_indices = [indices[s[0] : s[1]] for s in self.grade_to_slice]

    def blades(self, grade: int) -> Blades:
        b = self.grade_to_blades[grade]
        return b


@dataclass
class Algebra:
    """
    signature describes what the basis vectors square to
    """

    signature: List[int]

    basis_blade_order: ShortLexBasisBladeOrder = field(init=False)
    num_basis_vectors: int = postinitfield
    grades: List[int] = postinitfield
    representation_length: int = postinitfield

    grade_to_slice: torch.Tensor = postinitfield

    metric: torch.Tensor = postinitfield
    subspaces: torch.Tensor = postinitfield

    basis_blade_grades: torch.Tensor = postinitfield
    even_grades: torch.Tensor = postinitfield
    odd_grades: torch.Tensor = postinitfield

    cayley: MultiplicationTable = postinitfield

    def __post_init__(self):
        super().__init__()

        # Layout
        self.basis_blade_order = ShortLexBasisBladeOrder(signature=self.signature)
        self.num_basis_vectors = self.basis_blade_order.num_basis_vectors
        self.grades = list(range(self.num_basis_vectors + 1))
        self.representation_length = self.basis_blade_order.representation_length

        # Tensors
        self.metric = torch.as_tensor(self.signature)

        # comb(n, k) = the number of ways we can select k basis vectors out of n
        # e.g. [1,3,3,1]
        self.subspaces = torch.tensor(
            [math.comb(self.num_basis_vectors, g) for g in self.grades]
        )

        self.grade_selection = GradeSelection(
            representation_length=self.representation_length, subspaces=self.subspaces
        )


        self.cayley = self.basis_blade_order.construct_gmt()

    def example(self, batch_size: int, features: int):
        return torch.ones(batch_size, features, self.representation_length)

    def geometric_product(self, a: torch.Tensor, b: torch.Tensor):
        self.cayley.forward(a, b)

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

    @cached_property
    def alpha_signs(self):
        """
        [ + - + - ...]
        """
        # [0,  1,  0,  1, ...]
        indicator = self.basis_blade_grades % 2
        signs = self.signs[indicator]
        return signs

    @cached_property
    def beta_signs(self):
        """
        [ + + - - + + - - ...]
        """
        # [0, 0, 1, 1, 2, 2, 3, 3, ...]
        indicator = (self.basis_blade_grades // 2) % 2
        signs = self.signs[indicator]
        return signs

    @cached_property
    def gamma_signs(self):
        """
        [ + - - + + - - + + ...
        """
        # [0, 1, 1, 2, 2, 3, 3, ...]
        indicator = ((self.basis_blade_grades + 1) // 2) % 2
        signs = self.signs[indicator]
        return signs


if __name__ == "__main__":
    from icecream import ic

    a = Algebra(signature=[1, 1, 1])
    ic(a)

    gs = GradeSelection(representation_length=8, subspaces=torch.tensor([1, 3, 3, 1]))
    ic(gs)

    grade2slice = [gs.blades(i) for i in range(4)]
    ic(grade2slice)

    x = torch.randn(2, 8)
    ic(x)
    b = grade2slice[1]
    y = b.select(x)
    ic(y)
