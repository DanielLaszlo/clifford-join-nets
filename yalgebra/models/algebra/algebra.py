import math
from dataclasses import dataclass, field
from functools import cached_property

import torch

from .metric import MultiplicationTable, ShortLexBasisBladeOrder, Blades


def smooth_abs_sqrt(x: torch.Tensor, eps: float = 1e-16):
    return (x**2 + eps) ** 0.25


postinitfield = field(init=False, repr=False)  # pyright: ignore[reportAny]


@dataclass
class GradeSelection:
    num_basis_blades: int
    subspaces: torch.Tensor  # e.g. [1,3,3,1]
    grade_to_slice: torch.Tensor = postinitfield  # e.g. [0:1, 1:4, 4:7, 7:8]
    grade_to_blades: list[Blades] = postinitfield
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
        # indices = torch.arange(self.num_basis_blades)
        # self.grade_to_indices = [indices[s[0] : s[1]] for s in self.grade_to_slice]

    def blades(self, grade: int) -> Blades:
        b = self.grade_to_blades[grade]
        return b


@dataclass
class Algebra:
    """
    signature describes what the basis vectors square to
    """

    signature: list[int]

    basis_blade_order: ShortLexBasisBladeOrder = field(init=False)
    num_basis_vectors: int = postinitfield
    grades: list[int] = postinitfield
    num_basis_blades: int = postinitfield

    grade_to_slice: torch.Tensor = postinitfield

    metric: torch.Tensor = postinitfield
    subspaces: torch.Tensor = postinitfield
    grade_selection: GradeSelection = postinitfield

    basis_blade_grades: torch.Tensor = postinitfield
    even_grades: torch.Tensor = postinitfield
    odd_grades: torch.Tensor = postinitfield

    cayley: MultiplicationTable = postinitfield

    signs: torch.Tensor = torch.tensor([1, -1])

    def __post_init__(self):
        super().__init__()

        # Layout
        self.basis_blade_order = ShortLexBasisBladeOrder(signature=self.signature)
        self.num_basis_vectors = self.basis_blade_order.num_basis_vectors
        self.grades = list(range(self.num_basis_vectors + 1))
        self.num_basis_blades = self.basis_blade_order.representation_length

        # Tensors
        self.metric = torch.as_tensor(self.signature)

        # comb(n, k) = the number of ways we can select k basis vectors out of n
        # e.g. [1,3,3,1]
        self.subspaces = torch.tensor(
            [math.comb(self.num_basis_vectors, g) for g in self.grades]
        )

        self.grade_selection = GradeSelection(
            num_basis_blades=self.num_basis_blades, subspaces=self.subspaces
        )

        # represents the grade of a basis blade, e.g. [0, 1, 1, 1, 2, 2, 2, 3] for Cl(3), meaning that c has grade 0, e1, e2, e3 has grade 1, e12, e23, e31 has grade 2, and e123 has grade3
        self.basis_blade_grades = torch.tensor(self.basis_blade_order.grades)
        self.even_grades = self.basis_blade_grades % 2 == 0
        self.odd_grades = torch.logical_not(self.even_grades)

        self.cayley = self.basis_blade_order.construct_gmt()

    @cached_property
    def all_blades(self) -> Blades:
        f = Blades.full(self.num_basis_blades)
        return f

    def example(self, batch_size: int, features: int):
        return torch.ones(batch_size, features, self.num_basis_blades)

    def geometric_product(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        blades: tuple[Blades, Blades, Blades] | None = None,
    ):
        if blades is None:
            cayley = self.cayley
        else:
            l, o, r = blades
            a = l.select(a)
            b = r.select(b)
            cayley = self.cayley.subtable(l, o, r)
        p = cayley.multiply(a, b)
        return p

    def embed(self, tensor: torch.Tensor, blade: Blades):
        """ """
        # TODO: this feels quite wasteful, and super sparse...
        mv = torch.zeros(
            *tensor.shape[:-1],
            self.num_basis_blades,
            device=tensor.device,
            dtype=tensor.dtype
        )

        # TODO: Test this
        blade.select(mv)[...] = tensor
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

    def beta(self, mv: torch.Tensor, blades: Blades | None = None):
        if blades is None:
            signs = self.beta_signs
        else:
            mv = blades.select(mv)
            signs = blades.select(self.beta_signs)

        # WARN: There was an mv.clone() here before, do we actually need that?
        adjusted = signs * mv
        return adjusted

    def bladed_beta(self, mv: torch.Tensor, blades: Blades):
        mv = blades.select(mv)
        signs = blades.select(self.beta_signs)
        # WARN: There was an mv.clone() here before, do we actually need that?
        adjusted = signs * mv
        return adjusted

    def b(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        blade_pair: tuple[Blades, Blades] | None = None,
    ):
        if blade_pair is None:
            beta_blades = None
            blade_triple = None
        else:
            l, r = blade_pair
            beta_blades = l
            blade_triple = (l, Blades(torch.tensor([0])), r)

        r = self.geometric_product(
            self.beta(x, blades=beta_blades), y, blades=blade_triple
        )
        return r

    def bladed_b(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        blade_pair: tuple[Blades, Blades],
    ):
        l, r = blade_pair
        beta = self.bladed_beta(x, blades=l)
        r = self.geometric_product(beta, y, blades=(l, Blades(torch.tensor([0])), r))
        return r

    def q(self, mv: torch.Tensor, blades: Blades | None = None):
        if blades is not None:
            blade_pair = (blades, blades)
        else:
            blade_pair = None
        r = self.b(mv, mv, blade_pair)
        return r

    def bladed_q(self, mv: torch.Tensor, blades: Blades):
        blade_pair = (blades, blades)
        b = self.bladed_b(mv, mv, blade_pair)
        return b

    def bladed_norm(self, mv: torch.Tensor, blades: Blades):
        q = self.bladed_q(mv, blades)
        blade_pair = (blades, blades)
        r = self.b(mv, mv, blade_pair)
        return r

    def norm(self, mv: torch.Tensor, blades: Blades | None = None):
        q = self.q(mv, blades)
        s = smooth_abs_sqrt(q)
        return s


if __name__ == "__main__":
    from icecream import ic

    a = Algebra(signature=[1, 1, 1])
    _ = ic(a)

    gs = GradeSelection(num_basis_blades=8, subspaces=torch.tensor([1, 3, 3, 1]))
    ic(gs)

    grade2slice = [gs.blades(i) for i in range(4)]
    ic(grade2slice)

    x = torch.randn(2, 8)
    ic(x)
    b = grade2slice[1]
    y = b.select(x)
    ic(y)
