from functools import cached_property
from itertools import product

import torch
from torch import Tensor
from torch.nn import Module, Buffer

from yalgebra.dataclasses import nn_dataclass, postinitfield

from .metric import GeometricProduct, MultiplicationTable, ShortLexBasis, Blades
from .metric.products import EuclideanJoin, PGAJoin, compile_join


def smooth_abs_sqrt(x: Tensor, eps: float = 1e-16):
    return (x**2 + eps) ** 0.25


@nn_dataclass
class Algebra(Module):
    """
    This is a representation of a Clifford Algebra
    the signature describes what the basis vectors square to
    """

    signature: tuple[int, ...]

    basis: ShortLexBasis = postinitfield(repr=True)

    basis_blade_grades: Tensor = postinitfield()
    even_grades: Tensor = postinitfield()
    odd_grades: Tensor = postinitfield()

    cayley: MultiplicationTable = postinitfield()
    join_product: MultiplicationTable = postinitfield()

    signs: Tensor = postinitfield()
    all_blades: Blades = postinitfield()

    def __post_init__(self):
        # Layout
        assert isinstance(self.signature, tuple), (
            "Algebra expects the passed signature to be of type tuple[int]"
        )
        self.basis = ShortLexBasis(signature=self.signature)

        # Tensors

        # represents the grade of a basis blade, e.g. [0, 1, 1, 1, 2, 2, 2, 3] for Cl(3), meaning that c has grade 0, e1, e2, e3 has grade 1, e12, e23, e31 has grade 2, and e123 has grade3
        self.basis_blade_grades = Buffer(self.basis.blade_grades)
        self.even_grades = Buffer(self.basis_blade_grades % 2 == 0)
        self.odd_grades = Buffer(self.basis_blade_grades % 2 == 1)

        gp = GeometricProduct(self.basis)
        self.cayley = gp.multiplication_table

        if self.basis.is_non_degenerate:
            join = EuclideanJoin(self.basis)
        else:
            join = PGAJoin(self.basis)
        self.join_product = compile_join(join)

        self.signs = Buffer(torch.tensor([1, -1]))

        self.all_blades = Blades.from_range(0, self.basis.num_basis_blades)

    def example(self, batch_size: int, features: int):
        return torch.ones(
            batch_size,
            features,
            self.basis.num_basis_blades,
            device=next(self.buffers()).device,
        )

    def geometric_product(
        self,
        a: Tensor,
        b: Tensor,
        blades: tuple[Blades, Blades, Blades] | None = None,
    ):
        if blades is None:
            blades = (self.all_blades, self.all_blades, self.all_blades)

        l, o, r = blades
        cayley = self.cayley.subtable(l, o, r)

        p = cayley.multiply(a, b)

        return p

    @cached_property
    def geometric_product_paths(self):
        """
        This property collects the grade-interdependence, when multiplying two multivectors i.e. what grades does the resulting multivector have, if the multiplicands have a given grade.
        Multiplying two multivectors of different grades will produce a new multivector, that will consist of parts with different grades.
         We would like to store what kind of paths yield a non-zero result, so that we can parameterize these.

        """
        grade2blades = [self.basis.blades_of_grade(g) for g in self.basis.unique_grades]

        n_subspaces = self.n_subspaces
        paths = torch.zeros((n_subspaces, n_subspaces, n_subspaces), dtype=torch.bool)

        indices = list(range(len(grade2blades)))
        for i, j, k in product(indices, indices, indices):
            l, o, r = grade2blades[i], grade2blades[j], grade2blades[k]
            subtable = self.cayley.subtable(l, o, r)
            paths[i, j, k] = subtable.has_nonzero()

        return paths

    @cached_property
    def join_paths(self):
        """
        This property collects the grade-interdependence, when multiplying two multivectors i.e. what grades does the resulting multivector have, if the multiplicands have a given grade.
        Multiplying two multivectors of different grades will produce a new multivector, that will consist of parts with different grades.
         We would like to store what kind of paths yield a non-zero result, so that we can parameterize these.

        """
        cayley = self.join_product

        grade2blades = [self.basis.blades_of_grade(g) for g in self.basis.unique_grades]

        n_subspaces = self.n_subspaces
        paths = torch.zeros((n_subspaces, n_subspaces, n_subspaces), dtype=torch.bool)

        indices = list(range(len(grade2blades)))
        for i, j, k in product(indices, indices, indices):
            l, o, r = grade2blades[i], grade2blades[j], grade2blades[k]
            subtable = cayley.subtable(l, o, r)
            paths[i, j, k] = subtable.has_nonzero()

        return paths

    @property
    def n_subspaces(self):
        """
        This is the number of subspaces in this algebra, i.e. [scalar, vector, bivector, trivector, ...]
        It's basically dim + 1 (+1 comes from the scalar part)
        """
        return self.basis.num_basis_vectors + 1

    def alpha(self, mv: Tensor, blades: Blades | None = None):
        """
        This is just the grade involution,
        odd grade elements in the multivector get a negative sign
        """
        signs = self.basis.alpha_signs

        if blades is not None:
            signs = blades.select(signs)

        return mv * signs

    def beta(self, mv: Tensor, blades: Blades | None = None):
        """
        This is just the adjoint/reversion function
        """
        if blades is None:
            blades = self.all_blades

        signs = blades.select(self.basis.beta_signs)

        # WARN: There was an mv.clone() here before, do we actually need that?
        adjusted = signs * mv
        return adjusted

    def b(
        self,
        x: Tensor,
        y: Tensor,
        blade_pair: tuple[Blades, Blades] | None = None,
    ):
        if blade_pair is None:
            blade_pair = (self.all_blades, self.all_blades)
        l, r = blade_pair
        o = Blades.from_range(0, 1).to(l.blade_indices.device)
        r = self.geometric_product(self.beta(x, blades=l), y, blades=(l, o, r))
        return r

    def q(self, mv: Tensor, blades: Blades | None = None):
        if blades is None:
            blades = self.all_blades
        blade_pair = (blades, blades)
        r = self.b(mv, mv, blade_pair)
        return r

    def qs(self, mv: Tensor, grades: list[int] | None = None) -> list[Tensor]:
        if grades is None:
            grades = self.basis.unique_grades

        qs: list[Tensor] = []
        for grade in grades:
            blades = self.basis.blades_of_grade(grade)
            x = blades.select(mv)
            q = self.q(x, blades=blades)
            qs.append(q)
        return qs

    def norm(self, mv: Tensor, blades: Blades | None = None):
        if blades is None:
            blades = self.all_blades
        q = self.q(mv, blades)
        s = smooth_abs_sqrt(q)
        return s

    def norms(self, mv: Tensor, grades: list[int] | None = None) -> list[Tensor]:
        if grades is None:
            grades = self.basis.unique_grades

        norms: list[Tensor] = []
        for grade in grades:
            blades = self.basis.blades_of_grade(grade)
            x = blades.select(mv)
            n = self.norm(x, blades=blades)
            norms.append(n)

        return norms


def test1():
    from icecream import ic

    a = Algebra(signature=(1, 1, 1))
    ic(a)

    gs = a.basis
    ic(gs)

    grade2slice = [gs.blades_of_grade(i) for i in range(4)]
    ic(grade2slice)

    x = torch.randn(2, 8)
    ic(x)
    b = grade2slice[1]
    y = b.select(x)
    ic(y)

    ex = a.example(3, 4)
    ic(ex)

    norms = a.norms(ex)
    ic(norms)

    ic(hash(a))


if __name__ == "__main__":
    # test1()
    from icecream import ic

    algebra = Algebra((1, 1))

    algebra.b

    mv = algebra.example(2, 1) * torch.tensor([1, 2, 3, 4])

    _ = ic(algebra.beta(mv))

    norm = algebra.norm(mv)
    ic(norm)

    # b = Blades(3, 6)
    b = Blades.from_range(0, 4)
    a = Blades.from_range(0, 4)
    mvb = b.select(mv)
    ic(mvb)
    # mv2 = algebra.geometric_product(mvb, algebra.beta(mvb, b), blades=(b, a, b))
    # _ = ic(mv2)

    # mv3 = algebra.geometric_product(mvb, mvb, blades=(b, a, b))
    mvb_reverse = algebra.beta(mvb, b)
    ic(mvb_reverse)
    mv3 = algebra.geometric_product(mvb, mvb_reverse, blades=(b, a, b))
    _ = ic(mv3)
