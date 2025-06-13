from typing import NamedTuple, TypeVar
from collections.abc import Iterable
from itertools import chain, combinations
import math
from functools import cached_property, reduce
import operator
from os.path import commonprefix

from icecream import ic

import torch
from torch import Tensor
from torch.nn import Buffer, ModuleList, Module
from torch.types import Number

from yalgebra.dataclasses import nn_dataclass, field, postinitfield


T = TypeVar("T")


# copied from the itertools docs
def powerset(iterable: Iterable[T]) -> list[tuple[T, ...]]:
    """
    powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)
    """
    sequence = list(iterable)
    return list(
        chain.from_iterable(combinations(sequence, r) for r in range(len(sequence) + 1))
    )


def or_many(iterable: Iterable[int]) -> int:
    return reduce(operator.or_, iterable, 0)


def get_blade_name(basis_vector_names: Iterable[str], unit_name: str = "1") -> str:
    """
    Creates a blade name, by finding the common prefix of the names, and concatenating this with the unique parts of the names
    """
    names = list(basis_vector_names)
    assert len(set(names)) == len(names), "Basis vector names should be unique"

    if not names:
        return unit_name

    prefix = commonprefix(names)
    p = len(prefix)

    blade_name = "".join([name[p:] for name in names])

    return prefix + blade_name


@nn_dataclass
class Blades(Module):
    """
    a blade is just the wedge of some basis vectors
    it is also called a basis blade
    this class wraps a list of indices to blades in a multivector representation
    """

    blade_indices: Tensor = field(repr=False)
    indices: Buffer = field(init=False)

    def __post_init__(self):
        self.indices = Buffer(self.blade_indices)

    @classmethod
    def from_range(cls, start: Number, end: Number):
        indices = torch.arange(start, end)
        return cls(indices)

    @classmethod
    def from_basis_blade(cls, blade: "BasisBlade"):
        indices = torch.arange(blade.idx, blade.idx + 1)
        return cls(indices)

    def select(self, x: Tensor):
        """
        selects the part of the multivector corresponding to the blade,
        and returns a view of it
        """
        return x[..., self.indices]

    def forward(self, mv: Tensor):
        return self.select(mv)


class BasisVector(NamedTuple):
    bitmap: int
    name: str
    square: int


@nn_dataclass
class BasisBlade:
    idx: int = field(repr=False)
    bitmap: int = field()
    name: str = field()
    grade: int = field(repr=False)
    squares_to_0: bool = field(repr=False)


@nn_dataclass
class ShortLexBasis(Module):
    """
    Implements a basis based on shortlex ordering


    basis elements are represented as bitmaps
    e.g.:

    num_basis_vectors = 3

    =>

    blade  bitmap  bitmap10 index  repr
    c    = 0b000 = 0         0      ''
    e1   = 0b001 = 1         1      '1'
    e2   = 0b010 = 2         2      '2'
    e3   = 0b100 = 4         3      '3'
    e12  = 0b011 = 3         4      '12'
    e31  = 0b101 = 5         5      '13'
    e23  = 0b110 = 6         6      '23'
    e123 = 0b111 = 7         7      '123'

    index_to_bitmap = [0, 1, 2, 4, 3, 5, 6, 7]
    bitmap_to_index = [0, 1, 2, 4, 3, 5, 6, 7]
    """

    signature: tuple[int, ...] = field(repr=False)

    basis_vector_names: tuple[str, ...] = field(default=tuple(), repr=False)

    vectors: list[BasisVector] = postinitfield(repr=True)
    blades: list[BasisBlade] = postinitfield(repr=True)
    blade_grades: Buffer = postinitfield()

    bitmap_to_index: dict[int, int] = postinitfield()

    unique_grades: list[int] = postinitfield()
    subspaces: Tensor = postinitfield(repr=True)  # e.g. [1,3,3,1]

    grade_to_slice: Tensor = postinitfield()
    grade_to_blades: ModuleList = postinitfield()

    tangent_space: Blades = postinitfield()
    positional_space: Blades = postinitfield()

    signs: Buffer = postinitfield()

    def __post_init__(self):
        num_basis_vectors = len(self.signature)

        if not self.basis_vector_names:
            # e.g. ['1', '2', '3']
            self.basis_vector_names = tuple(
                f"e{i}"
                for i in (
                    range(1, num_basis_vectors + 1)
                    if self.signature[0] != 0
                    else range(num_basis_vectors)
                )
            )

        assert len(self.signature) == len(self.basis_vector_names), (
            f"signature and basis_vector_names should have the same len, got {len(self.signature)} and {len(self.basis_vector_names)}"
        )

        self.vectors = []
        for i in range(num_basis_vectors):
            basis_vector = BasisVector(
                0b1 << i,
                self.basis_vector_names[i],
                self.signature[i],
            )
            self.vectors.append(basis_vector)

        self.blades = []
        self.bitmap_to_index = dict()
        for idx, basis_vector_set in enumerate(powerset(self.vectors)):
            bitmap = or_many(bs.bitmap for bs in basis_vector_set)
            name = get_blade_name(bs.name for bs in basis_vector_set)
            squares_to_0 = any(bs.square == 0 for bs in basis_vector_set)
            grade = len(basis_vector_set)
            self.blades.append(BasisBlade(idx, bitmap, name, grade, squares_to_0))
            self.bitmap_to_index[bitmap] = idx

        self.blade_grades = Buffer(torch.tensor([b.grade for b in self.blades]))

        # comb(n, k) = the number of ways we can select k basis vectors out of n
        # e.g. comb(3, [0,1,2,3]) = [1,3,3,1]
        self.unique_grades = list(range(self.num_basis_vectors + 1))
        self.subspaces = Buffer(
            torch.tensor(
                [math.comb(self.num_basis_vectors, g) for g in self.unique_grades]
            )
        )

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
        self.grade_to_blades = ModuleList(
            [
                Blades.from_range(start.item(), end.item())
                for start, end in self.grade_to_slice
            ]
        )

        positional_mask = torch.tensor(
            [blade.squares_to_0 for blade in self.blades], dtype=torch.bool
        )
        all_indices = torch.arange(len(positional_mask))

        positional_indices = all_indices[positional_mask]
        tangential_indices = all_indices[~positional_mask]

        self.tangent_space = Blades(tangential_indices)
        self.positional_space = Blades(positional_indices)

        self.signs = Buffer(torch.tensor([1, -1]))

    @property
    def is_non_degenerate(self):
        return all([i != 0 for i in self.signature])

    def euclidean_basis(self) -> "ShortLexBasis":
        signature = []
        vector_names = []
        for s, name in zip(self.signature, self.basis_vector_names):
            if s != 0:
                signature.append(s)
                vector_names.append(name)

        return ShortLexBasis(tuple(signature), tuple(vector_names))

    def embed(self, mv: Tensor, blade: Blades, into: Tensor | None = None):
        if into is None:
            into = torch.zeros(
                *mv.shape[:-1],
                self.num_basis_blades,
                device=mv.device,
                dtype=mv.dtype,
            )
        into[..., blade.indices] = mv
        return into

    @property
    def pseudoscalar(self) -> BasisBlade:
        return self.blades[-1]

    def expand_grades_to_blades(self, mv: Tensor, dims: tuple[int, ...] = (-1,)):
        """
        expands the grade level tensor into a full blade level one along the specified dims
        by repeating the grade level entries, so they fill up the corresponding blades' slots
        """
        expanded = mv
        for dim in dims:
            expanded = expanded.repeat_interleave(self.subspaces, dim=dim)
        return expanded

    def blades_of_grade(self, grade: int) -> Blades:
        b: Blades = self.grade_to_blades[grade]  # pyright: ignore[reportAssignmentType]
        return b

    def blades_all(self) -> Blades:
        return Blades.from_range(0, self.num_basis_blades)

    def fn(self, mv: Tensor):
        e = torch.repeat_interleave(mv, self.subspaces, dim=-1)
        return e

    @property
    def num_basis_vectors(self):
        return len(self.vectors)

    @property
    def num_basis_blades(self):
        return len(self.blades)

    def e(self, blade_name: str) -> BasisBlade:
        if blade_name:
            blade_name = f"e{blade_name}"
        else:
            blade_name = "1"
        for b in self.blades:
            if b.name == blade_name:
                return b
        else:
            raise ValueError(
                f"Couldn't find blade with name {blade_name}, blades: {self.blades}"
            )

    def t(self, blade: BasisBlade) -> Tensor:
        t = torch.zeros(self.num_basis_blades)
        t[blade.idx] = 1
        return t

    @cached_property
    def alpha_signs(self):
        """
        Grade involution signs
        [ + - + - ...]
        """
        indicator = self.blade_grades % 2
        signs = self.signs[indicator]
        return signs

    @cached_property
    def beta_signs(self):
        """
        [ + + - - + + - - ...]
        """
        # [0, 0, 1, 1, 2, 2, 3, 3, ...]
        indicator = (self.blade_grades // 2) % 2
        signs = self.signs[indicator]
        return signs

    @cached_property
    def gamma_signs(self):
        """
        [ + - - + + - - + + ...
        """
        # [0, 1, 1, 2, 2, 3, 3, ...]
        indicator = ((self.blade_grades + 1) // 2) % 2
        signs = self.signs[indicator]
        return signs


def test_embed():
    basis = ShortLexBasis((1, 1, 1))

    mv = torch.arange(3) + 1

    blades = basis.blades_of_grade(1)

    full_mv = basis.embed(mv, blades)

    ic(full_mv)


def test_e123():
    basis = ShortLexBasis((1, 1, 1, 0), basis_vector_names=("e1", "e2", "e3", "e0"))
    e, t = basis.e, basis.t

    p1 = t(e("1")) + 2 * t(e("2")) + t(e("0"))
    p2 = 3 * t(e("1")) + t(e("2")) + t(e("0"))

    ic(p1)
    ic(p2)


if __name__ == "__main__":
    test_e123()
    test_embed()

    indices = torch.tensor([1, 2, 3])
    blades = Blades(indices)
    ic(blades)

    b = ShortLexBasis((1, 1, 1))
    ic(b.alpha_signs)
    ic(b.beta_signs)
    ic(b.gamma_signs)

    db = ShortLexBasis((0, 1, 1, 1))
    ic(db)
