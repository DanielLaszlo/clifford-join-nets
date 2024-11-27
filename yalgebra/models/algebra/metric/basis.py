from typing import NamedTuple, TypeVar
from collections.abc import Iterable
from itertools import chain, combinations
import math
from functools import reduce
import re
import operator
from dataclasses import dataclass, field
from os.path import commonprefix

import torch
from torch import Tensor
from torch.nn import Buffer, ModuleList
from torch.types import Number

from yalgebra.models.dataclass_module import DataclassModule, postinitfield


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


def print_multivector(mv: Tensor, blade_names: list[str]):
    # WARN: This function is quite inefficient, use it for debugging only
    assert mv.shape[-1] == len(blade_names)

    tensor_str = repr(mv)
    positions = [match.start() for match in re.finditer(", ", tensor_str)]

    distances = [positions[i + 1] - positions[i] for i in range(len(positions) - 1)]
    tensor_column_width = min(distances)

    header_column_width = (
        max(len(n) for n in blade_names) + 2
    )  # +1 for an extra space around the names and +1 for the comma

    if header_column_width > tensor_column_width:
        adjustment = header_column_width - tensor_column_width
        adjusted_tensor_str = tensor_str.replace(", ", ", ".ljust(2 + adjustment))
        column_width = header_column_width
    else:
        adjusted_tensor_str = tensor_str
        column_width = tensor_column_width

    padding = " " * (positions[0] - column_width + 1)

    header = padding + ",".join(f"{name:>{column_width-1}}" for name in blade_names)

    print(f"{header}")
    print(f"{adjusted_tensor_str}")


@dataclass(eq=False)
class Blades(DataclassModule):
    """
    a blade is just the wedge of some basis vectors
    it is also called a basis blade
    this class wraps a list of indices to blades in a multivector representation
    """

    start: Number
    end: Number

    indices: Tensor = field(init=False)

    def __post_init__(self):
        self.indices = Buffer(torch.arange(self.start, self.end))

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


@dataclass
class BasisBlade:
    idx: int = field(repr=False)
    bitmap: int = field()
    name: str = field()
    grade: int = field(repr=False)


@dataclass(eq=False)
class ShortLexBasis(DataclassModule):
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

    basis_vector_names: tuple[str, ...] | None = field(default=None, repr=False)

    vectors: list[BasisVector] = postinitfield(repr=True)
    blades: list[BasisBlade] = postinitfield(repr=True)

    bitmap_to_index: dict[int, int] = postinitfield()

    unique_grades: list[int] = postinitfield()
    subspaces: Tensor = postinitfield(repr=True)  # e.g. [1,3,3,1]

    grade_to_slice: Tensor = postinitfield()
    grade_to_blades: ModuleList = postinitfield()

    def __post_init__(self):
        num_basis_vectors = len(self.signature)
        if self.basis_vector_names is None:
            # e.g. ['1', '2', '3']
            self.basis_vector_names = tuple(f"e{i+1}" for i in range(num_basis_vectors))

        assert len(self.signature) == len(
            self.basis_vector_names
        ), f"signature and basis_vector_names should have the same len, got {len(self.signature)} and {len(self.basis_vector_names)}"

        basis_vector_bitmaps = [0b1 << i for i in range(num_basis_vectors)]

        self.vectors = [
            BasisVector(bitmap=bitmap, name=name)
            for bitmap, name in zip(basis_vector_bitmaps, self.basis_vector_names)
        ]

        self.blades = []
        self.bitmap_to_index = dict()
        for idx, basis_vector_set in enumerate(powerset(self.vectors)):
            bitmap = or_many(bs.bitmap for bs in basis_vector_set)
            name = get_blade_name(bs.name for bs in basis_vector_set)
            grade = len(basis_vector_set)
            self.blades.append(BasisBlade(idx, bitmap, name, grade))
            self.bitmap_to_index[bitmap] = idx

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
            [Blades(start.item(), end.item()) for start, end in self.grade_to_slice]
        )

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
        return Blades(0, self.num_basis_blades)

    def fn(self, mv: Tensor):
        e = torch.repeat_interleave(mv, self.subspaces, dim=-1)
        return e

    @property
    def num_basis_vectors(self):
        return len(self.vectors)

    @property
    def num_basis_blades(self):
        return len(self.blades)

    def e(self, *basis_vector_indices: int) -> BasisBlade:
        bitmap = 0
        for i in basis_vector_indices:
            bitmap |= 0b1 << i
        index = self.bitmap_to_index[bitmap]
        return self.blades[index]

    def t(self, blade: BasisBlade) -> Tensor:
        t = torch.zeros(self.num_basis_blades)
        t[blade.idx] = 1
        return t

    @property
    def blade_grades(self):
        return torch.tensor([b.grade for b in self.blades])
