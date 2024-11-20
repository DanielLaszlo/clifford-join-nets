from typing import Callable, NamedTuple, TypeVar
from collections.abc import Iterable
from itertools import product, chain, combinations
import math
from functools import cached_property, reduce
import re
import operator
from dataclasses import dataclass, field
from os.path import commonprefix

import torch
from torch import Tensor
from torch.nn import Buffer, ModuleList
from torch.types import Number

import numpy as np

from yalgebra.debug.tables import print_multiplication_table
from yalgebra.models.dataclass_module import DataclassModule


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

    vectors: list[BasisVector] = field(init=False)
    blades: list[BasisBlade] = field(init=False)

    bitmap_to_index: dict[int, int] = field(init=False, repr=False)

    unique_grades: list[int] = field(init=False, repr=False)
    subspaces: Tensor = field(init=False)  # e.g. [1,3,3,1]

    grade_to_slice: Tensor = field(init=False, repr=False)
    grade_to_blades: ModuleList = field(init=False, repr=False)

    def __post_init__(self):
        num_basis_vectors = len(self.signature)
        if self.basis_vector_names is None:
            # e.g. ['1', '2', '3']
            self.basis_vector_names = tuple(f"{i+1}" for i in range(num_basis_vectors))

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


def count_set_bits(n: int):
    count = 0
    while n != 0:
        n &= n - 1  # Clear the lowest set bit
        count += 1
    return count


def canonical_reordering_sign_euclidean(bitmap_a: int, bitmap_b: int):
    """
    Computes the sign for the product of bitmap_a and bitmap_b
    assuming a euclidean metric

    Does this by shifting bitmap_a to the right, and at each shift checking how many "swaps" happened (by looking at the overlapping "bits")

    e.g. e3 * e12
        100 * 011 = (-1)^c * 111, we need to swap twice (e3e1)e2 => e1(e3e2) => e1e2e3
        the algorithm is
            we shift the bits of e3 to the right, and check how many overlaps there are at each shift
            at each shift the overlapping bits mean that we have to swap those corresponding basis vectors, to get the final basis element

    the algorithm works from the bottom of this description
    011 (e12 = e1e2)
    ---
    000 => this is the end condition, we are done, there are 2 swaps, which is even, and (-1)^(even) = +1, so the sign is positive
    001 => 1 overlapping bit, this represents the swap (e3e1)e2 -> (e1e3)e2
    010 => 1 overlapping bit, this represents the swap e1(e3e2) -> e1(e2e3)
    100 (e3) => no overlapping bits
    """
    swaps = 0
    a = bitmap_a >> 1
    while a != 0:
        swaps += count_set_bits(a & bitmap_b)
        a >>= 1

    sign = 1 if (swaps % 2) == 0 else -1

    return sign


def bits(n: int):
    while n:
        yield n & 1
        n >>= 1


def canonical_reordering_sign(bitmap_a: int, bitmap_b: int, metric: tuple[int, ...]):
    """
    Computes the sign for the product of bitmap_a and bitmap_b given the supplied metric
    This is almost the same as the euclidean above, but now we also have to take into account, that some vectors might square to -1
    e.g.
    let's say we have Cl(2, 1), so e1 ^ 2 = e2 ^ 2 = 1, and e3 ^ 2 = -1
    now e3 * e1e2e3 = -e1e2
    because e3 * e1e2e3 = (e3e1)e2e3 = -e1(e3e2)e3 = --e1e2(e3e3) = ---e1e2
    so basically any basis vector that squares to -1 and is present in both operands, will contribute an extra -1 sign

    NOTE: Seems like here we already resolve the squaring of the basis vectors
    """
    bitmap = bitmap_a & bitmap_b
    output_sign = canonical_reordering_sign_euclidean(bitmap_a, bitmap_b)
    for i, bit in enumerate(bits(bitmap)):
        if bit:
            output_sign *= metric[i]

    return output_sign


def gmt_element(bitmap_a: int, bitmap_b: int, sig_array: tuple[int, ...]):
    """
    Element of the geometric multiplication table given blades a, b.
    The implementation used here is described in :cite: `ga4cs` chapter 19.
    """
    output_sign = canonical_reordering_sign(bitmap_a, bitmap_b, sig_array)
    output_bitmap = bitmap_a ^ bitmap_b
    return output_bitmap, output_sign


@dataclass(frozen=True)
class MTView:
    """
    This class is used to view only a part of a multiplication table,
    this part is defined by the blades
    """

    left: Blades
    out: Blades
    right: Blades

    @staticmethod
    def default(basis: ShortLexBasis):
        b = Blades(0, basis.num_basis_blades)
        return MTView(b, b, b)


_empty_blade = Blades(0, 0)
_UNSET_BLADES = MTView(_empty_blade, _empty_blade, _empty_blade)


@dataclass(eq=False)
class MultiplicationTable(DataclassModule):
    basis: ShortLexBasis

    operand_indices: Tensor
    values: Tensor

    view: MTView = field(default=_UNSET_BLADES, repr=False)

    cayley: Buffer = field(init=False)

    def __post_init__(self):
        # operand_indices should have shape [3, B, B]
        # and mult_table_vals should have shape [B, B]
        assert (
            self.operand_indices.shape[0] == 3 and len(self.operand_indices.shape) == 2
        )
        assert self.values.shape[0] == self.operand_indices.shape[1]

        if self.view == _UNSET_BLADES:
            self.view = MTView.default(self.basis)

        B = self.basis.num_basis_blades
        mul_table = torch.sparse_coo_tensor(
            indices=self.operand_indices,
            values=self.values,
            size=(B, B, B),
        )

        # NOTE: we have densified here, which is probably quite inefficient
        self.cayley = Buffer(mul_table.coalesce().to_dense())

    def print_table(self, title: str = "Multiplication Table"):
        B = self.basis.num_basis_blades
        table = np.zeros((B, B), dtype="<U10")

        l, o, r = self.view.left.indices, self.view.out.indices, self.view.right.indices
        lm = torch.isin(self.operand_indices[0], l)
        om = torch.isin(self.operand_indices[1], o)
        rm = torch.isin(self.operand_indices[2], r)
        mask = torch.logical_and(torch.logical_and(lm, om), rm)
        operand_indices = self.operand_indices[:, mask]
        values = self.values[mask]

        for [i, v, j], value in zip(operand_indices.T, values):
            blade_name = self.basis.blades[int(v)].name
            if value == 0:
                print_value = "0"
            elif value < 0:
                print_value = "-" + blade_name
            else:
                print_value = blade_name
            table[int(i), int(j)] = print_value
        header = [b.name for b in self.basis.blades]
        print_multiplication_table(
            title=title, header=header, first_column=header, table_data=table
        )

    @cached_property
    def cayley_table(self):
        l = self.view.left.indices[:, None, None]
        o = self.view.out.indices[:, None]
        r = self.view.right.indices
        cayley = self.cayley[l, o, r]
        return cayley

    # TODO: Could we cache this computation? Should we
    def subtable(
        self, blades_l: Blades, blades_o: Blades, blades_r: Blades
    ) -> "MultiplicationTable":
        """
        Extract a subtable of this multiplication table by

        expanding the dims of blades_l, blades_o, blades_r, so that with broadcasting we select all the combinations
        of the entries corresponding to these indices
        equivalent to:
        i, j, k = meshgrid(blades_l, blades_o, blades_r, indexing="ij")
        cayley[i, j, k]
        """

        return MultiplicationTable(
            self.basis,
            self.operand_indices,
            self.values,
            MTView(blades_l, blades_o, blades_r),
        )

    def filter(self, indices_filter: Callable[[Tensor], Tensor]):
        mask = indices_filter(self.operand_indices)
        return MultiplicationTable(
            self.basis, self.operand_indices[:, mask], self.values[mask]
        )

    def multiply(self, a: Tensor, b: Tensor):
        """
        Multiplies a and b using the cayley_table
        """
        result = torch.einsum("...i,ijk,...k->...j", a, self.cayley_table, b)
        return result

    def has_nonzero(self):
        return (self.cayley_table != 0).any()


@dataclass
class GeometricProduct:
    basis: ShortLexBasis

    multiplication_table: MultiplicationTable = field(init=False)

    def __post_init__(self):
        basis_blades = self.basis.blades

        B = len(basis_blades)

        # e.g. [0, 1, 2, 4, 3, 5, 6, 7]
        index_to_bitmap = torch.empty(B, dtype=torch.int)
        bitmap_to_index = torch.empty(B, dtype=torch.int)
        for bb in basis_blades:
            index_to_bitmap[bb.idx] = bb.bitmap
            bitmap_to_index[bb.bitmap] = bb.idx

        # each of the B blades multiplied by each of the B blades will yield another
        # blade, that can be described by a triplet in the multiplication table (i,j,k)
        operand_indices = torch.zeros((3, B, B), dtype=torch.int)
        mult_table_vals = torch.zeros((B, B), dtype=torch.float)

        blade_indices = list(range(B))
        for i, j in product(blade_indices, blade_indices):
            bitmap_i, bitmap_j = index_to_bitmap[i], index_to_bitmap[j]
            bitmap_v, sign = gmt_element(
                int(bitmap_i), int(bitmap_j), self.basis.signature
            )
            v = bitmap_to_index[bitmap_v]
            operand_indices[:, i, j] = torch.tensor([i, v, j])
            mult_table_vals[i, j] = sign

        self.multiplication_table = MultiplicationTable(
            self.basis, operand_indices.flatten(1), mult_table_vals.flatten()
        )

        """
        Example mult_table_vals for Cl(2)
                  1  e1  e2  e12
           [  1 [ 1,  1,  1,  1],
             e1 [ 1,  1,  1,  1],
             e2 [ 1, -1,  1, -1],
            e12 [ 1, -1,  1, -1] ]

        Example operand_indices for Cl(2)
           [ [ 0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3 ]
             [ 0 1 2 3 1 0 3 2 2 3 0 1 3 2 1 0 ]
             [ 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 ] ]

        And these two construct the sparse multiplication table
            e.g.
            mt[0,0,0] =  1  meaning that 1 * 1 = 1
            mt[1,3,2] =  1  meaning that e1 * e2 = e12
            mt[2,3,1] = -1  meaning that e2 * e1 = -e12
        """

    def construct_omt(self) -> MultiplicationTable:
        def indices_filter(operand_indices: Tensor):
            operand_grades = self.basis.blade_grades[operand_indices]
            mask = operand_grades[0] + operand_grades[2] == operand_grades[1]
            return mask

        filtered = self.multiplication_table.filter(indices_filter)
        return filtered


def test1():
    from icecream import ic

    signature = (1, 1, 0)
    basis_vector_names = ("0", "1", "2")

    b = ShortLexBasis(signature, basis_vector_names)
    ic(b)  # pyright: ignore[reportUnusedCallResult]

    gp = GeometricProduct(b)
    gmt = gp.multiplication_table

    b = b
    e1 = b.e(1)
    e12 = b.e(1, 2)
    e2 = b.e(2)

    ic(e1, b.t(e1))  # pyright: ignore[reportUnusedCallResult]
    ic(e12, b.t(e12))  # pyright: ignore[reportUnusedCallResult]
    m = gmt.multiply(b.t(e1), b.t(e12))
    ic(m)  # pyright: ignore[reportUnusedCallResult]
    ic(hash(m))  # pyright: ignore[reportUnusedCallResult]
    ic(b.t(e2))  # pyright: ignore[reportUnusedCallResult]

    # e1e2(e3e1)e2 = -e1e2e1(e3e2) = --e1(e2e1)e2e3 = ---e1e1e2e2e3
    assert canonical_reordering_sign(0b111, 0b011, (1, 1, 1)) == -1
    assert canonical_reordering_sign(0b111, 0b011, (1, -1, -1)) == 1
    assert canonical_reordering_sign(0b111, 0b011, (-1, -1, 1)) == -1

    ic(hash(b))  # pyright: ignore[reportUnusedCallResult]
    ic(hash(b.blades_of_grade(1)))  # pyright: ignore[reportUnusedCallResult]


if __name__ == "__main__":
    test1()

    from icecream import ic

    basis = ShortLexBasis((1, 1, 0), basis_vector_names=("e1", "e2", "e0"))
    ic(basis)  # pyright: ignore[reportUnusedCallResult]

    gp = GeometricProduct(basis=basis)
    grade2_blades = basis.blades_of_grade(2)
    all_blades = basis.blades_all()
    st = gp.multiplication_table.subtable(grade2_blades, all_blades, grade2_blades)
    st.print_table(title="Geometric Product")

    omt = gp.construct_omt()
    omt.print_table(title="Wedge product")
