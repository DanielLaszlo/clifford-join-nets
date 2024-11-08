from typing import NamedTuple, TypeVar
from collections.abc import Iterable
from itertools import product, chain, combinations
import re

from dataclasses import dataclass, field
from functools import reduce
import operator

import torch

from icecream import ic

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


def get_blade_name(basis_vector_names: Iterable[str], prefix: str = "e") -> str:
    merged = "".join(basis_vector_names)
    if merged:
        blade_name = prefix + merged
    else:
        blade_name = ""
    return blade_name


def print_multivector(mv: torch.Tensor, blade_names: list[str]):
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


@dataclass
class Blades:
    """
    a blade is just the wedge of some basis vectors
    it is also called a basis blade
    this class wraps a list of indices to blades in a multivector representation
    """

    indices: torch.Tensor

    def select(self, x: torch.Tensor):
        """
        selects the part of the multivector corresponding to the blade,
        and returns a view of it
        """
        return x[..., self.indices]


class BasisVector(NamedTuple):
    bitmap: int
    name: str


@dataclass
class BasisBlade:
    idx: int = field(repr=False)
    bitmap: int = field()
    name: str = field()
    grade: int = field(repr=False)


@dataclass
class ShortLexBasisBladeOrder:
    """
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

    signature: list[int]
    basis_vector_names: list[str] | None = field(default=None, repr=False)

    basis_vectors: list[BasisVector] = field(init=False)
    basis_blades: list[BasisBlade] = field(init=False)

    index_to_bitmap: torch.Tensor = field(init=False)
    bitmap_to_index: torch.Tensor = field(init=False)

    # num_basis_vectors: int = field(init=False)
    # num_basis_blades: int = field(init=False)
    # index_to_bitmap: torch.Tensor = field(init=False)
    # bitmap_to_index: torch.Tensor = field(init=False)
    # index_to_name: list[str] = field(init=False)
    # grades: torch.Tensor = field(init=False)

    def __post_init__(self):
        num_basis_vectors = len(self.signature)
        if self.basis_vector_names is None:
            # e.g. ['1', '2', '3']
            self.basis_vector_names = [f"{i+1}" for i in range(num_basis_vectors)]

        assert len(self.signature) == len(
            self.basis_vector_names
        ), f"signature and basis_vector_names should have the same len, got {len(self.signature)} and {len(self.basis_vector_names)}"

        basis_vector_bitmaps = [0b1 << i for i in range(num_basis_vectors)]

        self.basis_vectors = [
            BasisVector(bitmap=bitmap, name=name)
            for bitmap, name in zip(basis_vector_bitmaps, self.basis_vector_names)
        ]

        self.basis_blades = []
        for idx, basis_vector_set in enumerate(powerset(self.basis_vectors)):
            bitmap = or_many(bs.bitmap for bs in basis_vector_set)
            name = get_blade_name(bs.name for bs in basis_vector_set)
            grade = len(basis_vector_set)
            self.basis_blades.append(BasisBlade(idx, bitmap, name, grade))

        B = len(self.basis_blades)

        # e.g. [0, 1, 2, 4, 3, 5, 6, 7]
        self.index_to_bitmap = torch.empty(B, dtype=torch.int)
        self.bitmap_to_index = torch.empty(B, dtype=torch.int)
        for bb in self.basis_blades:
            self.index_to_bitmap[bb.idx] = bb.bitmap
            self.bitmap_to_index[bb.bitmap] = bb.idx

        # in a multivector each of the basis vectors are either active or inactive
        # so this is the number of basis blades
        # B: int = 2**self.num_basis_vectors
        # self.num_basis_blades = B
        #
        # # e.g. [0, 1, 2, 4, 3, 5, 6, 7]
        # self.index_to_bitmap = torch.empty(B, dtype=torch.int)
        # # e.g. []
        # self.bitmap_to_index = torch.empty(B, dtype=torch.int)
        # # e.g. ['', '1', '2', '3', '12', '13', '23', '123']
        # self.index_to_name = [""] * B
        #
        # # e.g. [0,   1,   1,   1,    2,    2,    2,    3  ]
        # self.grades = torch.empty(B, dtype=torch.int)

        # basis_vector
        # basis_vectors = [
        #     BasisVector(0b1 << i, self.basis_vector_names)
        #     for i in range(self.num_basis_vectors)
        # ]
        #
        # basis_blades = []
        # basis_blade_grades = []
        # for bvs in powerset(basis_vectors):
        #     basis_blades.append(or_many(bvs))
        #     basis_blade_grades.append(len(bvs))
        #
        # basis_blade_names = [
        #     get_blade_name(bvn) for bvn in powerset(self.basis_vector_names)
        # ]
        #
        # basis_blades = [
        #     (or_many(bvs), len(bvs), get_blade_name(names))
        #     for bvs, names in zip(
        #         powerset(basis_vectors), powerset(self.basis_vector_names)
        #     )
        # ]
        #
        # for i, (basis_blade, grade, name) in enumerate(
        #     zip(basis_blades, basis_blade_grades, basis_blade_names)
        # ):
        #     self.index_to_bitmap[i] = basis_blade
        #     self.index_to_name[i] = name
        #     self.grades[i] = grade
        #     self.bitmap_to_index[basis_blade] = i

    def blade(self, basis_vector_indices: list[int]):
        bitmap = 0
        for i in basis_vector_indices:
            bitmap |= 1 << i
        index = self.bitmap_to_index[bitmap]
        return Blades(index)

    def construct_gmt(self):
        cayley = construct_gmt(
            index_to_bitmap=self.index_to_bitmap,
            bitmap_to_index=self.bitmap_to_index,
            signature=self.signature,
        )
        return cayley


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


def canonical_reordering_sign(bitmap_a: int, bitmap_b: int, metric: list[int]):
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


def gmt_element(bitmap_a: int, bitmap_b: int, sig_array: list[int]):
    """
    Element of the geometric multiplication table given blades a, b.
    The implementation used here is described in :cite: `ga4cs` chapter 19.
    """
    output_sign = canonical_reordering_sign(bitmap_a, bitmap_b, sig_array)
    output_bitmap = bitmap_a ^ bitmap_b
    return output_bitmap, output_sign


@dataclass
class MultiplicationTable:
    cayley: torch.Tensor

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
        l = blades_l.indices[:, None, None]
        o = blades_o.indices[:, None]
        r = blades_r.indices
        return MultiplicationTable(cayley=self.cayley[l, o, r])

    def multiply(self, a: torch.Tensor, b: torch.Tensor):
        """
        Multiplies a and b using the cayley_table
        """
        result = torch.einsum("...i,ijk,...k->...j", a, self.cayley, b)
        return result


def construct_gmt2(basis_blades: list[BasisBlade], signature: list[int]):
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
        bitmap_v, sign = gmt_element(int(bitmap_i), int(bitmap_j), signature)
        v = bitmap_to_index[bitmap_v]
        operand_indices[:, i, j] = torch.tensor([i, v, j])
        mult_table_vals[i, j] = sign

    """
    Example mult_table_vals for Cl(2)
              1  e1  e2  e12
       [  1 [ 1,  1,  1,  1],
         e1 [ 1,  1,  1,  1],
         e2 [ 1, -1,  1, -1],
        e12 [ 1, -1,  1, -1] ]
    """

    mul_table = torch.sparse_coo_tensor(
        indices=operand_indices.flatten(start_dim=1),
        values=mult_table_vals.flatten(),
        size=(B, B, B),
    )
    # NOTE: we have densified here, which is probably quite inefficient
    cayley = mul_table.coalesce().to_dense()
    return MultiplicationTable(cayley)


def construct_gmt(
    index_to_bitmap: torch.Tensor, bitmap_to_index: torch.Tensor, signature: list[int]
) -> MultiplicationTable:
    D = len(index_to_bitmap)
    operand_indices = torch.zeros((3, D, D), dtype=torch.int)

    # use as small a type as possible to minimize type promotion
    mult_table_vals = torch.zeros((D, D), dtype=torch.int)

    blade_indices = list(range(D))
    for i, j in product(blade_indices, blade_indices):
        bitmap_i = index_to_bitmap[i]
        bitmap_j = index_to_bitmap[j]

        bitmap_v, sign = gmt_element(bitmap_i, bitmap_j, signature)
        v = bitmap_to_index[bitmap_v]

        operand_indices[:, i, j] = torch.tensor([i, v, j])
        mult_table_vals[i, j] = sign

    """
    Example mult_table_vals for Cl(2)
              1  e1  e2  e12
       [  1 [ 1,  1,  1,  1],
         e1 [ 1,  1,  1,  1],
         e2 [ 1, -1,  1, -1],
        e12 [ 1, -1,  1, -1] ]
    """

    mul_table = torch.sparse_coo_tensor(
        indices=operand_indices.flatten(start_dim=1),
        values=mult_table_vals.flatten(),
        size=(D, D, D),
    )
    # NOTE: we have densified here, which is probably quite inefficient
    cayley = mul_table.coalesce().to_dense().to(torch.float)
    return MultiplicationTable(cayley)


if __name__ == "__main__":
    from icecream import ic

    signature = [1, 1, 1, 0]

    s = ShortLexBasisBladeOrder(signature)
    ic(s)  # pyright: ignore[reportUnusedCallResult]

    cayley = s.construct_gmt()
    ic(cayley)  # pyright: ignore[reportUnusedCallResult]

    gmt = construct_gmt(s.index_to_bitmap, s.bitmap_to_index, signature)
    gmt2 = construct_gmt2(s.basis_blades, signature)
    ic((gmt.cayley == gmt2.cayley).all())  # pyright: ignore[reportUnusedCallResult]

    ic(s)  # pyright: ignore[reportUnusedCallResult]

    # e1e2(e3e1)e2 = -e1e2e1(e3e2) = --e1(e2e1)e2e3 = ---e1e1e2e2e3
    assert canonical_reordering_sign(0b111, 0b011, [1, 1, 1]) == -1
    assert canonical_reordering_sign(0b111, 0b011, [1, -1, -1]) == 1
    assert canonical_reordering_sign(0b111, 0b011, [-1, -1, 1]) == -1
