from functools import cached_property
from typing import Callable, TypeVar
from itertools import product

from icecream import ic

import torch
from torch import Tensor
from torch.nn import Buffer, Module

import numpy as np

from loguru import logger

from yalgebra.debug.multivectors import print_multivector
from yalgebra.debug.tables import print_multiplication_table
from yalgebra.dataclasses import nn_dataclass, field, postinitfield

from .basis import BasisBlade, ShortLexBasis, Blades


T = TypeVar("T")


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


@nn_dataclass
class MTView(Module):
    """
    This class is used to view only a part of a multiplication table,
    this part is defined by the blades
    """

    left: Blades
    out: Blades
    right: Blades

    @staticmethod
    def default(basis: ShortLexBasis):
        b = Blades.from_range(0, basis.num_basis_blades)
        return MTView(b, b, b)

    def forward(self, cayley: Tensor):
        l = self.left.indices[:, None, None]
        o = self.out.indices[:, None]
        r = self.right.indices
        subcayley = cayley[l, o, r]
        return subcayley


_empty_blade = Blades.from_range(0, 0)
_UNSET_VIEW = MTView(_empty_blade, _empty_blade, _empty_blade)


@nn_dataclass
class MultiplicationTable(Module):
    basis: ShortLexBasis

    indices: Tensor
    vals: Tensor

    view: MTView = field(factory=lambda: _UNSET_VIEW)

    operand_indices: Buffer = postinitfield()
    values: Buffer = postinitfield()

    sparse_mul_table: Buffer = postinitfield()

    def __post_init__(self):
        self.operand_indices = Buffer(self.indices)
        self.values = Buffer(self.vals)

        # operand_indices should have shape [3, B, B]
        # and values should have shape [B, B]
        assert (
            self.operand_indices.shape[0] == 3 and len(self.operand_indices.shape) == 2
        )
        assert self.values.shape[0] == self.operand_indices.shape[1]

        B = self.basis.num_basis_blades
        self.sparse_mul_table = Buffer(
            torch.sparse_coo_tensor(
                indices=self.operand_indices,
                values=self.values,
                size=(B, B, B),
            )
        )

        if id(self.view) == id(
            _UNSET_VIEW
        ):  # NOTE: need to check the ids, since eq=False for MTView
            self.view = MTView.default(self.basis)

    @cached_property
    def cayley(self):
        # NOTE: we have densified here, which is probably quite inefficient
        dense_mul_table = self.sparse_mul_table.coalesce().to_dense()
        cayley = self.view(dense_mul_table)
        return cayley

    def add(self, other: "MultiplicationTable") -> "MultiplicationTable":
        assert self.basis == other.basis, (
            "Cannot add two Multiplication Tables of different bases"
        )
        indices = torch.hstack((self.operand_indices, other.operand_indices))
        values = torch.hstack((self.values, other.values))
        return MultiplicationTable(self.basis, indices, values)

    def __repr__(self):
        return self.pretty_table()

    @cached_property
    def product_paths(self):
        interdependence = self.basis.blade_grades[self.operand_indices]
        grade_interdependence = interdependence.unique(dim=1)
        n_subspaces = self.basis.num_basis_vectors + 1
        pp = torch.zeros((n_subspaces, n_subspaces, n_subspaces), dtype=torch.bool)
        pp[
            grade_interdependence[0], grade_interdependence[1], grade_interdependence[2]
        ] = True
        return pp

    def serialize_table(self):
        print("names = ", [b.name for b in self.basis.blades])
        print("grades = ", [b.grade for b in self.basis.blades])
        print("indices = ", self.operand_indices.cpu().numpy().tolist())
        print("values = ", end="")
        print(self.values.cpu().numpy().astype(int).tolist())

    def pretty_table(self, title: str = "Multiplication Table"):
        """
        Creates a pretty string representation of the multiplication table
        """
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
                print_value = " "
            elif value < 0:
                print_value = " -" + blade_name
            else:
                print_value = " " + blade_name
            table[int(i), int(j)] += print_value
        header = [b.name for b in self.basis.blades]
        pretty_table = print_multiplication_table(
            title=title,
            header=header,
            first_column=header,
            table_data=table,
            cell_min_width=self.basis.num_basis_vectors + 1,
        )
        return pretty_table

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

    def partial_multiply_right_with_Iinv(self):
        """
        Partially applies a right multiplication with the pseudoscalar inverse
        """
        mask = self.operand_indices[2] == self.basis.pseudoscalar.idx
        source_indices = self.operand_indices[0, mask]
        target_indices = self.operand_indices[1, mask]

        # NOTE: The inverse of a pseudoscalar I is just some scalar * I, where scalar is either 1 or -1 depending on the grade of the pseudoscalar
        sign = reverse_sign(self.basis.pseudoscalar)
        values = (
            self.values[mask] * sign
        )  # values need to be adjusted, otherwise this linear mapping would be equivalent to right multiplying by the pseudoscalar
        dual_map = LinearMap(
            self.basis, source_indices, target_indices, values, name="Dual"
        )
        return dual_map

    def multiply(self, a: Tensor, b: Tensor):
        """
        Multiplies a and b using the cayley_table
        """
        cayley = self.view(self.cayley)
        result = torch.einsum("...i,ijk,...k->...j", a, cayley, b)
        return result

    def forward(self, a: Tensor, b: Tensor):
        return self.multiply(a, b)

    def has_nonzero(self):
        return (self.view(self.cayley) != 0).any()


@nn_dataclass
class GeometricProduct(Module):
    basis: ShortLexBasis

    multiplication_table: MultiplicationTable = postinitfield(repr=True)

    def forward(
        self,
        a: Tensor,
        b: Tensor,
        blades: tuple[Blades, Blades, Blades] | None = None,
    ):
        if blades is not None:
            l, o, r = blades
            cayley = self.multiplication_table.subtable(l, o, r)
        else:
            cayley = self.multiplication_table

        p = cayley.multiply(a, b)

        return p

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
            self.basis,
            Buffer(operand_indices.flatten(1)),
            Buffer(mult_table_vals.flatten()),
        )

        """
        Example mult_table_vals for Cl(2)
          index:  0   1   2    3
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

    def pseudoscalar_table(self) -> MultiplicationTable:
        def indices_filter(operand_indices: Tensor):
            mask = operand_indices[1] == self.basis.pseudoscalar.idx
            return mask

        filtered = self.multiplication_table.filter(indices_filter)
        return filtered

    def tangent_table(self) -> MultiplicationTable:
        def indices_filter(operand_indices: Tensor):
            l_mask = torch.isin(operand_indices[0], self.basis.tangent_space.indices)
            r_mask = torch.isin(operand_indices[2], self.basis.tangent_space.indices)
            mask = torch.logical_and(l_mask, r_mask)
            return mask

        filtered = self.multiplication_table.filter(indices_filter)
        return filtered

    def positional_table(self) -> MultiplicationTable:
        def indices_filter(operand_indices: Tensor):
            l_mask = torch.isin(operand_indices[0], self.basis.positional_space.indices)
            r_mask = torch.isin(operand_indices[2], self.basis.positional_space.indices)
            mask = torch.logical_and(l_mask, r_mask)
            return mask

        filtered = self.multiplication_table.filter(indices_filter)
        return filtered

    def __repr__(self):
        return self.multiplication_table.pretty_table("GeometricProduct")


@nn_dataclass
class LinearMap(Module):
    # TODO: Maybe we should call this something else
    basis: ShortLexBasis

    source_indices: list[int] | Tensor
    target_indices: list[int] | Tensor
    values: list[int | float] | Tensor

    name: str = field(default="Mapping")

    mapping: Buffer = postinitfield()

    def __post_init__(self):
        B = self.basis.num_basis_blades

        assert (
            len(self.source_indices)
            == len(self.target_indices)
            == len(self.values)
            == B
        ), (
            f"Linear mapping arguments should have the same length as num_basis_blades, got ({len(self.source_indices)}, {len(self.target_indices)}, {len(self.values)}) != {B}"
        )

        mapping = torch.zeros(B, B)
        mapping[self.source_indices, self.target_indices] = torch.tensor(
            self.values, dtype=torch.float
        )
        self.mapping = Buffer(mapping)

    def pretty_map(self):
        B = self.basis.num_basis_blades
        table = np.zeros((B, 1), dtype="<U10")

        for i, j, value in zip(self.source_indices, self.target_indices, self.values):
            blade_name = self.basis.blades[int(j)].name
            if value == 0:
                print_value = "0"
            elif value < 0:
                print_value = "-" + blade_name
            else:
                print_value = blade_name
            table[int(i), 0] = print_value

        pretty_table = print_multiplication_table(
            title=self.name,
            header=["f"],
            first_column=[b.name for b in self.basis.blades],
            table_data=table,
        )

        return pretty_table

    def __repr__(self):
        return self.pretty_map()

    def inverse(self):
        assert all(self.values), f"Cannot invert mapping with 0 value: {self.values}"
        return LinearMap(
            self.basis,
            self.target_indices,
            self.source_indices,
            (
                [1 / v for v in self.values]
                if isinstance(self.values, list)
                else 1 / self.values
            ),
        )

    def map(self, mv: Tensor):
        mapped = torch.einsum("...s,so->...o", mv, self.mapping)
        return mapped

    def forward(self, mv: Tensor):
        return self.map(mv)


@nn_dataclass
class EuclideanDual(Module):
    """
    The euclidean dual, it works by multiplying a multivector by the inverse of the pseudoscalar
    """

    basis: ShortLexBasis

    linear_map: LinearMap = postinitfield()

    def __post_init__(self):
        assert self.basis.is_non_degenerate, (
            "Can't use the Euclidean dual for a non degenerate metric"
        )

        gp = GeometricProduct(self.basis)
        self.linear_map = gp.multiplication_table.partial_multiply_right_with_Iinv()

        print(self.linear_map)

    def dual(self, mv: Tensor):
        return self.linear_map.map(mv)

    def forward(self, mv: Tensor):
        return self.dual(mv)


@nn_dataclass
class RightComplementDual(Module):
    """
    This is a right-complement dual
    We basically define the dual of a blade b as b ^ *b = I
    """

    basis: ShortLexBasis

    mapping: LinearMap = postinitfield()

    def __post_init__(self):
        """
        if we have Cl(3) with e1 and e2 as basis vectors,
        our basis and the corresponding dual is
        [   1,  e1,  e2,  e0, e12, e10, e20, e120]
        [e120, e20, e10, e12,  e0,  e2,  e1,    1]

        So this is basically a transpose map
        and the dual is
        So it is kind of a rearrangement

        In a non-degenerate metric, we can just
        compute
        TODO: How to make sure these produce the same thing in non-degenerate metrics?
        """

        gmt = GeometricProduct(self.basis)
        pst = gmt.pseudoscalar_table()

        source = pst.operand_indices[0]
        target = pst.operand_indices[2]
        values = pst.values

        self.mapping = LinearMap(self.basis, source, target, values)

    def forward(self, mv: Tensor):
        return self.mapping(mv)


@nn_dataclass
class EuclideanJoin(Module):
    basis: ShortLexBasis

    gp: GeometricProduct = postinitfield()
    euclidean_basis: ShortLexBasis = postinitfield()
    euclidean_meet: MultiplicationTable = postinitfield()
    euclidean_dual: EuclideanDual = postinitfield()

    multiplication_table: MultiplicationTable = postinitfield()

    def __post_init__(self):
        self.euclidean_basis = self.basis.euclidean_basis()

        self.gp = GeometricProduct(self.euclidean_basis)
        self.euclidean_meet = self.gp.construct_omt()
        self.euclidean_dual = EuclideanDual(self.euclidean_basis)

    def grade_involution(self, mv: Tensor):
        signs = self.euclidean_basis.alpha_signs
        return mv * signs

    def forward(self, a: Tensor, b: Tensor):
        dual = self.euclidean_dual.linear_map
        undual = dual.inverse()
        meet = self.euclidean_meet

        A_dual = dual(a)
        B_dual = dual(b)

        x = meet(A_dual, B_dual)
        y = undual(x)

        return y


@nn_dataclass
class PGAJoin(Module):
    """
    This class implements the PGA Join
    """

    basis: ShortLexBasis

    gp: GeometricProduct = postinitfield()
    euclidean_basis: ShortLexBasis = postinitfield()
    euclidean_meet: MultiplicationTable = postinitfield()
    euclidean_dual: EuclideanDual = postinitfield()

    multiplication_table: MultiplicationTable = postinitfield()

    def __post_init__(self):
        self.euclidean_basis = self.basis.euclidean_basis()

        self.gp = GeometricProduct(self.euclidean_basis)
        self.euclidean_meet = self.gp.construct_omt()
        self.euclidean_dual = EuclideanDual(self.euclidean_basis)

    def grade_involution(self, mv: Tensor):
        signs = self.euclidean_basis.alpha_signs
        return mv * signs

    def forward(self, a: Tensor, b: Tensor):
        tangent_space_blades = self.basis.tangent_space
        positional_space_blades = self.basis.positional_space

        TA = tangent_space_blades.select(a)
        TB = tangent_space_blades.select(b)

        PA = positional_space_blades.select(a)
        PB = positional_space_blades.select(b)

        dual = self.euclidean_dual.linear_map
        TA_dual = dual(TA)
        TB_dual = dual(TB)
        PA_dual = dual(PA)
        PB_dual = dual(PB)

        meet = self.euclidean_meet
        grade_invol = self.grade_involution

        # TODO: this is quite inefficient
        undual = dual.inverse()

        x = meet(TB_dual, PA_dual)
        y = meet(grade_invol(PB_dual), TA_dual)
        z = meet(PB_dual, PA_dual)

        tangential = undual(x + y)
        positional = undual(z)

        joined = self.basis.embed(tangential, tangent_space_blades)
        joined = self.basis.embed(positional, positional_space_blades, joined)

        return joined


def is_even(n: int):
    return n % 2 == 0


def reverse_sign(blade: BasisBlade):
    """
    The reverse of a blade b is either b or -b depending on how many basis vector swaps are needed
    """
    g = blade.grade
    num_swaps_to_reverse = (g * (g - 1)) // 2

    sign = 1 if is_even(num_swaps_to_reverse) else -1
    return sign


def test_dual_example():
    from icecream import ic

    basis = ShortLexBasis((1, 1))
    pseudoscalar = basis.blades[-1]
    ic(pseudoscalar, pseudoscalar.grade)

    """
      1*e21 = -e12
      e1*e21 = -e2
      e2*e21 = e1
      e12*e21 = 1
    """
    source = [0, 1, 2, 3]
    target = [3, 2, 1, 0]
    values: list[int | float] = [-1, -1, 1, 1]

    def test_np():
        mapping = np.zeros((4, 4), dtype=int)

        mapping[source, target] = values

        mv = np.array([2, 3, 4, 5])

        def dual(mv: np.ndarray):
            return np.einsum("...s,so->...o", mv, mapping)

        d180 = dual(mv)
        d360 = dual(d180)
        d540 = dual(d360)
        d720 = dual(d540)

        ic(mapping)
        ic(mv)
        ic(d180)
        ic(d360)
        ic(d540)
        ic(d720)

    test_np()
    dual = LinearMap(basis, source, target, values)

    mv = torch.tensor([1, 2, 3, 4], dtype=torch.float)
    d180 = dual(mv)
    d360 = dual(d180)
    d540 = dual(d360)
    d720 = dual(d540)

    ic(d180)
    ic(d360)
    ic(d540)
    ic(d720)


def test_right_complement_dual():
    basis = ShortLexBasis((1, 1, 0), basis_vector_names=("e1", "e2", "e0"))

    gmt = GeometricProduct(basis)
    print(gmt)

    omt = gmt.construct_omt()
    print(omt)

    pst = gmt.pseudoscalar_table()
    print(pst)

    from icecream import ic

    ic(pst.operand_indices, pst.values)

    source = pst.operand_indices[0]
    target = pst.operand_indices[2]
    values = pst.values

    dual = LinearMap(basis, source, target, values)

    mv = torch.arange(basis.num_basis_blades, dtype=torch.float)
    d180 = dual(mv)
    d360 = dual(d180)
    d540 = dual(d360)
    d720 = dual(d540)
    ic(d180)
    ic(d360)
    ic(d540)
    ic(d720)

    dual = RightComplementDual(basis)
    print(dual.mapping)
    d180 = dual(mv)
    d360 = dual(d180)
    d540 = dual(d360)
    d720 = dual(d540)

    ic(d180)
    ic(d360)
    ic(d540)
    ic(d720)


def test_euclidean_dual():
    basis = ShortLexBasis(signature=(1, 1, 1))
    ed = EuclideanDual(basis)

    mv = torch.arange(1, basis.num_basis_blades + 1, dtype=torch.float)
    d180 = ed(mv)
    print_multivector(d180, blade_names=[b.name for b in basis.blades])
    ic(d180)


def test_tangent_and_positional_spaces():
    pga_basis = ShortLexBasis(
        signature=(1, 1, 1, 0), basis_vector_names=("e1", "e2", "e3", "e0")
    )
    ic(pga_basis)

    ic(pga_basis.tangent_space)
    ic(pga_basis.positional_space)

    gmt = GeometricProduct(pga_basis)
    print(gmt)

    print(gmt.tangent_table())
    print(gmt.positional_table())


def test_compare_baseline():
    basis = ShortLexBasis(signature=(1, 1, 0))

    mvs = []
    for i in basis.unique_grades:
        b = basis.blades_of_grade(i)

        mv = torch.ones_like(b.indices, dtype=torch.float)
        mv = basis.embed(mv, b)
        mvs.append(mv)
        print_multivector(mv, [b.name for b in basis.blades])

    join = PGAJoin(basis)

    for mva, mvb in product(mvs, mvs):
        mvj = join(mva, mvb)
        print(mvj)


def pga_join_test():
    pga_basis = ShortLexBasis(
        signature=(1, 1, 1, 0), basis_vector_names=("e1", "e2", "e3", "e0")
    )
    ic(pga_basis)

    # NOTE: is this gonna be the same? yes!
    # e3_basis = ShortLexBasis(signature=(1, 1, 1))
    # gmt = GeometricProduct(e3_basis)
    # print(gmt.multiplication_table)
    #

    join = PGAJoin(pga_basis)

    mv = torch.arange(pga_basis.num_basis_blades, dtype=torch.float) + 1

    e = pga_basis.e
    t = pga_basis.t

    p1 = t(e("123")) + t(e("230"))
    p2 = t(e("123")) - t(e("230"))
    ic(p1)
    ic(p2)

    joined = join(p1, p2)
    ic(joined)

    res = []
    for l, r in product(pga_basis.blades, pga_basis.blades):
        mvl = t(e(l.name[1:]))
        mvr = t(e(r.name[1:]))

        joined = join(mvl, mvr)
        res.append(joined)

    ic(res)


def create_join_multiplication_table():
    # basis = ShortLexBasis(signature=(1, 1, 1), basis_vector_names=("e1", "e2", "e3"))
    # basis = ShortLexBasis(signature=(1, 1, 0), basis_vector_names=("e1", "e2", "e0"))
    basis = ShortLexBasis(signature=(0, 1, 1), basis_vector_names=("e0", "e1", "e2"))
    # join = EuclideanJoin(basis)
    join = PGAJoin(basis)

    e, t = basis.e, basis.t
    res = []
    B = basis.num_basis_blades
    res = torch.zeros(B, B, B, dtype=torch.float)
    for l, r in product(basis.blades, basis.blades):
        mvl = t(e(l.name[1:]))
        mvr = t(e(r.name[1:]))

        joined = join.forward(mvl, mvr)
        idx = joined.nonzero()
        if len(idx) == 0:
            name = "0"
        else:
            value = int(joined[idx])
            name = f"{value}*{basis.blades[int(idx)].name}"
        res[l.idx, :, r.idx] = joined
        ic(l.name, r.name, mvl, mvr, name)

    indices = res.nonzero().T
    values = res[indices[0], indices[1], indices[2]]
    mt = MultiplicationTable(basis, indices=indices, vals=values)

    print(mt.pretty_table("Join"))

    gp = GeometricProduct(basis)
    print(gp.multiplication_table.pretty_table("Geometric Product"))

    op = gp.construct_omt()
    print(op.pretty_table("Wedge"))


def compile_join(join: PGAJoin | EuclideanJoin):
    if isinstance(join, EuclideanJoin):
        logger.info(f"Using a Euclidean Join on metric {join.basis.signature}")
    else:
        logger.info(f"Using PGA join on metric {join.basis.signature}")

    e = join.basis.e
    t = join.basis.t

    res = []
    B = join.basis.num_basis_blades
    res = torch.zeros(B, B, B, dtype=torch.float)
    for left, right in product(join.basis.blades, join.basis.blades):
        # TODO: Why did I do this?
        mvl = e(left.name[1:])
        mvr = e(right.name[1:])

        tl = t(mvl)
        tr = t(mvr)

        joined = join.forward(tl, tr)
        res[left.idx, :, right.idx] = joined

    indices = res.nonzero().T
    values = res[indices[0], indices[1], indices[2]]
    mt = MultiplicationTable(join.basis, indices=indices, vals=values)
    return mt


def test_join():
    create_join_multiplication_table()
    join = PGAJoin(
        basis=ShortLexBasis(signature=(0, 1, 1), basis_vector_names=("e0", "e1", "e2"))
    )
    join_mt = compile_join(join)

    print(join_mt.pretty_table("compiled pga join"))

    join = EuclideanJoin(
        basis=ShortLexBasis(signature=(1, 1, 1), basis_vector_names=("e1", "e2", "e3"))
    )
    join_mt = compile_join(join)

    print(join_mt.pretty_table("compiled euclidean join"))


def test_product_paths():
    m = GeometricProduct(ShortLexBasis((0, 1, 1))).multiplication_table
    print(m.pretty_table("GeometricProduct"))
    print(m.operand_indices)
    print(m.product_paths)


def test_multiplication_table_merge():
    signature = (0, 1, 1)
    basis = ShortLexBasis(signature)
    gp = GeometricProduct(basis).multiplication_table
    join = compile_join(PGAJoin(basis))

    merged = gp.add(join)
    print(gp.pretty_table("GeometricProduct"))
    print(join.pretty_table("Join"))
    print(merged.pretty_table("GeometricProduct + Join"))


def serialize_pga1d():
    signature = (0, 1)
    basis = ShortLexBasis(signature)
    gp = GeometricProduct(basis).multiplication_table
    gp.serialize_table()


def serialize_pga2d():
    signature = (0, 1, 1)
    basis = ShortLexBasis(signature)
    gp = GeometricProduct(basis).multiplication_table
    gp.serialize_table()


def serialize_pga3d():
    signature = (0, 1, 1, 1)
    basis = ShortLexBasis(signature)
    gp = GeometricProduct(basis).multiplication_table
    gp.serialize_table()


def serialize_pga2d_join():
    signature = (0, 1, 1)
    basis = ShortLexBasis(signature)
    join = PGAJoin(basis)
    mt = compile_join(join)
    mt.serialize_table()


def serialize_pga2d_gp_join():
    signature = (0, 1, 1)
    basis = ShortLexBasis(signature)

    gp = GeometricProduct(basis)
    join = PGAJoin(basis)

    mt_join = compile_join(join)
    mt_gp = gp.multiplication_table
    mt = mt_join.add(mt_gp)
    mt.serialize_table()


def serialize_pga3d_gp_join():
    signature = (0, 1, 1, 1)
    basis = ShortLexBasis(signature)

    gp = GeometricProduct(basis)
    join = PGAJoin(basis)

    mt_join = compile_join(join)
    mt_gp = gp.multiplication_table
    mt = mt_join.add(mt_gp)
    mt.serialize_table()

def serialize_pga4d_gp_join():
    signature = (0, 1, 1, 1, 1)
    basis = ShortLexBasis(signature)

    gp = GeometricProduct(basis)
    join = PGAJoin(basis)

    mt_join = compile_join(join)
    mt_gp = gp.multiplication_table
    mt = mt_join.add(mt_gp)
    mt.serialize_table()


def serialize_wedge():
    gp = GeometricProduct(ShortLexBasis((0, 1, 1)))
    omt = gp.construct_omt()

    # print(omt.pretty_table("wedge"))
    omt.serialize_table()


if __name__ == "__main__":
    # test_dual_example()
    # test_right_complement_dual()
    # test_euclidean_dual
    # test_tangent_and_positional_spaces()
    # test_compare_baseline()
    # pga_join_test()
    # test_join()
    # test_product_paths()
    # test_multiplication_table_merge()
    # serialize_pga2d()
    # serialize_pga1d()
    # serialize_pga3d()
    # serialize_pga2d_join()
    # serialize_pga2d_gp_join()
    # serialize_wedge()
    # serialize_pga3d_gp_join()
    serialize_pga4d_gp_join()
