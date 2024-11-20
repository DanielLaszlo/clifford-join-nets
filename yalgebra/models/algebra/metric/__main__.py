from .basis import ShortLexBasis
from .products import GeometricProduct, canonical_reordering_sign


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


def test2():
    from icecream import ic

    basis = ShortLexBasis((1, 1, 0), basis_vector_names=("e1", "e2", "e0"))
    ic(basis)  # pyright: ignore[reportUnusedCallResult]

    gp = GeometricProduct(basis=basis)
    print(gp)
    grade2_blades = basis.blades_of_grade(2)
    all_blades = basis.blades_all()
    st = gp.multiplication_table.subtable(grade2_blades, all_blades, grade2_blades)
    print(st.pretty_table(title="Geometric Product"))

    omt = gp.construct_omt()
    print(omt.pretty_table(title="Wedge product"))


    basis = ShortLexBasis((1, 1, 1))
    gp = GeometricProduct(basis=basis)
    print(gp)


if __name__ == "__main__":
    test1()
    test2()
