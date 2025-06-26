from icecream import ic

from yalgebra.models.algebra.metric.basis import ShortLexBasis
from yalgebra.models.algebra.metric.products import PGAJoin, RightComplementDual, compile_join

b = ShortLexBasis(signature=(0, 1, 1))
rcd = RightComplementDual(b)

join = PGAJoin(b)
join_table = compile_join(join)
print(join_table.pretty_table("PGA Join"))

t, e = b.t, b.e
ic(t(e("")))
ic(t(e("0")))
# ic(t(e("012")))
e0 = t(e("0"))
# e012 = t(e("012"))

e2 = t(e("2"))
e01 = t(e("01"))
e12 = t(e("12"))

__import__('pdb').set_trace()
ic(join.forward(e0, e12))
