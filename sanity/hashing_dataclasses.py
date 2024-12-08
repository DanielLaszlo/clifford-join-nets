from yalgebra.dataclasses import dataclass, field
from icecream import ic

from torch import nn


@dataclass(unsafe_hash=False)
class F:
    x: int
    y: int = field(hash=False)


@dataclass(eq=False)
class N(nn.Module):
    x: nn.Linear = field(init=False)
    f: F = field(init=False)

    def __attrs_post_init__(self):
        super().__init__()

        self.x = nn.Linear(3, 4)
        self.f = F(2, 3)


f = F(1, 15)
g = F(2, 4)


ic(f)
# ic(hash(f))
# ic(hash(g))

n = N()

ic(n)

ic(list(n.parameters()))
ic(hash(n))
