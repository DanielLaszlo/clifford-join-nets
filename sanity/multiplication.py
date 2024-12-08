"""
This demonstrates the use of multiplication tables on a simple example
"""

from yalgebra.dataclasses import dataclass
import numpy as np

from icecream import ic

# fmt: off
#          1    e1     e2    e3   e12    e13   e23  e123
#    1     1    e1     e2    e3   e12    e13   e23  e123
#   e1    e1     1    e12   e13    e2     e3  e123   e23
#   e2    e2  -e12      1   e23   -e1  -e123    e3  -e13
#   e3    e3  -e13   -e23     1  e123    -e1   -e2   e12
#  e12   e12   -e2     e1  e123    -1   -e23   e13   -e3
#  e13   e13   -e3  -e123    e1   e23     -1  -e12    e2
#  e23   e23  e123    -e3    e2  -e13    e12    -1   -e1
# e123  e123   e23   -e13   e12   -e3     e2   -e1    -1
# fmt: on


@dataclass
class Blade:
    b: np.ndarray[tuple[int], np.dtype[np.float32]]

    def adjoint(self):
        # signs = [1, 1, 1, -1]
        signs = [1, 1, 1, -1]
        return Blade(self.b * signs)

    def __repr__(self):
        mapping = ["s", "e1", "e2", "e12"]
        vectors: list[str] = []
        for i, b in enumerate(self.b):
            if b == 1:
                vectors.append(mapping[i])
            elif b == -1:
                vectors.append("-" + mapping[i])
            elif b:
                vectors.append(f"{b}{mapping[i]}")

        # _ = ic(self.b)
        # _ = ic(vectors)

        return "+".join(vectors)

    def __add__(self, other: "Blade"):
        return Blade(self.b + other.b)

    def __mul__(self, other: float):
        return Blade(self.b * other)

    def __rmul__(self, other: float):
        return self.__mul__(other)

    @staticmethod
    def from_str(s: str):
        # _ = ic(s)
        mapping = {
            "0": 0,
            "1": 1,
            "2": 2,
            "3": 3,
        }

        if s.startswith("-"):
            s = s[1:]
            negative = True
        else:
            negative = False

        if s.startswith("e"):
            vectors = list(s[1:])
            # ic(vectors)
        else:
            assert s == "1"
            vectors = ["0"]

        bitmap = sum(mapping[v] for v in vectors)
        # _ = ic(bitmap)
        l = [0] * 4
        l[bitmap] = -1 if negative else 1
        b = np.array(l)
        return Blade(b)


# fmt: off
mult = np.array(
    [
        [   "1",   "e1",  "e2", "e12", ],
        [  "e1",    "1", "e12",  "e2", ], 
        [  "e2", "-e12",   "1", "-e1", ],
        [ "e12",  "-e2",  "e1",  "-1", ],
    ]
)
# fmt: on

f = np.vectorize(Blade.from_str)

multiplication_table = f(mult)
_ = ic(multiplication_table)

MV = np.ndarray[tuple[int], np.dtype[np.float32]]
MulT = np.ndarray[tuple[int, int], np.dtype[np.float32]]

mv = np.array([1, 2, 3, 4])
"""
(1 + 2e1 + 3e2 + 4e12)(1 + 2e1 + 3e2 - 4e12) =
1 + 2e1 + 3e2 - 4e12 + 
2e1 + 4 + 6e12 - 8e2 +
3e2 - 6e12 + 9 + 12e1 +
4e12 - 8e2 + 12e1 + 16 =
1 + 4 + 9 + 16 +
2e1 + 2e1 + 12e1 + 12e1 +
3e2
1 + 2e1 + 2e1 + 3e2 + 3e2 + (4e12-4e12) + 
4 + 9 + (6e1e2-6e1e2) + (-12e1+12e1) + 16
"""


mva = Blade(mv).adjoint().b

ic(mv)
ic(mva)


def multiply(left: MV, table: MulT, right: MV):
    return left[None].T * table * right


left = mv[None].T * multiplication_table
ic(left)

y = multiply(mv, multiplication_table, mva)

ic(y)
ic(y.sum())
