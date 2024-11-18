from dataclasses import dataclass, field
from typing import Any

from torch import Tensor, nn


class DataclassModule(nn.Module):
    def __new__(cls, *args: Any, **kwds: Any) -> "DataclassModule":
        instance = super().__new__(cls)
        # NOTE: pytorch wants a super().__init__ call before assigning submodules
        # so if we want to pass an nn.Module to a @dataclass annotated Module, but don't want to create our custom __init__(),
        # and instead want to rely on @dataclass generated __init__, we need to call super().__init__() before the subclass's __init__ is called
        # hence the next line in this function
        nn.Module.__init__(instance)
        return instance


@dataclass(eq=False)
class A(DataclassModule):
    l: nn.Linear
    x: int = 1

    def __post_init__(self):
        print("post init")


l = nn.Linear(1, 2)
a = A(l, 1)

from icecream import ic

ic(a)  # pyright: ignore[reportUnusedCallResult]
ic(list(a.parameters()))  # pyright: ignore[reportUnusedCallResult]
ic(
    isinstance(a, nn.Module)
)  # pyright: ignore[reportUnusedCallResult, reportUnnecessaryIsInstance]
