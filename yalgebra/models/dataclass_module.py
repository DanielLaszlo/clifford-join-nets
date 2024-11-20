from dataclasses import dataclass, field
from typing import Any

from torch import nn


class DataclassModule(nn.Module):
    def __new__(cls, *args: Any, **kwds: Any) -> "DataclassModule":
        instance = super().__new__(cls)
        # NOTE: pytorch wants a super().__init__ call before assigning submodules
        # so if we want to pass an nn.Module to a @dataclass annotated Module, but don't want to create our custom __init__(),
        # and instead want to rely on @dataclass generated __init__, we need to call super().__init__() before the subclass's __init__ is called
        # hence the next line in this function
        nn.Module.__init__(instance)
        return instance


def postinitfield(**kwds: Any):
    default: dict[str, Any] = dict(
        init=False,
        repr=False,
    )
    default.update(kwds)
    f = field(**default)
    return f


@dataclass
class X:
    a: int = postinitfield(default_factory=lambda: 10, repr=True)


if __name__ == "__main__":
    from icecream import ic

    f = postinitfield(repr=True)
    ic(f)

    x = X()

    ic(x)
