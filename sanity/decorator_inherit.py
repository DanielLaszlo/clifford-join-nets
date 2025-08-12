from typing import TypeVar, cast, dataclass_transform

import torch
import torch.nn as nn


import attrs
import attr

T = TypeVar("T", bound=type)


@dataclass_transform(eq_default=False, field_specifiers=(attr.attrib, attrs.field))
def nn_module(cls: T) -> T:
    # If it's already a Module, leave it alone
    if issubclass(cls, nn.Module):
        return cls

    # Build a new class: original first, then nn.Module
    New = type(
        cls.__name__,
        (cls, nn.Module),
        dict(cls.__dict__),
    )

    def pre(self: object):
        print("Hello pre init")
        super(New, self).__init__()

    def post(self: object):
        print("hello post init")
        if hasattr(self, "__post_init__"):
            self.__post_init__()

    New.__module__ = cls.__module__
    New.__doc__ = cls.__doc__
    New.__attrs_pre_init__ = pre
    New.__attrs_post_init__ = post

    New = attrs.define(New, eq=False)
    return cast(T, New)


@nn_module
class F:
    l: nn.Linear = attrs.field(factory=lambda: nn.Linear(3, 4))

    def __post_init__(self):
        print("B init")

    def forward(self, x):
        return self.l(x)

    def asd(self):
        return 0


class E(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(3, 4)

    def forward(self, x):
        return self.l(x)

    def asd(self):
        return 0


f = F()
print(f)
y = f.forward(torch.tensor([1.0, 2.0, 3.0]))
print(y)
f.asd()

e = E()
print(e)
y = e(torch.tensor([1.0, 2.0, 3.0]))
print(y)
e.asd()
