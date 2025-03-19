from functools import partial
from typing import Any, Callable, TypeVar, dataclass_transform

import attrs
import attr
from torch import nn

# Export these
field = attrs.field

T = TypeVar("T")


# NOTE: if eq=True (by default), attrs will create an __eq__, and then python will set __hash__ to None,
# marking the wrapped class explicitly unhashable, which conflicts with pytorch's mechanisms
@dataclass_transform(eq_default=False, field_specifiers=(attr.attrib, attrs.field))
def dataclass(cls: type[T]) -> type[T]:
    return attrs.define(cls, eq=False)

@dataclass_transform(eq_default=False, field_specifiers=(attr.attrib, attrs.field))
def nn_dataclass(cls: type[T]) -> type[T]:
    def pre_init(self: object):
        super(cls, self).__init__()

    def post_init(self: object):
        if hasattr(self, "__post_init__"):
            self.__post_init__()

    cls.__attrs_pre_init__ = pre_init
    cls.__attrs_post_init__ = post_init
    return attrs.define(cls, eq=False)


class DataclassModule(nn.Module):
    def __attrs_pre_init__(self):
        # Call torch.nn.Module.__init__(), so that the internal mechanism of Module is initialized correctly
        super().__init__()


postinitfield = partial(field, init=False)


@dataclass
class X:
    a: int = postinitfield(factory=lambda: 10, repr=True)


if __name__ == "__main__":
    from icecream import ic

    f = postinitfield(repr=True)
    g = postinitfield(repr=True)
    ic(f)
    ic(g)

    x = X()

    ic(x)
