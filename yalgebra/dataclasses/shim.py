from typing import Any

from attrs import define, field as attrsfield

from torch import nn

# Export these
field = attrsfield


# NOTE: if eq=True (by default), attrs will create an __eq__, and then python will set __hash__ to None, 
# marking the wrapped class explicitly unhashable, which conflicts with pytorch's mechanisms
def dataclass(*args, **kwds):
    default = dict(eq=False)
    default.update(kwds)
    return define(*args, **default)


class DataclassModule(nn.Module):
    def __attrs_pre_init__(self):
        # Call torch.nn.Module.__init__(), so that the internal mechanism of Module is initialized correctly
        super().__init__()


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
    a: int = postinitfield(factory=lambda: 10, repr=True)


if __name__ == "__main__":
    from icecream import ic

    f = postinitfield(repr=True)
    ic(f)

    x = X()

    ic(x)
