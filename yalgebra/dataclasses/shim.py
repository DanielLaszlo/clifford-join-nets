from typing import Any

from attrs import define, field as attrsfield

from torch import nn

# Export these
dataclass = define
field = attrsfield


class DataclassModule(nn.Module):
    def __attrs_pre_init__(self):
        # Call torch.nn.Module.__init__(), so that the internal mechanism of Module is initialized correctly
        super().__init__()

    def __post_init__(self):
        # The default __post_init__, it does nothing, subclasses can overwrite this
        pass

    def __attrs_post_init__(self):
        self.__post_init__()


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
