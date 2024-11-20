from dataclasses import dataclass, field
from torch import nn

class Module(nn.Module):
    def __new__(cls, *args, **kwds):
        instance = super().__new__(cls)
        nn.Module.__init__(instance)

        return instance


class X(Module):
    def __init__(self, name="x"):
        self.name = name


@dataclass
class F(Module):
    # x: X | None = field(default=None) # NOTE: this doesn't work for some reason
    x: X | None = field(default_factory=lambda: None)

    def __post_init__(self):
        if self.x is None:
            print("reassigning")
            self.x = X('y')
        pass


f = F()

print(f)
print(f.x.name)
