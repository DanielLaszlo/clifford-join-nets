import torch
import torch.nn as nn


def nn_module(cls):
    # If it's already a Module, leave it alone
    if issubclass(cls, nn.Module):
        return cls
    # Build a new class: original first, then nn.Module
    new = type(cls.__name__, (cls, nn.Module), {})
    new.__module__ = cls.__module__
    new.__doc__ = cls.__doc__
    return new


@nn_module
class B:
    def __init__(self):
        super().__init__()  # this will call nn.Module.__init__()
        self.l = nn.Linear(3, 4)

    def forward(self, x):
        return self.l(x)


b = B()
y = b.forward(torch.tensor([1.0, 2.0, 3.0]))

print(b)
print(y)
