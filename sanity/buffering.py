from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, TypeVar, Union
from torch import Tensor, save

from icecream import ic
import torch
from torch.nn import Linear
from torch.optim import Adam, Optimizer


# @dataclass
# class A:
#     x: int
#     y: int
#     z: int
#     o: Optimizer
#
#
# path = Path("a.pt")
#
# l = Linear(2, 3)
# o = Adam(l.parameters())
#
# # a = A(1, 2, o) # ic(a)
# # torch.save(a, path)
#
# b = torch.load(path)
#
# ic(b)

from torch import nn
from torch.nn.parameter import Buffer

from yalgebra.dataclasses.shim import nn_dataclass, field as nn_field


class A(nn.Module):
    pass


T = TypeVar("T")


# @dataclass
# class W(Generic[T]):
#     o: T
#
#
# @dataclass
# class MultiplicationTable(nn.Module):
#     cayley_values: list[int] = field(repr=False)
#     x: W
#     cayley: Buffer = field(init=False)
#     a: A = field(init=False)
#
#     def __post_init__(self):
#         super().__init__()
#         self.cayley = Buffer(torch.tensor(self.cayley_values))
#         self.a = x.o

# a = A()
# x = W(a)
# mt = MultiplicationTable([1, 2, 3], x)
#
# ic(mt)
#
# # mt.to('cuda')
# # ic(mt)


# @dataclass
# class Module(nn.Module):
#     pass
#
#     def __setattr__(self, name: str, value: Tensor | nn.Module) -> None:
#         return super().__setattr__(name, value)


@nn_dataclass
class MultiplicationTable(nn.Module):
    cayley_values: list[int] = nn_field(repr=False)
    # x: W
    a: A
    cayley: Buffer = nn_field(init=False)

    def __post_init__(self):
        self.cayley = Buffer(torch.tensor(self.cayley_values))


a = A()
mt = MultiplicationTable([1, 2, 3], a)

ic(mt)

# mt.to('cuda')
# ic(mt)
