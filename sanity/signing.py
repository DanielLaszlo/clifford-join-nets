from types import SimpleNamespace
from yalgebra.dataclasses import dataclass
from functools import cached_property

import torch

self = SimpleNamespace()

bbo_grades: torch.Tensor = torch.arange(10)


@dataclass
class A:
    bbo_grades: torch.Tensor

    @cached_property
    def _alpha_signs(self):
        return torch.pow(-1, self.bbo_grades)

    @cached_property
    def _beta_signs(self):
        return torch.pow(-1, self.bbo_grades * (self.bbo_grades - 1) // 2)

    @cached_property
    def _gamma_signs(self):
        return torch.pow(-1, self.bbo_grades * (self.bbo_grades + 1) // 2)


@dataclass
class B:
    basis_blade_grades: torch.Tensor
    signs = torch.tensor([1, -1])

    @cached_property
    def alpha_signs(self):
        """
        [ + - + - ...]
        """
        # [0,  1,  0,  1, ...]
        indicator = self.basis_blade_grades % 2
        # [1, -1,  1, -1, ...]
        signs = self.signs[indicator]
        return signs

    @cached_property
    def beta_signs(self):
        """
        the number of swaps needed for reversion
        depends only on the grade of the blade
        e.g.
        e123 // 2 swaps
        e231 // 1 swap  
        e321

        so it is basically (g-1)+(g-2)+...+1 = g(g-1)/2

        [ + + - - + + - - ...]
        """
        # [0, 0, 1, 1, 2, 2, 3, 3, ...]
        indicator = (self.basis_blade_grades // 2) % 2
        signs = self.signs[indicator]
        return signs

    @cached_property
    def gamma_signs(self):
        """
        [ + - - + + - - + + ...
        """
        indicator = ((self.basis_blade_grades + 1) // 2) % 2
        signs = self.signs[indicator]
        return signs


a = A(bbo_grades)
b = B(bbo_grades)


a._alpha_signs
b.alpha_signs


a._beta_signs

b.beta_signs

a._gamma_signs

b.gamma_signs


import numpy as np


x = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
)

x = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
    ],
)

x = np.array(
    [
        [0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
)

y = torch.from_numpy(x)
