from dataclasses import dataclass, field
from typing import List

import torch


@dataclass
class Algebra:
    """
    signature describes what the basis vectors square to
    """

    signature: List[int]
    dimensionality: int = field(init=False)
    representation_length: int = field(init=False)

    def __post_init__(self):
        self.dimensionality = len(self.signature)

        # in a multivector each of the basis vectors are either active or inactive
        self.representation_length = 2**self.dimensionality

    def example(self, batch_size: int, features: int):
        return torch.ones(batch_size, features, self.representation_length)


    def embed(self, tensor: torch.Tensor, tensor_index: torch.Tensor):
        """ """
        # TODO: this feels quite wasteful, and sparse...
        mv = torch.zeros(
            *tensor.shape[:-1],
            self.representation_length,
            device=tensor.device,
            dtype=tensor.dtype
        )

        mv[..., tensor_index] = tensor
        return mv

    @property
    def n_subspaces(self):
        """
        This is the number of subspaces in this algebra, i.e. [scalar, vector, bivector, trivector, ...]
        It's basically dim + 1 (+1 comes from the scalar part)
        """
        return self.dimensionality + 1


if __name__ == "__main__":
    from icecream import ic

    a = Algebra(signature=[1, 1, 1])
    ic(a)
