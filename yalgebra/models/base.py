from dataclasses import dataclass

from torch import Tensor


@dataclass
class Loss:
    loss: Tensor
    losses: Tensor
