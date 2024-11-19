from dataclasses import dataclass

from torch import Tensor


@dataclass
class Loss:
    loss: Tensor
    losses: Tensor

    def backward(self):
        _ = self.loss.backward()
