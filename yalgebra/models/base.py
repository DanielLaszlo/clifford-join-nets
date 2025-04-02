from pathlib import Path

import torch
from torch import Tensor

from yalgebra.dataclasses import dataclass, field


@dataclass
class Loss:
    losses: Tensor


@dataclass
class ComputedMetrics:
    loss: Tensor | None = field(factory=lambda: None)

    def has_improved(self, baseline: "ComputedMetrics") -> bool:
        assert self.loss is not None, (
            "There are no losses attached to this metrics object"
        )

        if baseline.loss is None:
            # There is no baseline, so we improved
            return True
        else:
            comparison = self.loss.mean() < baseline.loss.mean() # TODO: this is a bit of a dirty fix here :(
            return bool(comparison)

    def state_dict(self):
        return {"loss": self.loss}

    def load_state_dict(self, state: dict[str, Tensor | None]):
        self.loss = state["loss"]


@dataclass
class RunningMetrics:
    losses: list[Tensor] = field(factory=list)

    def append(self, metric: Loss):
        self.losses.append(metric.losses)

    def compute(self, and_forget: bool = True) -> ComputedMetrics:
        if not self.losses:
            mean_loss = None
        else:
            mean_loss = torch.cat(self.losses).mean()

        if and_forget:
            self.losses = list()

        return ComputedMetrics(mean_loss)

    def state_dict(self):
        return {"losses": self.losses}

    def load_state_dict(self, state: dict[str, list[Tensor]]):
        self.losses = state["losses"]


@dataclass
class Metrics:
    train: RunningMetrics = field(factory=RunningMetrics)
    val: RunningMetrics = field(factory=RunningMetrics)

    def state_dict(self):
        return dict(
            train=self.train.state_dict(),
            val=self.val.state_dict(),
        )

    def load_state_dict(self, state: dict[str, dict[str, list[Tensor]]]):
        self.train.load_state_dict(state["train"])
        self.val.load_state_dict(state["val"])


if __name__ == "__main__":
    from icecream import ic

    dm = RunningMetrics()
    dm.append(Loss(torch.tensor([1, 2, 3])))
    dm.append(Loss(torch.tensor([4, 5, 6])))
    dm.append(Loss(torch.tensor([7, 8, 9])))
    ic(dm.state_dict())
    p = Path("dm.pth")
    torch.save(dm, p)

    ic(dm)
    x = torch.load(p)
    ic(x)
