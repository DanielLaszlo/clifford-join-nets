from dataclasses import dataclass
from pathlib import Path

from torch import nn
import torch

from torch.nn.modules.module import _IncompatibleKeys
from torch.optim import Optimizer

from loguru import logger

from yalgebra.trainers.progress import Progress


class Metrics(nn.Module):
    pass


@dataclass
class Checkpoint:
    model: nn.Module
    optimizer: Optimizer
    metrics: Metrics
    progress: Progress

    @staticmethod
    def check_incompatible_keys(incompatible_keys: _IncompatibleKeys, module_name: str):
        if incompatible_keys.missing_keys or incompatible_keys.unexpected_keys:
            raise ValueError(
                f"Loading {module_name}'s state dict yielded incompatible keys: {incompatible_keys}"
            )

    def load_if_exists(self, path: Path):
        logger.info(f"Trying to load checkpoint {path}")
        if not path.exists():
            logger.warning(
                f"Checkpoint {path} was not found. Continuing without loading it"
            )
            return

        state_dict = torch.load(path)

        mo_ik = self.model.load_state_dict(state_dict["model"])
        self.optimizer.load_state_dict(state_dict["optimizer"])
        me_ik = self.metrics.load_state_dict(state_dict["metrics"])

        self.progress.current_epoch = state_dict["epoch"]
        self.progress.global_step = state_dict["step"]

        self.check_incompatible_keys(mo_ik, "model")
        self.check_incompatible_keys(me_ik, "metrics")

    def save(self, path: Path):
        path.parent.mkdir(exist_ok=True, parents=True)

        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "metrics": self.metrics.state_dict(),
            "epoch": self.progress.current_epoch,
            "step": self.progress.global_step,
        }
        torch.save(checkpoint, path)
