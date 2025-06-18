from yalgebra.dataclasses import dataclass
from pathlib import Path

from torch import nn
import torch

from torch.nn.modules.module import _IncompatibleKeys
from torch.optim import Optimizer

from loguru import logger

from yalgebra.models.base import ComputedMetrics, Metrics
from yalgebra.trainers.progress import Progress


@dataclass
class Checkpoint:
    model: nn.Module
    optimizer: Optimizer
    running_metrics: Metrics
    metrics: ComputedMetrics
    progress: Progress

    @staticmethod
    def check_incompatible_keys(incompatible_keys: _IncompatibleKeys, module_name: str):
        if incompatible_keys.missing_keys or incompatible_keys.unexpected_keys:
            raise ValueError(
                f"Loading {module_name}'s state dict yielded incompatible keys: {incompatible_keys}"
            )

    def load_if_exists(self, checkpoint_folder: Path):
        if not checkpoint_folder.exists():
            logger.warning(f"Checkpoints folder {checkpoint_folder} was not found.")
            return

        checkpoints = sorted(list(checkpoint_folder.iterdir()))
        if not checkpoints:
            logger.warning(
                f"No checkpoints found under {checkpoint_folder}. Continuing without loading any checkpoints"
            )
            return

        path = checkpoints[-1]
        logger.info(f"Trying to load latest checkpoint {path}")

        try:
            state_dict = torch.load(path)
        except RuntimeError:
            logger.error(
                "[Checkpoint] Tried loading a CUDA state dict, but only CPU is available. Continuing with CPU loading"
            )
            state_dict = torch.load(path, map_location=torch.device("cpu"))

        mo_ik = self.model.load_state_dict(state_dict["model"])
        self.check_incompatible_keys(mo_ik, "model")

        self.optimizer.load_state_dict(state_dict["optimizer"])
        self.running_metrics.load_state_dict(state_dict["running_metrics"])
        self.metrics.load_state_dict(state_dict["metrics"])

        self.progress.current_epoch = state_dict["epoch"]
        self.progress.global_step = state_dict["step"]

    def save(self, path: Path):
        path.parent.mkdir(exist_ok=True, parents=True)

        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "running_metrics": self.running_metrics.state_dict(),
            "metrics": self.metrics.state_dict(),
            "epoch": self.progress.current_epoch,
            "step": self.progress.global_step,
        }
        torch.save(checkpoint, path)
