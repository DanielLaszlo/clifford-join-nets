from datetime import datetime
from enum import Enum
import math
from pathlib import Path
from time import time
from typing import Callable

from loguru import logger

import torch
from torch import nn, Tensor, isnan
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from yalgebra.callbacks.checkpoint import Checkpoint
from yalgebra.callbacks.logging import CometLogger
from yalgebra.data.synthetic.dataset import DatasetLoader
from yalgebra.models.base import ComputedMetrics, RunningMetrics, Loss, Metrics
from yalgebra.dataclasses import dataclass, nn_dataclass, postinitfield
from yalgebra.trainers.progress import Progress


@nn_dataclass
class Trainer:
    model: nn.Module
    optimizer: Optimizer

    def __post_init__(self):
        logger.info("Model Summary:", self.model)
        logger.info(f"Total parameters: {human_format(count_parameters(self.model))}")

    def train_step(
        self,
        input: Tensor,
        target: Tensor,
        metrics: RunningMetrics,
        logging_enabled: bool,
    ):
        self.model = self.model.train()
        y: tuple[Tensor, Loss] = self.model(input, target)
        loss, batch_metrics = y

        metrics.append(batch_metrics)

        self.optimizer.zero_grad(set_to_none=True)
        _ = loss.backward()
        self.optimizer.step()

        if isnan(loss):
            raise ValueError("Loss is NaN")

        if logging_enabled:
            logger.info(f"[Trainer] training loss: {loss:.4f}")


class ModelStatus(Enum):
    IMPROVED = "improved"
    WORSENED = "worsened"


class Split(Enum):
    TRAIN = "train"
    TEST = "test"
    VAL = "val"


@dataclass
class Experiment:
    # Parameters
    experiment_name: str
    device: torch.device
    max_steps: int
    val_check_interval: int

    dataset: DatasetLoader
    model: nn.Module
    optimizer: Optimizer
    scheduler: LRScheduler

    metrics_logger: CometLogger | None

    # default parameters
    max_val_batches: int = int(1e10)
    logging_interval: int = 256
    experiments_root_folder: Path = Path("experiments")

    # derived (post_init) parameters
    trainer: Trainer = postinitfield(repr=True)
    progress: Progress = postinitfield(factory=lambda: Progress())

    metrics: Metrics = postinitfield(factory=Metrics)
    best_metrics: ComputedMetrics = postinitfield(factory=ComputedMetrics)

    checkpoint_file: Path = postinitfield(repr=True)
    improvement_patience: int = 64

    def __post_init__(self):
        checkpoints_folder = (
            self.experiments_root_folder / self.experiment_name / "checkpoints"
        )
        # NOTE: .load()ing this checkpoint will modify self.model, self.optimizer, ...
        Checkpoint(
            self.model,
            self.optimizer,
            self.metrics,
            self.best_metrics,
            self.progress,
        ).load_if_exists(checkpoints_folder)

        self.checkpoint_file = (
            checkpoints_folder / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        )
        self.checkpoint_file.parent.mkdir(exist_ok=True, parents=True)

        if torch.cuda.is_available() and self.device.type != "cuda":
            logger.warning(
                f"[Experiment] CUDA is available, but we are not using it. Device is {self.device}"
            )

        self.trainer = Trainer(self.model, self.optimizer)

        self.progress = Progress()

    @property
    def should_stop(self):
        if self.progress.global_step >= self.max_steps:
            logger.info(
                f"[Experiment/stopping]: global_step {self.progress.global_step} reached max_steps ({self.max_steps})"
            )
            return True
        elif self.improvement_patience < 0:
            logger.info(
                "[Experiment/stopping]: Early stopping, ran out of patience for improvement"
            )
            return True
        return False

    @property
    def should_log(self):
        return (self.progress.global_step % self.logging_interval) == 0

    @property
    def should_validate(self):
        return (self.progress.global_step % self.val_check_interval) == 0

    def log_metrics(
        self,
        metrics: ComputedMetrics,
        split: Split,
        **kwds: float,
    ):
        m = metrics.state_dict() | kwds
        namespace = str(split.value)
        step = self.progress.global_step
        epoch = self.progress.current_epoch

        if self.metrics_logger is not None:
            self.metrics_logger.log(
                metrics=m,
                namespace=namespace,
                epoch=epoch,
                step=step,
            )

    def run(self):
        start_time = time()
        last_global_step = self.progress.global_step
        for epoch in self.progress.count_epochs():
            logger.info(f"[Experiment/training] Current epoch: {epoch}")
            if self.should_stop:
                logger.info("[Experiment/training] FINISHED")
                break

            logger.info(
                f"[Experiment/training] current epoch: {self.progress.current_epoch:>6} "
            )
            for batch, current_step in zip(
                self.dataset.train_loader, self.progress.count_steps()
            ):
                if self.should_log:
                    logger.info(
                        f"[Experiment/training] current step: {current_step:>6}"
                    )
                input, target = to_device(self.device, *batch)
                self.trainer.train_step(
                    input, target, self.metrics.train, self.should_log
                )
                self.scheduler.step()

                if self.should_log:
                    current_time = time()
                    train_metrics = self.metrics.train.compute()
                    iteration_speed = (current_time - start_time) / (
                        self.progress.global_step + 1 - last_global_step
                    )

                    self.log_metrics(
                        metrics=train_metrics,
                        split=Split.TRAIN,
                        iteration_speed=iteration_speed,
                        lr=self.optimizer.param_groups[0]["lr"],
                    )

                if self.should_validate:
                    model_statuses = self.test_loop(
                        split=Split.VAL,
                        logging_context="[Experiment/validation]",
                        callbacks=[self.on_val_end],
                    )

                    # Test if the model improved
                    if model_statuses[0] == ModelStatus.IMPROVED:
                        _ = self.test_loop(
                            split=Split.TEST,
                            logging_context="[Experiment/testing]",
                        )

    @torch.no_grad()
    def test_loop(
        self,
        split: Split,
        logging_context: str,
        logging_interval: int = 32,
        callbacks: list[Callable[[ComputedMetrics], ModelStatus]] | None = None,
    ):
        metrics = RunningMetrics()
        if split == Split.VAL:
            data_loader = self.dataset.val_loader
        elif split == Split.TEST:
            data_loader = self.dataset.test_loader
        else:
            logger.error(f"Invalid split: {split}")
            raise ValueError()
        callbacks = callbacks or []
        self.model = self.model.eval()
        t0 = time()

        num_iterations = min(len(data_loader), self.max_val_batches)
        for batch_idx, batch in zip(range(num_iterations), data_loader):
            input, target = to_device(self.device, *batch)
            y: tuple[Tensor, Loss] = self.model(input, target)
            _, batch_metrics = y

            metrics.append(batch_metrics)

            if batch_idx % logging_interval == 0:
                logger.info(
                    f"{logging_context} Step: {self.progress.global_step} Batch: {batch_idx} / {len(data_loader)}"
                )

        test_metrics = metrics.compute()
        t1 = time()
        iteration_speed = (t1 - t0) / num_iterations

        self.log_metrics(
            metrics=test_metrics,
            split=split,
            iteration_speed=iteration_speed,
        )

        return [callback(test_metrics) for callback in callbacks]

    def on_val_end(self, metrics: ComputedMetrics):
        # Check if the metrics improved, and if they did, let's save the current state
        if metrics.has_improved(self.best_metrics):
            self.best_metrics = metrics

            Checkpoint(
                self.model,
                self.optimizer,
                self.metrics,
                self.best_metrics,
                self.progress,
            ).save(self.checkpoint_file)
            return ModelStatus.IMPROVED
        else:
            self.improvement_patience -= 1
            return ModelStatus.WORSENED


def to_device(device: torch.device, *batch: Tensor) -> tuple[Tensor, ...]:
    return tuple(b.to(device) for b in batch)


def human_format(num: float) -> str:
    if num == 0:
        return "0"
    suffixes = ["", "K", "M", "B", "T"]
    magnitude = min(int(math.log(num, 1000)), len(suffixes) - 1)
    scaled_num: float = num / 1000**magnitude
    return f"{scaled_num:.3g}{suffixes[magnitude]}"


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
