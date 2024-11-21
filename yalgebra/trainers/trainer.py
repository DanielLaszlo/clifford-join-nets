from datetime import datetime
import math
from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import Callable

from loguru import logger

import torch
from torch import nn, Tensor, isnan
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader


from yalgebra.callbacks.checkpoint import Checkpoint
from yalgebra.data.util import T
from yalgebra.data.synthetic.o3 import DatasetLoader
from yalgebra.models.base import ComputedMetrics, RunningMetrics, Loss, Metrics
from yalgebra.models.dataclass_module import postinitfield
from yalgebra.trainers.progress import Progress


@dataclass
class Trainer:
    data: DatasetLoader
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
    metrics: Metrics = postinitfield(default_factory=Metrics)
    best_metrics: ComputedMetrics = postinitfield(default_factory=ComputedMetrics)

    # default parameters
    progress: Progress = postinitfield(default_factory=lambda: Progress())
    max_val_batches: int = int(1e10)
    logging_interval: int = 256
    experiments_root_folder: Path = postinitfield(default=Path("experiments"))

    # derived (post_init) parameters
    checkpoint_file: Path = postinitfield(repr=True)
    # checkpoint: Checkpoint = postinitfield(repr=True)
    trainer: Trainer = postinitfield(repr=True)

    def __post_init__(self):
        checkpoints_folder = (
            self.experiments_root_folder / self.experiment_name / "checkpoints"
        )
        checkpoints_folder.mkdir(exist_ok=True, parents=True)
        # NOTE: .load()ing this checkpoint will modify self.model, self.optimizer, ...
        checkpoint = Checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            running_metrics=self.metrics,
            metrics=self.best_metrics,
            progress=self.progress,
        )
        checkpoint.load_if_exists(checkpoints_folder)

        self.checkpoint_file = (
            checkpoints_folder / f"{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}"
        )

        self.model = self.model.to(self.device)
        if torch.cuda.is_available() and self.device.type != "cuda":
            logger.warning(
                f"[Experiment] CUDA is available, but we are not using it. Device is {self.device}"
            )

        self.trainer = Trainer(
            data=self.dataset, model=self.model, optimizer=self.optimizer
        )

        self.progress = Progress()

    @property
    def should_stop(self):
        if self.progress.global_step >= self.max_steps:
            logger.info(
                f"[Experiment/stopping]: global_step {self.progress.global_step} reached max_steps ({self.max_steps})"
            )
            return True
        return False

    @property
    def should_log(self):
        return (self.progress.global_step % self.logging_interval) == 0

    @property
    def should_validate(self):
        return (self.progress.global_step % self.val_check_interval) == 0

    def log_training_metrics(self, train_metrics: ComputedMetrics, **kwds: float):
        step = {"step": self.progress.global_step}
        metrics = train_metrics.state_dict() | step | kwds
        # TODO: log these to comet or somewhere
        print(metrics)

    @torch.no_grad()
    def test_loop(
        self,
        data_loader: DataLoader[list[T]],
        metrics: RunningMetrics,
        logging_context: str,
        logging_interval: int = 32,
        callbacks: list[Callable[[ComputedMetrics], None]] | None = None,
    ):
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

        self.log_training_metrics(test_metrics, iteration_speed=iteration_speed)

        for callback in callbacks:
            callback(test_metrics)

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

    def run(self):
        start_time = time()
        last_global_step = self.progress.global_step
        for epoch in self.progress.count_epochs():
            if self.should_stop:
                break

            logger.info(
                f"[Experiment/training] current epoch: {self.progress.current_epoch:>6} "
            )
            for batch, current_step in zip(
                self.dataset.train_loader, self.progress.count_steps()
            ):
                input, target = to_device(self.device, *batch)

                if self.should_log:
                    logger.info(
                        f"[Experiment/training] current step: {current_step:>6} "
                    )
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

                    lr = self.optimizer.param_groups[0]["lr"]

                    self.log_training_metrics(
                        train_metrics,
                        step=self.progress.global_step,
                        iteration_speed=iteration_speed,
                        lr=lr,
                        epoch=epoch,
                    )

                if self.should_validate:
                    self.test_loop(
                        self.dataset.val_loader,
                        self.metrics.val,
                        logging_context="[Experiment/validation]",
                        callbacks=[self.on_val_end],
                    )
        # Test
        self.test_loop(
            self.dataset.test_loader,
            RunningMetrics(),
            logging_context="[Experiment/testing]",
        )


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
