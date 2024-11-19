import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from loguru import logger

import torch
from torch import nn, Tensor, isnan
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader


from yalgebra.callbacks.checkpoint import Checkpoint, Metrics
from yalgebra.data.synthetic.o3 import DatasetLoader
from yalgebra.models.base import Loss
from yalgebra.trainers.progress import Progress


@dataclass
class Tester:

    def __call__(self, model: nn.Module, test_loader: DataLoader):
        with torch.no_grad():
            self.test_loop(model, optimizer, test_loader, validation=False)

    @torch.no_grad()  # pyright: ignore[reportUntypedFunctionDecorator]
    def test_loop(self, model):
        pass


@dataclass
class Trainer:
    data: DatasetLoader  # pyright: ignore[reportMissingTypeArgument]
    model: nn.Module
    optimizer: Optimizer

    def __post_init__(self):
        logger.info("Model Summary:", self.model)
        logger.info(f"Total parameters: {human_format(count_parameters(self.model))}")

    def train_step(self, input: Tensor, target: Tensor, logging_enabled: bool):
        self.model = self.model.train()
        loss: Loss = self.model(input, target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.loss.backward()  # pyright: ignore[reportUnusedCallResult]
        self.optimizer.step()

        if isnan(loss.loss):
            raise ValueError("Loss is NaN")

        if logging_enabled:
            logger.info(f"[Trainer] training loss: {loss.loss:.4f}")

    def fit(self):

        pass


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
    metrics: Metrics

    # default parameters
    progress: Progress = field(init=False, default_factory=lambda: Progress())
    max_val_batches: int = int(1e10)
    logging_interval: int = 256
    experiments_root_folder: Path = field(init=False, default=Path("experiments"))

    # derived (post_init) parameters
    checkpoint_file: Path = field(init=False)
    checkpoint: Checkpoint = field(init=False)
    trainer: Trainer = field(init=False)

    def __post_init__(self):
        self.checkpoint_file = self.experiments_root_folder / self.experiment_name

        # NOTE: .load()ing this checkpoint will modify self.model, self.optimizer, ...
        self.checkpoint = Checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            metrics=self.metrics,
            progress=self.progress,
        )
        self.checkpoint.load_if_exists(self.checkpoint_file)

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

    @torch.no_grad()
    def test_loop(self, testing: bool = False, logging_interval: int = 32):
        self.model = self.model.eval()

        if testing:
            data_loader = self.dataset.test_loader
        else:
            data_loader = self.dataset.val_loader

        num_iterations = min(len(data_loader), self.max_val_batches)
        for batch_idx, batch in zip(range(num_iterations), data_loader):
            input, target = to_device(self.device, *batch)
            loss: Loss = self.model(input, target)

            if batch_idx % logging_interval == 0:
                logger.info(
                    f"[Experiment/{'testing' if testing else 'validation'}] Step: {self.progress.global_step} Batch: {batch_idx} / {len(data_loader)}"
                )

        if not testing:
            self.on_test_end()

    def on_test_end(self):
        pass

    def run(self):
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
                    logger.info(f"[Experiment/training] current step: {current_step:>6} ")
                self.trainer.train_step(input, target, self.should_log)
                self.scheduler.step()

                if self.should_validate:
                    self.test_loop(testing=False)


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
