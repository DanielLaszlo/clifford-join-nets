from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

from yalgebra.callbacks.logging import CometLogger
from yalgebra.data.synthetic.dataset import GenericDataset
from yalgebra.experiments.config import Config
from yalgebra.models.algebra.algebra import Algebra
from yalgebra.trainers.trainer import Experiment

from yalgebra.models.simple import JoinByDualWedgeDual, WeightedGP


def load_join_learnability_experiment(config: Config) -> Experiment:
    dataset = GenericDataset(
        dataset_folder=config.dataset.dataset_folder,
        num_samples=config.dataset.num_samples,
        batch_size=config.dataset.batch_size,
    )
    device = torch.device(config.device)

    algebra = Algebra(signature=(0, 1, 1))

    model = WeightedGP(algebra).to(device)

    optimizer = Adam(model.parameters(), lr=config.optimizer.lr)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)

    experiment = Experiment(
        experiment_name=config.name,
        device=device,
        max_steps=config.trainer.max_steps,
        val_check_interval=config.trainer.val_check_interval,
        dataset=dataset.loader,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        metrics_logger=CometLogger(config) if config.logging == "comet" else None,
    )

    return experiment


def load_join_learnability_dual_wedge_dual_experiment(config: Config) -> Experiment:
    """
    NOTE: Only difference here is the model
    """
    dataset = GenericDataset(
        dataset_folder=config.dataset.dataset_folder,
        num_samples=config.dataset.num_samples,
        batch_size=config.dataset.batch_size,
    )
    device = torch.device(config.device)

    algebra = Algebra(signature=(0, 1, 1))

    model = JoinByDualWedgeDual(algebra).to(device)

    optimizer = Adam(model.parameters(), lr=config.optimizer.lr)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)

    experiment = Experiment(
        experiment_name=config.name,
        device=device,
        max_steps=config.trainer.max_steps,
        val_check_interval=config.trainer.val_check_interval,
        dataset=dataset.loader,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        metrics_logger=CometLogger(config) if config.logging == "comet" else None,
    )

    return experiment


def join_learnability(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_join_learnability_experiment(config)
    experiment.run()


def join_by_dual_wedge_dual(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_join_learnability_dual_wedge_dual_experiment(config)
    experiment.run()
