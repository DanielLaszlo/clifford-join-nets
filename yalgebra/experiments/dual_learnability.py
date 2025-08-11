from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

from yalgebra.callbacks.logging import CometLogger
from yalgebra.data.synthetic.dataset import GenericDataset
from yalgebra.experiments.config import Config
from yalgebra.models.algebra.algebra import Algebra
from yalgebra.trainers.trainer import Experiment

from yalgebra.models.simple import FCGPDual, FCGPDualExplicitPseudoscalar, FCGPDualGated


def load_dual_learnability_experiment(config: Config) -> Experiment:
    dataset = GenericDataset(
        dataset_folder=config.dataset.dataset_folder,
        num_samples=config.dataset.num_samples,
        batch_size=config.dataset.batch_size,
    )
    device = torch.device(config.device)

    algebra = Algebra(signature=(0, 1, 1))

    model = FCGPDual(algebra).to(device)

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


def load_euclidean_dual_learnability_experiment(config: Config) -> Experiment:
    dataset = GenericDataset(
        dataset_folder=config.dataset.dataset_folder,
        num_samples=config.dataset.num_samples,
        batch_size=config.dataset.batch_size,
    )
    device = torch.device(config.device)

    algebra = Algebra(signature=(1, 1, 1))

    model = FCGPDual(algebra).to(device)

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


def load_euclidean_dual_by_pseudoscalar_multiplication(config: Config) -> Experiment:
    dataset = GenericDataset(
        dataset_folder=config.dataset.dataset_folder,
        num_samples=config.dataset.num_samples,
        batch_size=config.dataset.batch_size,
    )
    device = torch.device(config.device)

    algebra = Algebra(signature=(1, 1, 1))

    model = FCGPDualExplicitPseudoscalar(algebra).to(device)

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


def load_gated_dual_learnability_experiment(config: Config) -> Experiment:
    """
    NOTE: The only difference here compared to the previous function is the model
    """
    dataset = GenericDataset(
        dataset_folder=config.dataset.dataset_folder,
        num_samples=config.dataset.num_samples,
        batch_size=config.dataset.batch_size,
    )
    device = torch.device(config.device)

    algebra = Algebra(signature=(0, 1, 1))

    model = FCGPDualGated(algebra).to(device)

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


def euclidean_dual_learnability_0(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_euclidean_dual_by_pseudoscalar_multiplication(config)
    experiment.run()


def dual_learnability(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_dual_learnability_experiment(config)
    experiment.run()


def euclidean_dual_learnability(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_euclidean_dual_learnability_experiment(config)
    experiment.run()


def euclidean_dual_learnability_with_pseudoscalar(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_euclidean_dual_by_pseudoscalar_multiplication(config)
    experiment.run()


def gated_dual_learnability(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_gated_dual_learnability_experiment(config)
    experiment.run()
