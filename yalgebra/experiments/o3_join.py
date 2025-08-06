from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

from yalgebra.callbacks.logging import CometLogger
from yalgebra.data.synthetic.dataset import O3Dataset
from yalgebra.experiments.config import Config
from yalgebra.models.cgjoinmlp import O3CGJoinMLP
from yalgebra.models.cgmlp import O3CGMLP
from yalgebra.trainers.trainer import Experiment


def load_experiment(config: Config) -> Experiment:
    dataset = O3Dataset(
        dataset_folder=config.dataset.dataset_folder,
        num_samples=config.dataset.num_samples,
        batch_size=config.dataset.batch_size,
    )

    device = torch.device(config.device)

    model = O3CGJoinMLP(
        in_features=config.model.in_features, hidden_features=config.model.hidden_features, num_layers=config.model.num_layers
    ).to(device)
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
        metrics_logger=CometLogger(config),
    )

    return experiment


def load_implicit_join_experiment(config: Config) -> Experiment:
    dataset = O3Dataset(
        dataset_folder=config.dataset.dataset_folder,
        num_samples=config.dataset.num_samples,
        batch_size=config.dataset.batch_size,
    )

    device = torch.device(config.device)

    model = O3CGJoinMLP(
        in_features=config.model.in_features, hidden_features=config.model.hidden_features, num_layers=config.model.num_layers, out_features=config.model.out_features
    ).to(device)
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
        metrics_logger=CometLogger(config),
    )

    return experiment


def o3_join(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_experiment(config)
    experiment.run()


def implicit_join(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_implicit_join_experiment(config)
    experiment.run()
