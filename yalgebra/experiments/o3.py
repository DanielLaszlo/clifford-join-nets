from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4, UUID

from loguru import logger

from yalgebra.data.synthetic.o3 import O3Dataset

from yalgebra.models.cglmp import O3CGMLP
from yalgebra.optimizers.adam import Adam
from yalgebra.trainers.trainer import Trainer

from .config import Config


@dataclass
class Experiment:
    dataset: O3Dataset
    model: O3CGMLP
    optimizer: Adam
    trainer: Trainer
    id: UUID = field(default_factory=uuid4)

    def run(self):
        logger.info("Starting experiment", self.id)
        pass


def load_experiment(config: Config) -> Experiment:
    dataset = O3Dataset(
        dataset_folder=config.dataset.dataset_folder,
        num_samples=config.dataset.num_samples,
        batch_size=config.dataset.batch_size,
    )

    model = O3CGMLP(config.model.hidden_features, config.model.num_layers)
    optimizer = Adam(model.parameters(), lr=config.optimizer.lr)
    trainer = Trainer(config.trainer.max_steps, config.trainer.val_check_interval)

    return Experiment(dataset, model, optimizer, trainer)


def o3(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_experiment(config)

    experiment.run()
