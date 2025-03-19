import wandb
from wandb.sdk.wandb_run import Run

from yalgebra.dataclasses import dataclass, postinitfield
from yalgebra.experiments.config import Config

from yalgebra.models.base import ComputedMetrics


@dataclass
class WandBLogger:
    config: Config
    project: str = "PGA"
    run: Run = postinitfield()

    def __post_init__(self):
        self.run = wandb.init(
            project=self.project,
            config=self.config.model_dump(),
        )

    def log(self, metrics: ComputedMetrics, namespace: str):
        self.run.log({f"{namespace}/{k}": v for k, v in metrics.state_dict()})
