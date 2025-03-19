import os
from loguru import logger

from comet_ml import CometExperiment, start


from yalgebra.dataclasses import dataclass, postinitfield
from yalgebra.experiments.config import Config

from yalgebra.models.base import ComputedMetrics


@dataclass
class CometLogger:
    config: Config
    project: str = "PGA"
    experiment: CometExperiment | None = postinitfield()

    def __post_init__(self):
        api_key = os.getenv("COMET_API_KEY")
        if api_key is None:
            logger.warning(
                "COMET_API_KEY not found, continuing without logging metrics"
            )
            self.experiment = None
        else:
            self.experiment = start(
                api_key=api_key,
                project_name="experiments",
                workspace="yalgebra",
            )

    def log(self, metrics: ComputedMetrics, namespace: str):
        if self.experiment is not None:
            self.experiment.log_metrics(
                {f"{namespace}/{k}": v for k, v in metrics.state_dict().items()}
            )
        else:
            logger.info(metrics)
