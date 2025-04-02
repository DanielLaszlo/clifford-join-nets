import os
from typing import Any
from loguru import logger

from comet_ml import CometExperiment, start

from torch import Tensor

from yalgebra.dataclasses import dataclass, postinitfield
from yalgebra.experiments.config import Config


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
            self.experiment.log_parameters(self.config.model_dump())

    def log(
        self,
        metrics: dict[str, Any],
        namespace: str,
        epoch: int,
        step: int | None,
    ):
        cpu_metrics = {k: m.cpu() if isinstance(m, Tensor) else m for k, m in metrics.items()}
        if self.experiment is not None:
            self.experiment.log_metrics(
                cpu_metrics, prefix=namespace, step=step, epoch=epoch
            )
        else:
            logger.info(metrics)
