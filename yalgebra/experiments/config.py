from pathlib import Path
from typing import Literal
from pydantic import BaseModel
from pydantic_yaml import parse_yaml_raw_as, to_yaml_str


class Dataset(BaseModel):
    dataset_folder: Path
    batch_size: int = 128
    num_samples: int = 65536


class Model(BaseModel):
    in_features: int = 3
    hidden_features: int = 96
    num_layers: int = 4
    out_features: int = 1


class Optimizer(BaseModel):
    lr: float = 0.001


class Trainer(BaseModel):
    max_steps: int = 131072
    val_check_interval: int = 1024


class Config(BaseModel):
    name: str
    device: str = "cuda"
    logging: Literal["comet", "local"] = "comet"
    val_check_interval: int = 1024

    dataset: Dataset
    model: Model
    optimizer: Optimizer
    trainer: Trainer

    @staticmethod
    def from_file(file: Path) -> "Config":
        with file.open() as f:
            config = f.read()

        return parse_yaml_raw_as(Config, config)


def default() -> Config:
    return Config(
        name="o3",
        dataset=Dataset(dataset_folder=Path("datasets/o3")),
        model=Model(),
        optimizer=Optimizer(),
        trainer=Trainer(),
    )


def o3_join() -> Config:
    return Config(
        name="o3-join",
        dataset=Dataset(dataset_folder=Path("datasets/o3")),
        model=Model(),
        optimizer=Optimizer(),
        trainer=Trainer(),
    )


def implicit_join() -> Config:
    return Config(
        name="implicit-join",
        dataset=Dataset(dataset_folder=Path("datasets/join")),
        model=Model(in_features=2, num_layers=2, out_features=16),
        optimizer=Optimizer(),
        trainer=Trainer(),
    )


def wedge_learnability() -> Config:
    return Config(
        name="wedge-learnability",
        dataset=Dataset(dataset_folder=Path("datasets/wedge")),
        model=Model(in_features=2, num_layers=1, out_features=1),
        optimizer=Optimizer(),
        trainer=Trainer(),
    )
