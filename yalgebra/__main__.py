from pathlib import Path

import typer
from loguru import logger

from dotenv import load_dotenv
from pydantic_yaml import to_yaml_file

from yalgebra.experiments.o3 import o3 as o3_experiment
from yalgebra.data.synthetic.o3 import generate_dataset
from yalgebra.data.synthetic.join import generate_dataset as generate_dataset_join
from yalgebra.experiments.o3_join import o3_join as o3_join_experiment
from yalgebra.experiments.o3_join import implicit_join as implicit_join_experiment


load_dotenv()

app = typer.Typer(pretty_exceptions_show_locals=False)


@app.command()
def generate_o3_data(output_folder: Path = Path("datasets/o3")):
    output_folder.mkdir(exist_ok=True, parents=True)
    generate_dataset(output_folder)


@app.command()
def generate_join_data(output_folder: Path = Path("datasets/join")):
    output_folder.mkdir(exist_ok=True, parents=True)
    generate_dataset_join(output_folder)


@app.command()
def generate_default_configs():
    from yalgebra.experiments.config import default, implicit_join
    from icecream import ic

    for cfg in [default, implicit_join]:
        config = cfg()
        logger.info("Creating config: ", config)
        file = Path(f"configs/{config.name}.yaml")
        file.parent.mkdir(exist_ok=True, parents=True)
        _ = ic(config)
        to_yaml_file(file, config)


@app.command()
def o3(config_file: Path):
    print("Running o3 experiment")
    o3_experiment(config_file)


@app.command()
def o3_join(config_file: Path):
    print("Running o3 join experiment")
    o3_join_experiment(config_file)


@app.command()
def implicit_join(config_file: Path):
    print("Running join experiment")
    implicit_join_experiment(config_file)


if __name__ == "__main__":
    app()
