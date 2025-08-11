from pathlib import Path
from typing import cast

import typer
from loguru import logger
from dotenv import load_dotenv
from pydantic_yaml import to_yaml_file


from yalgebra.experiments.config import Config
from yalgebra.experiments.o3 import o3 as o3_experiment
from yalgebra.experiments.o3_join import o3_join as o3_join_experiment

from yalgebra.experiments.wedge_learnability import (
    load_wedge_learnability_experiment,
    wedge_learnability as wedge_learnability_experiment,
    wedge_learnability_1d as wedge_learnability_1d_experiment,
)
from yalgebra.experiments.dual_learnability import (
    dual_learnability as dual_learnability_experiment,
    euclidean_dual_learnability as euclidean_dual_learnability_experiment,
    gated_dual_learnability as gated_dual_learnability_experiment,
    euclidean_dual_learnability_with_pseudoscalar as euclidean_dual_learnability_with_pseudoscalar_experiment,
)

from yalgebra.experiments.join_learnability import (
    join_learnability as join_learnability_experiment,
    join_by_dual_wedge_dual as join_by_dual_wedge_dual_experiment,
)
from yalgebra.experiments.explicit_join import explicit_join as explicit_join_experiment
from yalgebra.experiments.explicit_join_and_gp import (
    explicit_join_and_geometric_product as explicit_join_and_geometric_product_experiment,
)

from yalgebra.experiments.euclidean_join_learnability import (
    euclidean_join_by_dual_wedge_dual as euclidean_join_by_dual_wedge_dual_experiment,
)

from yalgebra.experiments.wedge_with_gp_join import (
    wedge_with_gp_join as wedge_with_gp_join_experiment,
)

from yalgebra.models.simple import WeightedGP


load_dotenv()

app = typer.Typer(pretty_exceptions_show_locals=False)


@app.command()
def generate_default_configs():
    from yalgebra.experiments.config import default, implicit_join, wedge_learnability
    from icecream import ic

    for cfg in [default, implicit_join, wedge_learnability]:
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
def wedge_learnability(config_file: Path):
    print("Running wedge learnability experiment")
    wedge_learnability_experiment(config_file)


@app.command()
def wedge_learnability_1d(config_file: Path):
    print("Running wedge learnability experiment in 1D")
    wedge_learnability_1d_experiment(config_file)


@app.command()
def dual_learnability(config_file: Path):
    print("Running dual learnability experiment")
    dual_learnability_experiment(config_file)


@app.command()
def euclidean_dual_learnability(config_file: Path):
    print("Running euclidean dual learnability experiment")
    euclidean_dual_learnability_experiment(config_file)


@app.command()
def gated_dual_learnability(config_file: Path):
    print("Running gated dual learnability experiment")
    gated_dual_learnability_experiment(config_file)


@app.command()
def euclidean_dual_with_pseudoscalar(config_file: Path):
    print("Running euclidean dual learnability experiment")
    euclidean_dual_learnability_with_pseudoscalar_experiment(config_file)


@app.command()
def join_learnability(config_file: Path):
    print("Running join experiment")
    join_learnability_experiment(config_file)


@app.command()
def join_by_dual_wedge_dual(config_file: Path):
    print("Running join by dual-wedge-dual experiment")
    join_by_dual_wedge_dual_experiment(config_file)


@app.command()
def euclidean_join_by_dual_wedge_dual(config_file: Path):
    print("Running euclidean join by dual-wedge-dual experiment")
    euclidean_join_by_dual_wedge_dual_experiment(config_file)


@app.command()
def explicit_join(config_file: Path):
    print("Running explicit join experiment")
    explicit_join_experiment(config_file)


@app.command()
def wedge_with_gp_join(config_file: Path):
    print("Running wedge with gp and join experiment")
    wedge_with_gp_join_experiment(config_file)


@app.command()
def explicit_join_and_geometric_product(config_file: Path):
    print("Running explicit join and geometric product experiment")
    explicit_join_and_geometric_product_experiment(config_file)


@app.command()
def visualize_wedge_learnability_weights(config_file: Path):
    config = Config.from_file(config_file)
    experiment = load_wedge_learnability_experiment(config)

    model: WeightedGP = cast(WeightedGP, experiment.model)

    model.visualize_weights()


if __name__ == "__main__":
    app()
