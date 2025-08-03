from pathlib import Path

import typer

from .synthetic.o3 import generate_dataset

from .synthetic.wedge import generate_wedge_dataset, generate_wedge_dataset_1d
from .synthetic.dual import generate_dual_dataset, generate_euclidean_dual_dataset
from .synthetic.join import generate_euclidean_join_dataset, generate_join_dataset
from .synthetic.pseudoscalar import generate_pseudoscalar_dataset


app = typer.Typer(pretty_exceptions_show_locals=False)


@app.command()
def generate_o3_data(output_folder: Path = Path("datasets/o3")):
    output_folder.mkdir(exist_ok=True, parents=True)
    generate_dataset(output_folder)


@app.command()
def generate_wedge(output_folder: Path = Path("datasets/wedge")):
    generate_wedge_dataset(output_folder)

@app.command()
def generate_wedge_1d(output_folder: Path = Path("datasets/wedge-1d")):
    generate_wedge_dataset_1d(output_folder)


@app.command()
def generate_dual(output_folder: Path = Path("datasets/dual")):
    generate_dual_dataset(output_folder)


@app.command()
def generate_euclidean_dual(output_folder: Path = Path("datasets/euclidean-dual")):
    generate_euclidean_dual_dataset(output_folder)


@app.command()
def generate_join(output_folder: Path = Path("datasets/join")):
    generate_join_dataset(output_folder)


@app.command()
def generate_euclidean_join(output_folder: Path = Path("datasets/euclidean-join")):
    generate_euclidean_join_dataset(output_folder)


@app.command()
def generate_pseudoscalar(output_folder: Path = Path("datasets/pseudoscalar")):
    generate_pseudoscalar_dataset(output_folder)


if __name__ == "__main__":
    app()
