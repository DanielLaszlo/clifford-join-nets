from pathlib import Path

import typer

from .synthetic.wedge import generate_wedge_dataset
from .synthetic.join import generate_join_dataset

app = typer.Typer(pretty_exceptions_show_locals=False)


@app.command()
def generate_wedge(output_folder: Path = Path("datasets/wedge")):
    generate_wedge_dataset(output_folder)


@app.command()
def generate_join(output_folder: Path = Path("datasets/join")):
    generate_join_dataset(output_folder)


if __name__ == "__main__":
    app()
