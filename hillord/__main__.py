from pathlib import Path
from typing import Optional


import typer
from loguru import logger

from .data.synthetic.o3 import generate_dataset

app = typer.Typer()


@app.command()
def generate_o3_data(output_folder: Path = Path("datasets/o3")):
    output_folder.mkdir(exist_ok=True, parents=True)
    generate_dataset(output_folder)


@app.command()
def run_experiment():
    print("World")


if __name__ == "__main__":
    app()
