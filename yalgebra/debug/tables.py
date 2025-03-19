from typing import Any

from rich.table import Table
from rich.console import Console

import numpy as np


def print_multiplication_table(
    title: str,
    header: list[str],
    first_column: list[str],
    table_data: np.ndarray[tuple[int, int], np.dtype[Any]],
    cell_min_width: int | None = None,
) -> str:
    # Initialize console
    console = Console()

    # Create a table with custom box style for bold outer and row lines
    table = Table(
        title=title,
        box=None,
        header_style="bold blue",
    )

    # Add column headers
    table.add_column(" ", justify="right", style="bold blue")
    for i in header:
        table.add_column(str(i), justify="right", min_width=cell_min_width)

    # Add rows
    for head, row in zip(first_column, table_data):
        row_data = list(map(str, row))
        table.add_row(str(head), *row_data)

    with console.capture() as capture:
        # Print the table
        console.print(table)

    return capture.get()


if __name__ == "__main__":
    mt = print_multiplication_table(
        title="Multiplication Table",
        header=list(map(str, range(1, 11))),
        first_column=list(map(str, range(1, 11))),
        table_data=np.array([[i * j for i in range(1, 11)] for j in range(1, 11)]),
    )
    print(mt)
