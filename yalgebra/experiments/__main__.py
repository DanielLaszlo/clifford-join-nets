from dotenv import load_dotenv

import typer

from .pseudoscalar_learnability import pseudoscalar_learnability
from .wedge_learnability import wedge_learnability

app = typer.Typer(pretty_exceptions_show_locals=False)

app.command()(wedge_learnability)
app.command()(pseudoscalar_learnability)

if __name__ == "__main__":
    load_dotenv()
    app()
