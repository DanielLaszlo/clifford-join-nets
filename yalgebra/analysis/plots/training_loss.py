import os

from dataclasses import dataclass
from comet_ml import API
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

# Set style for publication-quality plots
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


@dataclass
class Experiment:
    key: str
    name: str
    train_loss: pd.DataFrame
    val_loss: pd.DataFrame


class CometLossPlotter:
    def __init__(self):
        api_key = os.getenv("COMET_API_KEY")
        self.project_name: str = "experiments"
        self.workspace: str = "yalgebra"
        self.api: API = API(api_key=api_key)

    def fetch_experiment_data(self, experiment_key: str) -> Experiment | None:
        """
        Fetch training and validation loss data from a Comet experiment

        Args:
            workspace: Comet workspace name
            project: Comet project name
            experiment_key: Specific experiment key

        Returns:
            Dictionary containing the experiment data
        """
        workspace, project = self.workspace, self.project_name
        experiment = self.api.get_experiment(workspace, project, experiment_key)

        if experiment is None:
            print(f"Error fetching experiment {experiment_key}")
            return

        # Get metrics
        metrics = experiment.get_metrics()

        # Extract loss data
        train_loss = []
        val_loss = []

        for metric in metrics:
            if "train_loss" in metric["metricName"].lower():
                step, value = int(metric["step"]), float(metric["metricValue"])
                train_loss.append(dict(step=step, value=value))
            elif "val_loss" in metric["metricName"].lower():
                step, value = int(metric["step"]), float(metric["metricValue"])
                val_loss.append(dict(step=step, value=value))

        return Experiment(
            experiment_key,
            name=experiment.get_name(),
            train_loss=pd.DataFrame(train_loss).sort_values("step"),
            val_loss=pd.DataFrame(val_loss).sort_values("step"),
        )

    def plot_multiple_experiments(
        self,
        experiments_data: list[Experiment],
        figsize: tuple[int, int] = (12, 8),
        loss_type: str = "both",
        smooth: bool = False,
        smooth_factor: float = 0.1,
    ) -> plt.Figure:
        """
        Plot multiple experiments for comparison

        Args:
            experiments_data: list of experiment data dictionaries
            figsize: Figure size (width, height)
            loss_type: 'train', 'val', or 'both'
            smooth: Whether to apply smoothing
            smooth_factor: Smoothing factor

        Returns:
            matplotlib Figure object
        """
        if loss_type == "both":
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
            axes = [ax1, ax2]
            titles = ["Training Loss Comparison", "Validation Loss Comparison"]
            loss_keys = ["train_loss", "val_loss"]
        else:
            fig, ax = plt.subplots(figsize=figsize)
            axes = [ax]
            titles = [f"{loss_type.capitalize()} Loss Comparison"]
            loss_keys = [f"{loss_type}_loss"]

        colors = plt.cm.tab10(np.linspace(0, 1, len(experiments_data)))

        for i, (ax, title, loss_key) in enumerate(zip(axes, titles, loss_keys)):
            for j, exp_data in enumerate(experiments_data):
                data = getattr(exp_data, loss_key)
                label = exp_data.name

                if smooth:
                    smoothed = self._smooth_curve(data["value"].values, smooth_factor)
                    ax.plot(
                        data["step"],
                        smoothed,
                        label=label,
                        linewidth=2,
                        alpha=0.8,
                        color=colors[j],
                    )
                    ax.plot(
                        data["step"],
                        data["value"],
                        alpha=0.2,
                        linewidth=1,
                        color=colors[j],
                    )
                else:
                    ax.plot(
                        data["step"],
                        data["value"],
                        label=label,
                        linewidth=2,
                        color=colors[j],
                    )

            ax.set_xlabel("Training Step", fontsize=20)
            ax.set_ylabel("Loss", fontsize=20)
            ax.set_yscale("log")
            ax.set_title(title, fontsize=30, fontweight="bold")
            ax.legend(fontsize=16)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def _smooth_curve(self, values: np.ndarray, factor: float = 0.9) -> np.ndarray:
        """Apply exponential smoothing to a curve"""
        smoothed = np.zeros_like(values)
        smoothed[0] = values[0]

        for i in range(1, len(values)):
            smoothed[i] = factor * smoothed[i - 1] + (1 - factor) * values[i]

        return smoothed

    def save_plot(
        self, fig: plt.Figure, filename: str, dpi: int = 300, format: str = "svg"
    ) -> None:
        """
        Save plot in publication quality

        Args:
            fig: matplotlib Figure object
            filename: Output filename (without extension)
            dpi: Resolution for raster formats
            format: File format ('pdf', 'png', 'svg', 'eps')
        """
        fig.savefig(
            f"{filename}.{format}",
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none",
        )
        print(f"Plot saved as {filename}.{format}")


# Example usage
def main():
    """
    Example of how to use the CometLossPlotter
    """
    # Initialize plotter with your API key
    plotter = CometLossPlotter()

    # Example for multiple experiments
    experiment_keys = [
        "9101f5f9ebfa41f6b0f8fe3a1ee0d8cc",
        "1329cdf7121c4f9eb635185edd317cde",
        "aeb29b068ae44547a7ac2221646a5f09",
        "f98cd18e417f489f8bee03d564de9c3a",
    ]
    experiments_data = []

    for key in experiment_keys:
        data = plotter.fetch_experiment_data(key)
        experiments_data.append(data)

    if experiments_data:
        fig = plotter.plot_multiple_experiments(experiments_data, loss_type="train")
        plotter.save_plot(fig, "multiple_experiments_comparison")
        plt.show()


if __name__ == "__main__":
    main()
