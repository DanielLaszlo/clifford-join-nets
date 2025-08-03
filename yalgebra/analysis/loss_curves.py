from pathlib import Path

import numpy as np
import torch

import matplotlib.pyplot as plt

def load_loss(checkpoint_path: Path):
    """
    Load loss data from a checkpoint file.
    
    Args:
        checkpoint_path (Path): Path to the checkpoint file.
        
    Returns:
        dict: Dictionary containing training and validation loss.
    """
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    state_dict['running_metrics']
    return state_dict["loss"]


# Example data
epochs = np.arange(1, 101)
train_loss = np.exp(-epochs / 20) + 0.05 * np.random.randn(len(epochs))
val_loss = np.exp(-epochs / 18) + 0.1 * np.random.randn(len(epochs))

# Plot
plt.figure(figsize=(6, 4))
plt.plot(epochs, train_loss, label="Train Loss", linewidth=2)
plt.plot(epochs, val_loss, label="Validation Loss", linewidth=2, linestyle="--")

# Style
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Experiments")
plt.legend()
plt.grid(True, linestyle="--", linewidth=0.5)
plt.tight_layout()
plt.savefig("loss_curve.pdf")  # Save as vector graphic for thesis
plt.show()
