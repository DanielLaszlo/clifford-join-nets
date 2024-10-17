from dataclasses import dataclass


@dataclass
class Trainer:
    max_steps: int
    val_check_interval: int
