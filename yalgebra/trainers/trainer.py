from dataclasses import dataclass


@dataclass
class Trainer:
    data: DatasetLoader  # pyright: ignore[reportMissingTypeArgument]
    model: nn.Module
    optimizer: Optimizer

    def __post_init__(self):
        logger.info("Model Summary:", self.model)
        logger.info(f"Total parameters: {human_format(count_parameters(self.model))}")

    def train_step(self, batch: tuple[Tensor, Tensor], logging_enabled: bool):
        self.model = self.model.train()
        x, y = batch
        loss: Loss = self.model(x, y)

        self.optimizer.zero_grad(set_to_none=True)
        loss.loss.backward()  # pyright: ignore[reportUnusedCallResult]
        self.optimizer.step()

        if isnan(loss.loss):
            raise ValueError("Loss is NaN")

        if logging_enabled:
            logger.info(f"[Trainer] training loss: {loss.loss:.4f}")

    def fit(self):

        pass

    max_steps: int
    val_check_interval: int

def human_format(num: float) -> str:
    if num == 0:
        return "0"
    suffixes = ["", "K", "M", "B", "T"]
    magnitude = min(int(math.log(num, 1000)), len(suffixes) - 1)
    scaled_num: float = num / 1000**magnitude
    return f"{scaled_num:.3g}{suffixes[magnitude]}"


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
