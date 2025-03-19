from yalgebra.dataclasses import nn_dataclass, field
from datetime import datetime


@nn_dataclass
class Progress:
    current_epoch: int = 0
    global_step: int = 0
    start_time: datetime = field(factory=lambda: datetime.now())

    def count_epochs(self):
        while True:
            yield self.current_epoch
            self.current_epoch += 1

    def count_steps(self):
        while True:
            yield self.global_step
            self.global_step += 1


if __name__ == "__main__":
    from icecream import ic

    p = Progress()

    for i, step in zip(range(10), p.count_steps()):
        _ = ic(i, step)
        _ = ic(p)

    for i, step in zip(range(10), p.count_steps()):
        _ = ic(i, step)
        _ = ic(p)
