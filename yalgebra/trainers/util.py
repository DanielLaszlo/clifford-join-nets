from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Progress:
    current_epoch: int = 0
    global_step: int = 0
    start_time: datetime = field(default_factory=lambda: datetime.now())

    def next_epoch(self):
        self.current_epoch += 1

    def next_step(self):
        self.global_step += 1
