"""Training-loss plateau policy for the SP stage."""

import math
from dataclasses import asdict, dataclass, field
from statistics import mean


@dataclass
class Plateau:
    """Only completed training epochs affect decay and convergence."""

    recent: list = field(default_factory=list)
    reference: float = None
    stale: int = 0
    factor: float = 1.0

    def observe(self, loss):
        if not math.isfinite(loss):
            raise FloatingPointError("Non-finite epoch mean")
        self.recent = (self.recent + [loss])[-10:]
        if len(self.recent) < 5:
            return False
        value = mean(self.recent[-5:])
        if self.reference is None or value < self.reference * 0.995:
            self.reference = value
            self.stale = 0
        else:
            self.stale += 1
        if self.factor > 0.125 and self.stale >= 8:
            self.factor *= 0.5
            self.stale = 0
        if self.factor == 0.125 and self.stale >= 12:
            previous = mean(self.recent[:5])
            return abs(value - previous) <= 0.01 * previous
        return False


def inspect(controller):
    prev = mean(controller.recent[:5]) if len(controller.recent) == 10 else None
    recent = mean(controller.recent[-5:]) if len(controller.recent) >= 5 else None
    return dict(
        **asdict(controller),
        loss5=recent,
        previous5=prev,
        difference=abs(recent - prev) / prev if prev else None,
    )
