import math
from dataclasses import dataclass


@dataclass
class GenerationConfig:
    temperature: float = 1.0

    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None

    repetition_penalty: float = 1.0
    repetition_window: int | None = None

    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0

    sampling: bool = True

    def __post_init__(self):
        for name in ("frequency_penalty", "presence_penalty"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")

        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be > 0")

        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

        if self.min_p is not None and not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")

        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")

        if self.repetition_window is not None and self.repetition_window <= 0:
            raise ValueError("repetition_window must be > 0")
