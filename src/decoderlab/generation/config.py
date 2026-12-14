from dataclasses import dataclass

from .validation import require_finite_number, require_positive_integer


@dataclass(frozen=True)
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
        for name in (
            "temperature",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
        ):
            require_finite_number(getattr(self, name), name)

        for name in ("top_p", "min_p"):
            value = getattr(self, name)
            if value is not None:
                require_finite_number(value, name)

        if type(self.sampling) is not bool:
            raise ValueError("sampling must be a boolean")

        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")

        if self.top_k is not None:
            require_positive_integer(self.top_k, "top_k")

        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

        if self.min_p is not None and not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")

        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")

        if self.repetition_window is not None:
            require_positive_integer(self.repetition_window, "repetition_window")
