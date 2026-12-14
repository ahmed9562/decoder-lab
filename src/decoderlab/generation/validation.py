"""Validation helpers shared by generation configs and components."""

import math


def require_finite_number(value: object, name: str) -> None:
    if type(value) is int:
        return
    if type(value) is float and math.isfinite(value):
        return
    raise ValueError(f"{name} must be a finite number")


def require_positive_integer(value: object, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
