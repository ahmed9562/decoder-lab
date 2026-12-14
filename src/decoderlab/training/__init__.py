"""Training subsystem. Import public APIs without eager dependency cycles."""


def run_training(*args, **kwargs):
    from .loop import run_training as implementation

    return implementation(*args, **kwargs)
