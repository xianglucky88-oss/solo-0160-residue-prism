"""Validation of solve and descent parameters."""

from dataclasses import dataclass

from .errors import ModelError
from .numbers import scalar


@dataclass(frozen=True, slots=True)
class FitOptions:
    damping: float = 1e-3
    gradient_tol: float = 1e-8
    linear_tol: float = 1e-9
    max_steps: int = 25
    max_linear_steps: int = 60
    max_trials: int = 12
    armijo: float = 1e-4

    def __post_init__(self):
        for field in ('max_steps', 'max_linear_steps', 'max_trials'):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ModelError(f'{field} must be a positive integer')
        for field in ('damping', 'gradient_tol', 'linear_tol', 'armijo'):
            value = scalar(getattr(self, field), field)
            if value <= 0 or (field in ('linear_tol', 'armijo') and value >= 1):
                raise ModelError(f'{field} outside supported range')
            object.__setattr__(self, field, value)
