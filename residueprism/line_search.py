"""Try scheduled trial points and accept only sufficient decrease."""

from dataclasses import dataclass

from .differentiate import residuals
from .errors import NumericalError
from .objective import objective
from .projection import apply_step


@dataclass(frozen=True, slots=True)
class TrialStep:
    point: tuple[float, ...]
    objective_value: float
    fraction: float
    attempts: int


def backtrack(plan, point, step, weights, base, slope, options):
    fraction = 1.0
    for attempt in range(1, options.max_trials + 1):
        try:
            trial = apply_step(plan.layout, point, step, fraction)
            value = objective(residuals(plan, trial), weights)
        except NumericalError:
            fraction *= 0.5
            continue
        if value < base and value <= base + (options.armijo * fraction) * slope:
            return TrialStep(trial, value, fraction, attempt)
        fraction *= 0.5
        if fraction == 0.0:
            break
    return None
