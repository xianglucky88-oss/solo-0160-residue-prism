"""Try scheduled trial points and accept only sufficient decrease."""

from dataclasses import dataclass
from decimal import Decimal, localcontext

from .differentiate import residuals
from .errors import NumericalError
from .numbers import decimal_context, decimal_precision
from .precision import objective
from .projection import apply_step


@dataclass(frozen=True, slots=True)
class TrialStep:
    point: tuple[float, ...]
    objective_value: Decimal
    fraction: float
    attempts: int


def _objective_at(plan, trial, weights, precision):
    with localcontext(decimal_context(precision)):
        return objective(tuple(Decimal(value) for value in residuals(plan, trial)), weights)


def backtrack(plan, point, step, weights, base, slope, options, *, precision):
    """Walk the scheduled fractions and commit the first Armijo-sufficient one.

    A step can move a coordinate far enough that a trial residual leaves the
    magnitude span the current point needed; widen the working precision for
    that trial before deciding, so the comparison still reflects exact values.
    """
    fraction = 1.0
    armijo = Decimal(options.armijo)
    for attempt in range(1, options.max_trials + 1):
        try:
            with localcontext(decimal_context(precision)):
                trial = apply_step(plan.layout, point, step, fraction)
            trial_precision = decimal_precision((tuple(Decimal(value) for value in point),
                                                 tuple(Decimal(value) for value in trial)))
            value = _objective_at(plan, trial, weights, max(precision, trial_precision))
            with localcontext(decimal_context(precision)):
                boundary = base + (armijo * Decimal(fraction)) * slope
        except NumericalError:
            fraction *= 0.5
            continue
        if value < base and value <= boundary:
            return TrialStep(trial, value, fraction, attempt)
        fraction *= 0.5
        if fraction == 0.0:
            break
    return None
