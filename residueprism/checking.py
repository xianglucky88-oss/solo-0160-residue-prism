"""Independent coordinate difference check including unstored entries."""

from dataclasses import dataclass

from .budget import require_limit
from .differentiate import linearize, residuals
from .errors import ModelError, NumericalError
from .numbers import finite, scalar, vector


@dataclass(frozen=True, slots=True)
class DerivativeCheck:
    max_abs_error: float
    worst: tuple[str, str] | None
    compared_entries: int


def check_derivatives(plan, point, *, relative_step=1e-5, max_cells=10_000):
    """Compare sparse linearization to central differences of primal residuals."""
    step = scalar(relative_step, 'relative difference step')
    if not 0 < step < 1 or type(max_cells) is not int or max_cells < 0:
        raise ModelError('invalid derivative check controls')
    validated = vector(point, len(plan.layout.inputs), 'point')
    count = len(plan.layout.rows) * len(plan.layout.columns)
    require_limit('dense comparison cells', count, max_cells)
    if not count:
        return DerivativeCheck(0.0, None, 0)
    linear = linearize(plan, validated)
    analytic = tuple(dict(linear.jacobian.entries(row)) for row in range(linear.jacobian.rows))
    max_error = 0.0
    worst = None
    for col, index in enumerate(plan.layout.movable):
        value = validated[index]
        delta = step * max(1.0, abs(value))
        positive, negative = list(validated), list(validated)
        positive[index] = finite(value + delta, 'positive perturbation')
        negative[index] = finite(value - delta, 'negative perturbation')
        separation = finite(positive[index] - negative[index], 'perturbation separation')
        if separation <= 0.0:
            raise NumericalError('perturbations collapsed to the same coordinate')
        ahead, behind = residuals(plan, positive), residuals(plan, negative)
        for row, (upper, lower) in enumerate(zip(ahead, behind, strict=True)):
            estimated = finite((upper - lower) / separation, 'finite difference')
            error = finite(abs(analytic[row].get(col, 0.0) - estimated), 'comparison error')
            if error > max_error:
                max_error = error
                worst = plan.layout.rows[row], plan.layout.columns[col]
    return DerivativeCheck(max_error, worst, count)
