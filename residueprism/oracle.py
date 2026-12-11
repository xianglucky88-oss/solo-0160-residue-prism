"""Exact rational oracle for the weighted fitting contract.

Reproduces the documented fit loop with ``fractions.Fraction`` arithmetic on
the exact binary values of the doubles, independently of the production
decimal path.  Only used by bundled checks on small problems.
"""

from decimal import Decimal, localcontext
from fractions import Fraction

from .differentiate import linearize, residuals
from .errors import NumericalError
from .fit_options import FitOptions
from .fit_result import FitResult, FitStep
from .numbers import decimal_context, decimal_float
from .weights import row_weights

ZERO = Fraction(0)


def _dot(left, right):
    return sum((a * b for a, b in zip(left, right, strict=True)), ZERO)


def _root(squared):
    """Round the square root of a non-negative Fraction to a Decimal."""
    if not squared:
        return Decimal(0)
    with localcontext(decimal_context(60)):
        return (Decimal(squared.numerator) / Decimal(squared.denominator)).sqrt()


def _matrix(jacobian):
    return ([tuple((column, Fraction(value)) for column, value in jacobian.entries(row))
             for row in range(jacobian.rows)], jacobian.columns)


def _objective(values, weights):
    return sum((weight * value * value
                for value, weight in zip(values, weights, strict=True)), ZERO) / 2


def _gradient(rows, values, weights, columns):
    force = [ZERO] * columns
    for index, row in enumerate(rows):
        scaled = weights[index] * values[index]
        if scaled:
            for column, entry in row:
                force[column] += scaled * entry
    return force


def _operator(rows, weights, damping, columns):
    def apply(direction):
        image = [sum((entry * direction[column] for column, entry in row), ZERO)
                 for row in rows]
        product = [ZERO] * columns
        for index, row in enumerate(rows):
            scaled = weights[index] * image[index]
            if scaled:
                for column, entry in row:
                    product[column] += entry * scaled
        return [value + damping * direction[column] for column, value in enumerate(product)]
    return apply


def _conjugate_gradient(operator, rhs, tolerance, max_iterations):
    step = [ZERO] * len(rhs)
    total = _dot(rhs, rhs)
    if not total:
        return step, 0, 'converged'
    bound = tolerance * tolerance * total
    residual = list(rhs)
    direction = list(residual)
    energy = total
    count = 0
    status = 'iteration_limit'
    for index in range(1, max_iterations + 1):
        image = operator(direction)
        curvature = _dot(direction, image)
        if curvature <= 0:
            status = 'curvature_breakdown'
            break
        alpha = energy / curvature
        step = [value + alpha * delta for value, delta in zip(step, direction, strict=True)]
        count = index
        residual = [value - alpha * delta for value, delta in zip(residual, image, strict=True)]
        if _dot(residual, residual) <= bound:
            residual = [value - delta for value, delta in zip(rhs, operator(step), strict=True)]
            if _dot(residual, residual) <= bound:
                status = 'converged'
                break
            direction = list(residual)
            energy = _dot(residual, residual)
            continue
        updated = _dot(residual, residual)
        if updated == 0:
            status = 'residual_breakdown'
            break
        ratio = updated / energy
        direction = [value + ratio * delta
                     for value, delta in zip(residual, direction, strict=True)]
        energy = updated
    return step, count, status


def fit_exact(plan, point, *, weights=None, options=FitOptions()):
    """Run the documented fit loop with rational decision arithmetic."""
    weights = tuple(Fraction(weight) for weight in row_weights(plan.layout, weights))
    point = tuple(float(value) for value in point)
    tolerance = Fraction(options.gradient_tol)
    damping = Fraction(options.damping)
    linear_tolerance = Fraction(options.linear_tol)
    armijo = Fraction(options.armijo)
    steps = []
    value = ZERO
    gradient_norm = Decimal(0)
    residuals_now = ()
    status = 'iteration_limit'
    for iteration in range(options.max_steps + 1):
        current = linearize(plan, point)
        residuals_now = current.residuals
        values = tuple(Fraction(value) for value in residuals_now)
        rows, columns = _matrix(current.jacobian)
        value = _objective(values, weights)
        force = _gradient(rows, values, weights, columns)
        gradient_norm = _root(_dot(force, force))
        if _dot(force, force) <= tolerance * tolerance:
            status = 'stationary'
            break
        if iteration == options.max_steps:
            status = 'iteration_limit'
            break
        step, linear_iterations, linear_status = _conjugate_gradient(
            _operator(rows, weights, damping, columns),
            [-component for component in force], linear_tolerance, options.max_linear_steps)
        slope = _dot(force, step)
        if slope >= 0:
            status = 'no_descent_direction'
            break
        fraction = Fraction(1)
        accepted = None
        for attempt in range(1, options.max_trials + 1):
            trial = list(point)
            for index, delta in zip(plan.layout.movable, step, strict=True):
                trial[index] = decimal_float(Fraction(point[index]) + fraction * delta)
            try:
                trial_values = tuple(Fraction(item) for item in residuals(plan, tuple(trial)))
            except NumericalError:
                pass
            else:
                candidate = _objective(trial_values, weights)
                if candidate < value and candidate <= value + armijo * fraction * slope:
                    accepted = (tuple(trial), candidate, fraction, attempt)
                    break
            fraction /= 2
        if accepted is None:
            status = 'no_accepted_step'
            break
        point, after, fraction, attempt = accepted
        steps.append(FitStep(decimal_float(value), decimal_float(after), float(fraction), attempt,
                             linear_iterations, linear_status))
    return FitResult(plan.layout, point, residuals_now, decimal_float(value),
                     decimal_float(gradient_norm), status, tuple(steps))
