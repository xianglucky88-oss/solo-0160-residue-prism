"""Fit positive-weight residuals by safeguarded damped Gauss–Newton.

Every decision quantity - the objective, gradient, normal operator, conjugate
gradient iteration and the Armijo comparison - is evaluated on the exact
binary values expressed by the reported doubles, in decimal arithmetic whose
working precision covers the full span of the job's channels.  A station that
sends a channel in a coarser or finer unit therefore takes the same decisions
as one that sends it canonically, and a very large invariant offset no longer
hides the decrease of the remaining channels.  Coordinates, residuals and
committed diagnostics remain doubles.
"""

from decimal import Decimal, localcontext

from .differentiate import linearize
from .fit_options import FitOptions
from .fit_result import FitResult, FitStep
from .line_search import backtrack
from .numbers import (decimal_context, decimal_precision, diagnostic, vector)
from .precision import ExactMatrix, conjugate_gradient, gradient, normal, norm, objective
from .weights import row_weights


def _exact(values):
    return tuple(Decimal(value) for value in values)


def job_precision(matrix, residuals, weights):
    """One working precision wide enough for every product in the job."""
    entries = tuple(entry for row in matrix.storage for _, entry in row)
    return decimal_precision((_exact(residuals), _exact(weights), entries))


def fit(plan, point, *, weights=None, options=FitOptions()):
    """Keep frozen input coordinates unchanged across accepted and rejected steps."""
    weights = row_weights(plan.layout, weights)
    point = vector(point, len(plan.layout.inputs), 'initial point')
    steps = []
    value = gradient_norm = Decimal(0)
    residuals_now = ()
    status = 'iteration_limit'
    for iteration in range(options.max_steps + 1):
        current = linearize(plan, point)
        residuals_now = current.residuals
        matrix = ExactMatrix.from_csr(current.jacobian, Decimal)
        precision = job_precision(matrix, residuals_now, weights)
        with localcontext(decimal_context(precision)):
            exact_weights = _exact(weights)
            exact_residuals = _exact(residuals_now)
            value = objective(exact_residuals, exact_weights)
            force = gradient(matrix, exact_residuals, exact_weights)
            gradient_norm = norm(force)
            if gradient_norm <= Decimal(options.gradient_tol):
                status = 'stationary'
                break
            if iteration == options.max_steps:
                status = 'iteration_limit'
                break
            damping = Decimal(options.damping)
            operator = lambda direction: normal(matrix, exact_weights, damping, direction)
            step, linear_iterations, linear_status = conjugate_gradient(
                operator, tuple(-component for component in force),
                Decimal(options.linear_tol), options.max_linear_steps)
            slope = sum((left * right for left, right in zip(force, step, strict=True)),
                        Decimal(0))
        if slope >= 0:
            status = 'no_descent_direction'
            break
        trial = backtrack(plan, point, step, exact_weights, value, slope, options,
                          precision=precision)
        if trial is None:
            status = 'no_accepted_step'
            break
        before, before_status = diagnostic(value)
        after, after_status = diagnostic(trial.objective_value)
        steps.append(FitStep(before, after, trial.fraction, trial.attempts,
                             linear_iterations, linear_status,
                             before_status, after_status))
        point = trial.point
    objective_value, objective_status = diagnostic(value)
    gradient_value, gradient_status = diagnostic(gradient_norm)
    return FitResult(plan.layout, point, residuals_now, objective_value,
                     gradient_value, status, tuple(steps),
                     objective_status, gradient_status)
