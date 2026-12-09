"""Fit positive-weight residuals by safeguarded damped Gauss–Newton."""

from .cg import conjugate_gradient, norm
from .differentiate import linearize
from .fit_options import FitOptions
from .fit_result import FitResult, FitStep
from .line_search import backtrack
from .normal import gradient, normal_operator
from .numbers import dot, vector
from .objective import objective
from .weights import row_weights


def fit(plan, point, *, weights=None, options=FitOptions()):
    """Keep frozen input coordinates unchanged across accepted and rejected steps."""
    weights = row_weights(plan.layout, weights)
    point = vector(point, len(plan.layout.inputs), 'initial point')
    steps = []
    for iteration in range(options.max_steps + 1):
        current = linearize(plan, point)
        value = objective(current.residuals, weights)
        force = gradient(current, weights)
        gradient_norm = norm(force)
        if gradient_norm <= options.gradient_tol:
            status = 'stationary'
            break
        if iteration == options.max_steps:
            status = 'iteration_limit'
            break
        operator = normal_operator(current.jacobian, weights, options.damping)
        linear = conjugate_gradient(operator, tuple(-component for component in force),
                                    options.linear_tol, options.max_linear_steps)
        slope = dot(force, linear.step)
        if slope >= 0.0:
            status = 'no_descent_direction'
            break
        trial = backtrack(plan, point, linear.step, weights, value, slope, options)
        if trial is None:
            status = 'no_accepted_step'
            break
        steps.append(FitStep(value, trial.objective_value, trial.fraction,
                             trial.attempts, linear.iterations, linear.status))
        point = trial.point
    return FitResult(plan.layout, point, current.residuals, value, gradient_norm, status, tuple(steps))
