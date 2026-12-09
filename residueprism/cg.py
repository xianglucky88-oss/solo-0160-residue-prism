"""Bounded conjugate-gradient iteration on a positive-definite operator."""

from dataclasses import dataclass
from math import hypot

from .numbers import dot, finite


@dataclass(frozen=True, slots=True)
class KrylovResult:
    step: tuple[float, ...]
    iterations: int
    status: str


def norm(vector):
    return finite(hypot(*vector), 'vector norm')


def _add(first, second, scale):
    return tuple(finite(a + scale * b, 'linear iterate') for a, b in zip(first, second, strict=True))


def conjugate_gradient(operator, rhs, relative_tol, max_iterations):
    scale = norm(rhs)
    step = (0.0,) * len(rhs)
    if scale == 0.0:
        return KrylovResult(step, 0, 'converged')
    # Normalize the right hand side before iterating to keep residual dot
    # products representable for both very small and very large gradients.
    residual = tuple(value / scale for value in rhs)
    direction = residual
    energy = dot(residual, residual)
    normalized_rhs = residual
    count = 0
    status = 'iteration_limit'
    for index in range(1, max_iterations + 1):
        image = operator(direction)
        curvature = dot(direction, image)
        if curvature <= 0.0:
            status = 'curvature_breakdown'
            break
        alpha = finite(energy / curvature, 'linear step scale')
        step = _add(step, direction, alpha)
        count = index
        residual = _add(residual, image, -alpha)
        if norm(residual) <= relative_tol:
            residual = _add(normalized_rhs, operator(step), -1.0)
            if norm(residual) <= relative_tol:
                status = 'converged'
                break
            direction = residual
            energy = dot(residual, residual)
            continue
        updated_energy = dot(residual, residual)
        if updated_energy == 0.0:
            status = 'residual_breakdown'
            break
        direction = _add(residual, direction, updated_energy / energy)
        energy = updated_energy
    return KrylovResult(tuple(finite(value * scale, 'linear solution') for value in step), count, status)
