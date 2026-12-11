"""Exact-value aggregates for weighted fitting decisions.

The public coordinate space stays double precision; every decision that picks
a step, accepts a trial, or decides stationarity is evaluated on the exact
binary values expressed by the reported doubles at a working precision wide
enough to keep all products of one reduction visible.
"""

from dataclasses import dataclass
from decimal import Decimal

ZERO = Decimal(0)
HALF = Decimal(1) / Decimal(2)


@dataclass(frozen=True, slots=True)
class ExactMatrix:
    """A sparse matrix whose entries keep the exact value of the source doubles."""

    rows: int
    columns: int
    storage: tuple[tuple[tuple[int, Decimal], ...], ...]

    @classmethod
    def from_csr(cls, matrix, convert):
        return cls(matrix.rows, matrix.columns,
                   tuple(tuple((column, convert(value)) for column, value in matrix.entries(row))
                         for row in range(matrix.rows)))

    def entries(self, row):
        return self.storage[row]


def _dot(left, right):
    return sum((a * b for a, b in zip(left, right, strict=True)), ZERO)


def _norm_squared(values):
    return _dot(values, values)


def norm(values):
    energy = _norm_squared(values)
    return energy.sqrt() if energy > 0 else ZERO


def objective(residuals, weights):
    """Return ``0.5 * sum(weight * residual ** 2)`` for exact residuals."""
    total = sum((weight * value * value
                 for value, weight in zip(residuals, weights, strict=True)), ZERO)
    return HALF * total


def gradient(matrix, residuals, weights):
    """Return ``J^T W r`` in fit column order."""
    terms = [[] for _ in range(matrix.columns)]
    for row in range(matrix.rows):
        scaled = weights[row] * residuals[row]
        if not scaled:
            continue
        for column, entry in matrix.entries(row):
            terms[column].append(scaled * entry)
    return tuple(sum(group, ZERO) for group in terms)


def normal(matrix, weights, damping, direction):
    """Apply the damped normal operator ``J^T W J + damping`` to a direction."""
    image = []
    for row in range(matrix.rows):
        total = ZERO
        for column, entry in matrix.entries(row):
            total += entry * direction[column]
        image.append(weights[row] * total)
    product = [ZERO] * matrix.columns
    for row in range(matrix.rows):
        scaled = image[row]
        if not scaled:
            continue
        for column, entry in matrix.entries(row):
            product[column] += entry * scaled
    return tuple(value + damping * direction[column]
                 for column, value in enumerate(product))


def conjugate_gradient(operator, rhs, relative_tol, max_iterations):
    """Bounded conjugate gradients on the exact-value normal operator."""
    scale = norm(rhs)
    step = [ZERO] * len(rhs)
    if not scale:
        return tuple(step), 0, 'converged'
    residual = [value / scale for value in rhs]
    direction = list(residual)
    energy = _norm_squared(residual)
    normalized = list(residual)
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
        if norm(residual) <= relative_tol:
            residual = [value - delta
                        for value, delta in zip(normalized, operator(step), strict=True)]
            if norm(residual) <= relative_tol:
                status = 'converged'
                break
            direction = list(residual)
            energy = _norm_squared(residual)
            continue
        updated = _norm_squared(residual)
        if updated == 0:
            status = 'residual_breakdown'
            break
        ratio = updated / energy
        direction = [value + ratio * delta
                     for value, delta in zip(residual, direction, strict=True)]
        energy = updated
    return tuple(value * scale for value in step), count, status
