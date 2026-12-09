"""Matrix-free damped normal equations from the sparse Jacobian."""

from .matrix_ops import matvec, rmatvec
from .numbers import finite


def _weighted(values, weights):
    return tuple(finite(value * weight, 'weighted row')
                 for value, weight in zip(values, weights, strict=True))


def gradient(linearization, weights):
    return rmatvec(linearization.jacobian, _weighted(linearization.residuals, weights))


def normal_operator(matrix, weights, damping):
    def apply(direction):
        product = rmatvec(matrix, _weighted(matvec(matrix, direction), weights))
        return tuple(finite(value + damping * coefficient, 'damped product')
                     for value, coefficient in zip(product, direction, strict=True))
    return apply
