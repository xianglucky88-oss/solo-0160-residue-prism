"""Validate one strictly positive weight for each residual."""

from .errors import ModelError
from .numbers import vector


def row_weights(layout, weights):
    count = len(layout.rows)
    if weights is None:
        return (1.0,) * count
    validated = vector(weights, count, 'row weights')
    if any(weight <= 0 for weight in validated):
        raise ModelError('row weights must be positive')
    return validated
