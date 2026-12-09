"""Common finite floating-point and reduction contracts."""

from itertools import islice
from math import fsum, isfinite

from .errors import ModelError, NumericalError


def scalar(value, label):
    try:
        result = float(value) if type(value) in (int, float) else float('nan')
    except OverflowError:
        result = float('nan')
    if not isfinite(result):
        raise ModelError(f'{label} must be a finite number')
    return result


def vector(values, size, label):
    try:
        result = tuple(scalar(value, label) for value in islice(values, size + 1))
    except TypeError as exc:
        raise ModelError(f'{label} must be an iterable of numbers') from exc
    if len(result) != size:
        raise ModelError(f'{label} must have {size} entries')
    return result


def finite(result, label):
    if not isfinite(result):
        raise NumericalError(f'{label} is non-finite')
    return result


def stable_sum(values, label):
    try:
        return finite(fsum(values), label)
    except (OverflowError, ValueError) as exc:
        raise NumericalError(f'{label} is non-finite') from exc


def dot(left, right):
    return stable_sum((a * b for a, b in zip(left, right, strict=True)), 'inner product')
