"""Common finite floating-point and reduction contracts."""

from decimal import (Clamped, Context, Decimal, DivisionByZero, Inexact,
                     InvalidOperation, Overflow, Rounded, Subnormal, Underflow)
from itertools import islice
from math import fsum, isfinite

from .errors import ModelError, NumericalError

# Weighted fitting decisions are made on the exact binary values expressed by
# the reported doubles.  The working precision has to keep every product in a
# reduction visible; a job whose channels span 2**900 therefore needs hundreds
# of significant digits rather than the 53 of a double.
BASE_PRECISION = 60
MAX_PRECISION = 8192
DIGITS_PER_DECADE = 2


def decimal_context(precision):
    """Return a trap-free high-precision context for exact input values."""
    context = Context(prec=precision, Emax=999_999_999, Emin=-999_999_999)
    for signal in (Overflow, Underflow, InvalidOperation, DivisionByZero,
                   Inexact, Rounded, Subnormal, Clamped):
        context.traps[signal] = False
    return context


def decimal_precision(groups):
    """Bound the significant digits needed to keep every exact term visible.

    ``groups`` holds the magnitudes a reduction multiplies together; three
    factors per term (a Jacobian entry, a residual and a weight, or two
    Jacobian entries and a direction) fix the multiplier.  The span is a
    worst case over all values, so the bound is independent of the units a
    station reports its channels in.
    """
    low = high = None
    for group in groups:
        for value in group:
            if not value:
                continue
            exponent = value.adjusted()
            if low is None or exponent < low:
                low = exponent
            if high is None or exponent > high:
                high = exponent
    if low is None:
        return BASE_PRECISION
    return min(MAX_PRECISION,
               max(BASE_PRECISION, BASE_PRECISION + DIGITS_PER_DECADE * 3 * (high - low)))


def decimal_float(value):
    """Round to the nearest double, using the infinities beyond the finite range."""
    return float(value)


def diagnostic(value):
    """Return the double and whether the exact decimal fit inside the finite range."""
    rounded = float(value)
    if not isfinite(rounded):
        return rounded, 'overflow'
    return rounded, 'representable'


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
