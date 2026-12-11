"""Exact rational polynomials and certified interval checks.

Candidate step lengths and the residual polynomials along a fixed direction
are treated as exact rationals.  ``within_limit`` decides whether the
absolute value of such a polynomial stays inside a rational bound on a
closed interval.  The decision is exact: it examines every root-free region
of the interval instead of sampling, so a polynomial that only touches its
bound at an interior point is accepted and a polynomial that only exceeds
its bound between two safe endpoints is rejected.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from .errors import ModelError

MAX_DEGREE = 4


def rational(value, label):
    """Convert one finite real value to an exact :class:`~fractions.Fraction`."""
    if isinstance(value, bool):
        raise ModelError(f'{label} must be a finite rational number')
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not isfinite(value):
            raise ModelError(f'{label} must be a finite rational number')
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise ModelError(f'{label} must be a finite rational number') from exc
    raise ModelError(f'{label} must be a finite rational number')


def rational_vector(values, size, label):
    try:
        items = tuple(values)
    except TypeError as exc:
        raise ModelError(f'{label} must be an iterable of numbers') from exc
    if len(items) != size:
        raise ModelError(f'{label} must have {size} entries')
    return tuple(rational(value, label) for value in items)


@dataclass(frozen=True, slots=True)
class Polynomial:
    """A polynomial ``c[0] + c[1] t + ...`` over the rationals."""

    coefficients: tuple[Fraction, ...]

    def __post_init__(self):
        try:
            coefficients = tuple(rational(value, 'polynomial coefficient')
                                 for value in self.coefficients)
        except TypeError as exc:
            raise ModelError('polynomial coefficients must be iterable') from exc
        while len(coefficients) > 1 and coefficients[-1] == 0:
            coefficients = coefficients[:-1]
        if not coefficients:
            coefficients = (Fraction(0),)
        object.__setattr__(self, 'coefficients', coefficients)

    @classmethod
    def constant(cls, value):
        return cls((rational(value, 'polynomial constant'),))

    @classmethod
    def line(cls, constant, slope):
        return cls((rational(constant, 'polynomial constant'),
                    rational(slope, 'polynomial slope')))

    @property
    def degree(self):
        if len(self.coefficients) == 1 and self.coefficients[0] == 0:
            return -1
        return len(self.coefficients) - 1

    def __call__(self, value):
        point = rational(value, 'polynomial argument')
        total = Fraction(0)
        for coefficient in reversed(self.coefficients):
            total = total * point + coefficient
        return total

    def _promote(self, other):
        if isinstance(other, Polynomial):
            return other
        return Polynomial.constant(other)

    def __add__(self, other):
        other = self._promote(other)
        size = max(len(self.coefficients), len(other.coefficients))
        return Polynomial(tuple(
            (self.coefficients[index] if index < len(self.coefficients) else Fraction(0))
            + (other.coefficients[index] if index < len(other.coefficients) else Fraction(0))
            for index in range(size)))

    __radd__ = __add__

    def __neg__(self):
        return Polynomial(tuple(-value for value in self.coefficients))

    def __sub__(self, other):
        return self + (-self._promote(other))

    def __rsub__(self, other):
        return self._promote(other) + (-self)

    def __mul__(self, other):
        other = self._promote(other)
        result = [Fraction(0)] * (len(self.coefficients) + len(other.coefficients) - 1)
        for left, first in enumerate(self.coefficients):
            if first == 0:
                continue
            for right, second in enumerate(other.coefficients):
                result[left + right] += first * second
        return Polynomial(tuple(result))

    __rmul__ = __mul__

    def scale(self, factor):
        factor = rational(factor, 'polynomial scale')
        return Polynomial(tuple(value * factor for value in self.coefficients))

    def derivative(self):
        if self.degree <= 0:
            return Polynomial((Fraction(0),))
        return Polynomial(tuple(index * self.coefficients[index]
                                for index in range(1, len(self.coefficients))))

    def is_zero(self):
        return self.degree < 0


def _divmod(dividend, divisor):
    if divisor.is_zero():
        raise ZeroDivisionError('polynomial division by zero')
    remainder = list(dividend.coefficients)
    divisor_degree = divisor.degree
    divisor_lead = divisor.coefficients[-1]
    quotient = [Fraction(0)] * max(0, dividend.degree - divisor_degree + 1)
    while len(remainder) - 1 >= divisor_degree:
        if remainder[-1] == 0:
            remainder.pop()
            continue
        shift = len(remainder) - 1 - divisor_degree
        factor = remainder[-1] / divisor_lead
        quotient[shift] = factor
        for index in range(divisor_degree + 1):
            remainder[shift + index] -= factor * divisor.coefficients[index]
        while len(remainder) > 1 and remainder[-1] == 0:
            remainder.pop()
    return Polynomial(tuple(quotient)), Polynomial(tuple(remainder))


def _gcd(left, right):
    left = Polynomial(left.coefficients)
    right = Polynomial(right.coefficients)
    while not right.is_zero():
        _, remainder = _divmod(left, right)
        left, right = right, remainder
    if left.is_zero():
        return left
    return left.scale(1 / left.coefficients[-1])


def _squarefree(poly):
    if poly.degree <= 0:
        return Polynomial(poly.coefficients)
    common = _gcd(poly, poly.derivative())
    if common.degree <= 0:
        return poly
    quotient, remainder = _divmod(poly, common)
    if not remainder.is_zero():
        raise ModelError('internal squarefree decomposition failure')
    return quotient


def _sturm_sequence(poly):
    sequence = [poly, poly.derivative()]
    while sequence[-1].degree > 0:
        _, remainder = _divmod(sequence[-2], sequence[-1])
        if remainder.is_zero():
            break
        sequence.append(-remainder)
    return sequence


def _variations(sequence, point):
    signs = []
    for poly in sequence:
        value = poly(point)
        if value != 0:
            signs.append(1 if value > 0 else -1)
    return sum(1 for first, second in zip(signs, signs[1:]) if first != second)


def _divide_linear(poly, root):
    """Divide by ``(t - root)``; ``root`` must be an exact root of ``poly``."""
    coefficients = list(poly.coefficients)
    quotient = [Fraction(0)] * (len(coefficients) - 1)
    carry = Fraction(0)
    for index in range(len(coefficients) - 1, 0, -1):
        carry = coefficients[index] + carry * root
        quotient[index - 1] = carry
    return Polynomial(tuple(quotient))


def _endpoint_free(poly, left, right):
    """Remove the exact factors ``(t-left)`` and ``(t-right)`` from ``poly``.

    Sturm's variation count applies directly only when the polynomial is
    nonzero at both endpoints; removing squarefree endpoint factors leaves
    the open-interval root count unchanged.
    """
    poly = _squarefree(poly)
    while poly.degree > 0 and poly(left) == 0:
        poly = _divide_linear(poly, left)
    while poly.degree > 0 and poly(right) == 0:
        poly = _divide_linear(poly, right)
    return poly


def count_roots_open(poly, left, right):
    """Number of distinct real roots strictly inside ``(left, right)``."""
    left = rational(left, 'interval start')
    right = rational(right, 'interval end')
    if left >= right or poly.is_zero():
        return 0
    reduced = _endpoint_free(poly, left, right)
    if reduced.degree <= 0:
        return 0
    sequence = _sturm_sequence(reduced)
    return _variations(sequence, left) - _variations(sequence, right)


def _root_zones(poly, left, right):
    """Disjoint rational intervals each holding exactly one root of ``(left, right)``.

    A rational root is returned as a degenerate interval ``(root, root)``.
    Bisection alternates the split point between the midpoint and the
    trisection points, because repeated rational roots often sit exactly on
    a midpoint and a corpus can then be split with no root in one side.
    """
    total = count_roots_open(poly, left, right)
    if not total:
        return ()
    zones = []
    pending = [(left, right, total)]
    depth = 0
    while pending:
        low, high, found = pending.pop()
        depth += 1
        if depth > 65536:
            raise ModelError('root separation did not terminate')
        if found <= 0:
            continue
        if found == 1:
            zones.append((low, high))
            continue
        span = high - low
        middle = low + span / (2 if depth % 2 else 3)
        if poly(middle) == 0:
            zones.append((middle, middle))
            lower = count_roots_open(poly, low, middle)
            upper = count_roots_open(poly, middle, high)
            found -= 1
            if lower + upper != found:
                raise ModelError('internal root separation failure')
            if lower:
                pending.append((low, middle, lower))
            if upper:
                pending.append((middle, high, upper))
            continue
        lower = count_roots_open(poly, low, middle)
        upper = count_roots_open(poly, middle, high)
        if lower + upper != found:
            raise ModelError('internal root separation failure')
        if lower:
            pending.append((low, middle, lower))
        if upper:
            pending.append((middle, high, upper))
    return tuple(sorted(zones))


def _critical_sign(poly, low, high):
    """Sign of ``poly`` at a critical point shown to lie inside ``(low, high)``.

    ``low`` and ``high`` bracket exactly one root of the derivative.  If the
    polynomial shares that root, its critical value is exactly zero.
    Otherwise the bracket is refined until the polynomial has no root in its
    open interior, where its sign is constant and equals the critical value's
    sign.
    """
    if low == high:
        value = poly(low)
        return 0 if value == 0 else (1 if value > 0 else -1)
    derivative = poly.derivative()
    common = _gcd(poly, derivative)
    if not common.is_zero() and _root_in_closed(common, low, high):
        return 0
    for _ in range(20_000):
        if count_roots_open(poly, low, high) == 0:
            value = poly(low + (high - low) / 2)
            return 1 if value > 0 else -1
        middle = low + (high - low) / 2
        if derivative(middle) == 0:
            value = poly(middle)
            return 0 if value == 0 else (1 if value > 0 else -1)
        lower = count_roots_open(derivative, low, middle)
        upper = count_roots_open(derivative, middle, high)
        if lower == 1:
            high = middle
        elif upper == 1:
            low = middle
        else:
            raise ModelError('internal critical point refinement failure')
    raise ModelError('critical point refinement did not terminate')


def positive_somewhere(poly, left, right):
    """Whether ``poly`` is strictly positive at some point of ``[left, right]``.

    A continuous polynomial attains its maximum on a closed interval either
    at an endpoint or at a critical point, so testing those points exactly
    decides whether any positive value occurs.  This is what makes a bound
    touching only at an interior peak accepted and one exceeded only between
    two safe endpoints rejected.
    """
    left = rational(left, 'interval start')
    right = rational(right, 'interval end')
    if left > right:
        raise ModelError('interval start must not exceed its end')
    if poly(left) > 0 or poly(right) > 0:
        return True
    if left == right or poly.degree <= 0:
        return False
    derivative = poly.derivative()
    if derivative.is_zero():
        return False
    return any(_critical_sign(poly, low, high) > 0
               for low, high in _root_zones(derivative, left, right))


def _root_in_closed(poly, left, right):
    if poly(left) == 0 or poly(right) == 0:
        return True
    return bool(count_roots_open(poly, left, right))


def touches_limit(poly, limit, left, right):
    """Whether ``abs(poly)`` equals ``limit`` at some point of ``[left, right]``."""
    limit = rational(limit, 'channel limit')
    if limit < 0:
        raise ModelError('channel limit must be non-negative')
    return (_root_in_closed(poly - limit, left, right)
            or _root_in_closed(poly + limit, left, right))


def within_limit(poly, limit, left, right):
    """Certify ``abs(poly(t)) <= limit`` on the closed rational interval.

    Touching the bound, including at an interior maximum, is accepted.
    """
    limit = rational(limit, 'channel limit')
    if limit < 0:
        raise ModelError('channel limit must be non-negative')
    left = rational(left, 'interval start')
    right = rational(right, 'interval end')
    if left > right:
        raise ModelError('interval start must not exceed its end')
    return (not positive_somewhere(poly - limit, left, right)
            and not positive_somewhere(-poly - limit, left, right))
