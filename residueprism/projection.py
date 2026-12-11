"""Apply a derivative-space step without moving frozen inputs."""

from decimal import Decimal

from .numbers import decimal_float, finite


def apply_step(layout, point, step, fraction):
    """Move only movable coordinates; every stored coordinate stays a double.

    Callers run this inside the job's decimal context so that the coordinate
    sum keeps the precision the decision arithmetic needs.
    """
    values = list(point)
    scale = Decimal(fraction)
    for index, delta in zip(layout.movable, step, strict=True):
        values[index] = finite(decimal_float(Decimal(point[index]) + scale * delta),
                               'trial coordinate')
    return tuple(values)
