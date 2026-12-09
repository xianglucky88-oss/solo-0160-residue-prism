"""Apply a derivative-space step without moving frozen inputs."""

from .numbers import finite


def apply_step(layout, point, step, fraction):
    values = list(point)
    for index, delta in zip(layout.movable, step, strict=True):
        values[index] = finite(point[index] + fraction * delta, 'trial coordinate')
    return tuple(values)
