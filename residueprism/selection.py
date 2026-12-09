"""Resolve an ordered subset of named coordinates."""

from .errors import ModelError
from .nodes import identifier


def selection(available, requested, label):
    if requested is None:
        return available
    names = tuple(identifier(value) for value in requested)
    allowed = set(available)
    if len(set(names)) != len(names) or any(name not in allowed for name in names):
        raise ModelError(f'{label} must be a distinct subset of {available!r}')
    return names
