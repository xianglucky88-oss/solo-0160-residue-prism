"""Numerical objective in the declared residual coordinate space."""

from math import sqrt

from .numbers import stable_sum


def objective(values, weights):
    def terms():
        for residual, weight in zip(values, weights, strict=True):
            scaled = sqrt(weight) * residual
            yield (0.5 * scaled) * scaled
    return stable_sum(terms(), 'weighted objective')
