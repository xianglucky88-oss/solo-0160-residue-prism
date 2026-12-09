"""Evaluate or linearize a point with one bound layout."""

from dataclasses import dataclass

from .csr import CSR
from .layout import Layout
from .numbers import vector
from .primals import execute, residual_values
from .recover import recover


@dataclass(frozen=True, slots=True)
class Linearization:
    layout: Layout
    residuals: tuple[float, ...]
    jacobian: CSR


def residuals(plan, point):
    validated = vector(point, len(plan.layout.inputs), 'point')
    return residual_values(plan.program, execute(plan.program, validated))


def linearize(plan, point):
    validated = vector(point, len(plan.layout.inputs), 'point')
    primal = execute(plan.program, validated)
    return Linearization(plan.layout, residual_values(plan.program, primal), recover(plan, primal))
