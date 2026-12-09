"""Committed iterates and final diagnostics have separate identities."""

from dataclasses import dataclass

from .layout import Layout


@dataclass(frozen=True, slots=True)
class FitStep:
    before: float
    after: float
    step_fraction: float
    trials: int
    linear_iterations: int
    linear_status: str


@dataclass(frozen=True, slots=True)
class FitResult:
    layout: Layout
    point: tuple[float, ...]
    residuals: tuple[float, ...]
    objective: float
    gradient_norm: float
    status: str
    steps: tuple[FitStep, ...]
