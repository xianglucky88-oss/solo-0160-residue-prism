"""Committed iterates and final diagnostics have separate identities."""

from dataclasses import dataclass

from .layout import Layout

#: The exact value fit inside a double and keeps its original units.
REPRESENTABLE = 'representable'
#: The exact value lies beyond the finite double range; the other fields stand.
OVERFLOW = 'overflow'


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """A committed scalar plus whether its exact value fit in the return type."""

    value: float
    status: str

    @property
    def representable(self):
        return self.status == REPRESENTABLE


@dataclass(frozen=True, slots=True)
class FitStep:
    before: float
    after: float
    step_fraction: float
    trials: int
    linear_iterations: int
    linear_status: str
    before_status: str = REPRESENTABLE
    after_status: str = REPRESENTABLE

    def before_diagnostic(self):
        return Diagnostic(self.before, self.before_status)

    def after_diagnostic(self):
        return Diagnostic(self.after, self.after_status)


@dataclass(frozen=True, slots=True)
class FitResult:
    layout: Layout
    point: tuple[float, ...]
    residuals: tuple[float, ...]
    objective: float
    gradient_norm: float
    status: str
    steps: tuple[FitStep, ...]
    objective_status: str = REPRESENTABLE
    gradient_status: str = REPRESENTABLE

    def objective_diagnostic(self):
        return Diagnostic(self.objective, self.objective_status)

    def gradient_diagnostic(self):
        return Diagnostic(self.gradient_norm, self.gradient_status)
