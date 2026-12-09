"""Failure categories for callers of the numerical library."""


class PrismError(ValueError):
    """Base library error."""


class ModelError(PrismError):
    """An invalid graph, coordinate layout, or numerical argument."""


class BudgetError(PrismError):
    """The requested operation exceeds a logical resource limit."""


class NumericalError(PrismError):
    """A finite result could not be represented during computation."""
