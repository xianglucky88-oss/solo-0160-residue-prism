"""Logical work and output limits independent of Python object sizes."""

from dataclasses import dataclass, fields

from .errors import BudgetError, ModelError


@dataclass(frozen=True, slots=True)
class Limits:
    max_nodes: int = 20_000
    max_columns: int = 4_096
    max_slots: int = 120_000
    max_incidence_work: int = 2_000_000
    max_matching_edges: int = 2_000_000
    max_updates: int = 800_000
    max_batch_cells: int = 250_000
    max_step_cells: int = 250_000

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 0:
                raise ModelError(f'{field.name} must be a non-negative integer')


def require_limit(label, required, limit):
    if required > limit:
        raise BudgetError(f'{label} requires {required}, limit is {limit}')
