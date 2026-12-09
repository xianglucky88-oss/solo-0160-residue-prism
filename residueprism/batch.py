"""Bound the accumulated output of reusing one plan across a batch."""

from .budget import require_limit
from .differentiate import linearize
from .errors import ModelError, NumericalError
from .numbers import vector


def linearize_batch(plan, points):
    # Charging at least one cell bounds result handles even for an empty row set.
    per_sample = max(1, len(plan.layout.inputs) + len(plan.layout.rows) + plan.structural_entries)
    prepared = []
    for index, point in enumerate(points):
        require_limit('batch cells', (index + 1) * per_sample, plan.limits.max_batch_cells)
        prepared.append(vector(point, len(plan.layout.inputs), f'point {index}'))
    output = []
    for index, point in enumerate(prepared):
        try:
            output.append(linearize(plan, point))
        except (NumericalError, ModelError) as exc:
            raise type(exc)(f'point {index}: {exc}') from exc
    return tuple(output)
