"""Decode each directional response directly into CSR coordinates."""

from .csr import CSR
from .tangents import sweep


def recover(plan, primal):
    offsets = [0]
    columns = []
    destinations = [[] for _ in range(plan.coloring.width)]
    for slot, row in zip(plan.program.output_slots, plan.pattern, strict=True):
        for column in row:
            destinations[plan.coloring.colors[column]].append((len(columns), slot))
            columns.append(column)
        offsets.append(len(columns))
    values = [0.0] * len(columns)
    for color, entries in enumerate(destinations):
        tangent = sweep(plan, primal, color)
        for index, slot in entries:
            values[index] = tangent.get(slot, 0.0)
    return CSR(len(plan.pattern), len(plan.layout.columns), tuple(offsets), tuple(columns), tuple(values))
