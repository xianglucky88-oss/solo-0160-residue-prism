"""Structural rank and a minimum vertex cover as matching evidence."""

from collections import deque
from dataclasses import dataclass

from .incidence import column_incidence
from .matching import maximum_matching


@dataclass(frozen=True, slots=True)
class StructureCertificate:
    rank: int
    matching: tuple[tuple[str, str], ...]
    cover_columns: tuple[str, ...]
    cover_rows: tuple[str, ...]
    deficient_columns: tuple[str, ...]
    neighboring_rows: tuple[str, ...]


def alternating_reach(incidence, col_match, row_match):
    columns = {col for col, row in enumerate(col_match) if row < 0}
    rows = set()
    pending = deque(sorted(columns))
    while pending:
        column = pending.popleft()
        for row in incidence[column]:
            if row == col_match[column] or row in rows:
                continue
            rows.add(row)
            mate = row_match[row]
            if mate >= 0 and mate not in columns:
                columns.add(mate)
                pending.append(mate)
    return columns, rows


def certify_structure(plan):
    column_names, row_names = plan.layout.columns, plan.layout.rows
    incidence = column_incidence(plan.pattern, len(column_names))
    col_match, row_match = maximum_matching(incidence, len(row_names), plan.limits.max_matching_edges)
    columns, rows = alternating_reach(incidence, col_match, row_match)
    pairs = tuple((column_names[col], row_names[row]) for col, row in enumerate(col_match) if row >= 0)
    cover_columns = tuple(name for col, name in enumerate(column_names) if col not in columns)
    cover_rows = tuple(name for row, name in enumerate(row_names) if row in rows)
    deficient = tuple(name for col, name in enumerate(column_names) if col in columns)
    return StructureCertificate(len(pairs), pairs, cover_columns, cover_rows, deficient, cover_rows)
