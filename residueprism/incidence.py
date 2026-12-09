"""Build row incidence lists without a quadratic conflict graph."""

from .budget import require_limit


def column_incidence(rows, columns):
    by_column = [[] for _ in range(columns)]
    for row, entries in enumerate(rows):
        for column in entries:
            by_column[column].append(row)
    return tuple(tuple(items) for items in by_column)


def order_for_coloring(rows, by_column, limit):
    work = sum(len(entries) ** 2 for entries in rows)
    require_limit('row conflict incidences', work, limit)
    return sorted((column for column, row_ids in enumerate(by_column) if row_ids),
                  key=lambda col: (-sum(len(rows[r]) - 1 for r in by_column[col]), col))
