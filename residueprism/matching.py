"""Maximum bipartite matching on the bound structural pattern."""

from collections import deque

from .budget import require_limit


def maximum_matching(incidence, row_count, max_edges):
    matched_rows = [-1] * row_count
    matched_columns = [-1] * len(incidence)
    visited_edges = 0
    for start, available in enumerate(incidence):
        if not available:
            continue
        parent = {}
        seen_columns = {start}
        pending = deque([start])
        free_row = -1
        while pending and free_row < 0:
            column = pending.popleft()
            for row in incidence[column]:
                visited_edges += 1
                require_limit('matching edge visits', visited_edges, max_edges)
                if row in parent:
                    continue
                parent[row] = column
                mate = matched_rows[row]
                if mate < 0:
                    free_row = row
                    break
                if mate not in seen_columns:
                    seen_columns.add(mate)
                    pending.append(mate)
        while free_row >= 0:
            column = parent[free_row]
            previous_row = matched_columns[column]
            matched_columns[column] = free_row
            matched_rows[free_row] = column
            free_row = previous_row
    return tuple(matched_columns), tuple(matched_rows)
