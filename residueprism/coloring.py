"""Partition active columns into structurally orthogonal seed groups."""

from dataclasses import dataclass

from .incidence import order_for_coloring


@dataclass(frozen=True, slots=True)
class Coloring:
    colors: tuple[int, ...]
    width: int


def color_columns(rows, incidence, limit):
    palettes = [set() for _ in rows]
    colors = [-1] * len(incidence)
    width = 0
    for column in order_for_coloring(rows, incidence, limit):
        forbidden = set()
        for row in incidence[column]:
            forbidden.update(palettes[row])
        chosen = 0
        while chosen in forbidden:
            chosen += 1
        for row in incidence[column]:
            palettes[row].add(chosen)
        colors[column] = chosen
        width = max(width, chosen + 1)
    return Coloring(tuple(colors), width)
