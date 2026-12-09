"""Compile and bind immutable sparse differentiation plans."""

from dataclasses import dataclass

from .budget import Limits, require_limit
from .coloring import Coloring, color_columns
from .compiled import Program, compile_program
from .incidence import column_incidence
from .layout import Layout
from .patterns import infer_pattern
from .schedule import make_schedule
from .topology import ordered_nodes


@dataclass(frozen=True, slots=True)
class Plan:
    layout: Layout
    program: Program
    pattern: tuple[tuple[int, ...], ...]
    coloring: Coloring
    schedule: tuple[tuple[int, ...], ...]
    input_colors: tuple[int, ...]
    limits: Limits

    @property
    def structural_entries(self):
        return sum(map(len, self.pattern))

    @property
    def tangent_updates(self):
        return sum(map(len, self.schedule))


def compile_graph(graph, *, rows=None, variables=None, limits=Limits()):
    """Bind output and column identities before planning shared seed sweeps."""
    require_limit('declared nodes', len(graph.nodes), limits.max_nodes)
    order = ordered_nodes(graph)
    layout = Layout.from_graph(graph, rows, variables)
    require_limit('selected columns', len(layout.columns), limits.max_columns)
    program = compile_program(order, layout)
    pattern, masks = infer_pattern(program, layout, limits)
    incidence = column_incidence(pattern, len(layout.columns))
    coloring = color_columns(pattern, incidence, limits.max_incidence_work)
    schedule, input_colors = make_schedule(program, masks, layout, coloring, limits.max_updates)
    return Plan(layout, program, pattern, coloring, schedule, input_colors, limits)
