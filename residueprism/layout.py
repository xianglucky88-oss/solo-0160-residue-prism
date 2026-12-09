"""External input, residual and derivative coordinate identity."""

from dataclasses import dataclass

from .selection import selection


@dataclass(frozen=True, slots=True)
class Layout:
    inputs: tuple[str, ...]
    rows: tuple[str, ...]
    columns: tuple[str, ...]
    movable: tuple[int, ...]

    @classmethod
    def from_graph(cls, graph, rows, variables):
        inputs = tuple(node.name for node in graph.nodes if node.op == 'input')
        columns = selection(inputs, variables, 'variable selection')
        row_names = selection(graph.outputs, rows, 'residual selection')
        positions = {name: index for index, name in enumerate(inputs)}
        return cls(inputs, row_names, columns, tuple(positions[name] for name in columns))
