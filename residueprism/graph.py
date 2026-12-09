"""A graph declaration and its named residual outputs."""

from dataclasses import dataclass

from .errors import ModelError
from .nodes import Node, identifier


@dataclass(frozen=True, slots=True)
class ResidualGraph:
    nodes: tuple[Node, ...]
    outputs: tuple[str, ...]

    def __post_init__(self):
        nodes = tuple(self.nodes)
        outputs = tuple(identifier(name) for name in self.outputs)
        if not nodes or not all(isinstance(node, Node) for node in nodes):
            raise ModelError('graph requires Node declarations')
        if not outputs or len(set(outputs)) != len(outputs):
            raise ModelError('graph requires distinct residual outputs')
        object.__setattr__(self, 'nodes', nodes)
        object.__setattr__(self, 'outputs', outputs)
