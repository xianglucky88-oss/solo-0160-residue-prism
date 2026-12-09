"""Validate edges and produce a deterministic iterative topological order."""

from collections import deque

from .errors import ModelError


def ordered_nodes(graph):
    nodes = {node.name: node for node in graph.nodes}
    if len(nodes) != len(graph.nodes):
        raise ModelError('duplicate graph node name')
    for output in graph.outputs:
        if output not in nodes:
            raise ModelError(f'unknown residual output {output!r}')
    users = {name: [] for name in nodes}
    pending = {}
    for node in graph.nodes:
        pending[node.name] = len(node.args)
        for parent in node.args:
            if parent not in nodes:
                raise ModelError(f'{node.name}: unknown operand {parent!r}')
            users[parent].append(node.name)
    ready = deque(name for name, count in pending.items() if count == 0)
    result = []
    while ready:
        name = ready.popleft()
        result.append(nodes[name])
        for child in users[name]:
            pending[child] -= 1
            if pending[child] == 0:
                ready.append(child)
    if len(result) != len(nodes):
        raise ModelError('graph contains a directed cycle')
    return tuple(result)
