"""Repeatable public examples of residual programs."""

from .graph import ResidualGraph
from .nodes import Node


def chain(size=7):
    inputs = tuple(Node(f'bias/{i}', 'input') for i in range(size))
    transfers = tuple(Node(f'gain/{i}', 'tanh', (f'bias/{i+1}',)) for i in range(size - 1))
    readings = tuple(Node(f'drift/{i}', 'add', (f'bias/{i}', f'gain/{i}')) for i in range(size - 1))
    return ResidualGraph(inputs + readings + transfers, tuple(node.name for node in readings))


def bridge():
    return ResidualGraph((
        Node('amplitude', 'input'), Node('target_bias', 'input'), Node('trim', 'input'),
        Node('energy', 'square', ('amplitude',)), Node('level', 'add', ('energy', 'target_bias')),
        Node('combined', 'add', ('amplitude', 'trim')),
        Node('target', 'affine', ('combined',), offset=-5),
        Node('detached', 'square', ('target_bias',)),
    ), ('level', 'target', 'detached'))


def cancellation():
    return ResidualGraph((
        Node('x', 'input'), Node('y', 'input'), Node('unseen', 'input'),
        Node('product', 'mul', ('x', 'y')), Node('mirror', 'affine', ('x',), scale=-1),
        Node('cancelled', 'add', ('x', 'mirror')), Node('isolated', 'constant', offset=5),
    ), ('product', 'cancelled', 'isolated'))
