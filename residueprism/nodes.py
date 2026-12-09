"""Immutable instructions for scalar residual graphs."""

from dataclasses import dataclass

from .errors import ModelError
from .numbers import scalar

_ARITY = {'input': 0, 'constant': 0, 'add': 2, 'mul': 2, 'tanh': 1,
          'sin': 1, 'square': 1, 'affine': 1}


def identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ModelError('graph identifiers must be nonempty strings')
    return value


@dataclass(frozen=True, slots=True)
class Node:
    name: str
    op: str
    args: tuple[str, ...] = ()
    scale: float = 1.0
    offset: float = 0.0

    def __post_init__(self):
        identifier(self.name)
        if not isinstance(self.op, str) or self.op not in _ARITY:
            raise ModelError(f'{self.name}: unknown operation {self.op!r}')
        args = tuple(identifier(arg) for arg in self.args)
        if len(args) != _ARITY[self.op]:
            raise ModelError(f'{self.name}: wrong operand count')
        scale = scalar(self.scale, f'{self.name} scale')
        offset = scalar(self.offset, f'{self.name} offset')
        if self.op != 'affine' and scale != 1.0:
            raise ModelError('only affine nodes accept a scale')
        if self.op not in ('constant', 'affine') and offset != 0.0:
            raise ModelError('only constant or affine nodes accept an offset')
        object.__setattr__(self, 'args', args)
        object.__setattr__(self, 'scale', scale)
        object.__setattr__(self, 'offset', offset)
