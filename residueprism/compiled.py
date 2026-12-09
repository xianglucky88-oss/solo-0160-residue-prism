"""Assign compact program slots for primal and tangent execution."""

from dataclasses import dataclass

from .activity import reachable


@dataclass(frozen=True, slots=True)
class Instruction:
    op: str
    operands: tuple[int, ...]
    input_index: int | None
    scale: float
    offset: float


@dataclass(frozen=True, slots=True)
class Program:
    instructions: tuple[Instruction, ...]
    output_slots: tuple[int, ...]


def compile_program(order, layout):
    live = reachable(order, layout.rows)
    indices = {node.name: index for index, node in enumerate(live)}
    inputs = {name: index for index, name in enumerate(layout.inputs)}
    instructions = tuple(Instruction(node.op, tuple(indices[name] for name in node.args),
                                     inputs.get(node.name), node.scale, node.offset)
                         for node in live)
    return Program(instructions, tuple(indices[name] for name in layout.rows))
