"""Evaluate one point using the compact residual program."""

from .numbers import finite
from .rules import evaluate


def execute(program, point):
    values = []
    for slot, instruction in enumerate(program.instructions):
        if instruction.input_index is not None:
            value = point[instruction.input_index]
        else:
            value = finite(evaluate(instruction, values), f'primal slot {slot}')
        values.append(value)
    return tuple(values)


def residual_values(program, values):
    return tuple(values[slot] for slot in program.output_slots)
