"""Propagate one grouped forward seed over scheduled slots."""

from .numbers import stable_sum
from .rules import partials


def sweep(plan, primal, color):
    tangent = {}
    for slot in plan.schedule[color]:
        instruction = plan.program.instructions[slot]
        if instruction.input_index is not None:
            tangent[slot] = float(plan.input_colors[instruction.input_index] == color)
            continue
        gradients = partials(instruction, primal)
        tangent[slot] = stable_sum((grad * tangent[parent]
                                    for parent, grad in zip(instruction.operands, gradients, strict=True)
                                    if parent in tangent and tangent[parent] != 0.0),
                                   f'tangent slot {slot}')
    return tangent
