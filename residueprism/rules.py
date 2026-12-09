"""Local scalar operation values and partial derivatives."""

from math import cos, exp, sin, tanh


def evaluate(instruction, values):
    op = instruction.op
    args = instruction.operands
    if op == 'constant':
        return instruction.offset
    first = values[args[0]]
    if op == 'add':
        return first + values[args[1]]
    if op == 'mul':
        return first * values[args[1]]
    if op == 'tanh':
        return tanh(first)
    if op == 'sin':
        return sin(first)
    if op == 'square':
        return first * first
    return instruction.scale * first + instruction.offset


def partials(instruction, values):
    op = instruction.op
    args = instruction.operands
    if op == 'constant':
        return ()
    if op == 'add':
        return (1.0, 1.0)
    if op == 'mul':
        return (values[args[1]], values[args[0]])
    if op == 'tanh':
        # Stable when tanh rounds to ±1 although its derivative is nonzero.
        tail = exp(-2.0 * abs(values[args[0]]))
        return (4.0 * tail / ((1.0 + tail) ** 2),)
    if op == 'sin':
        return (cos(values[args[0]]),)
    if op == 'square':
        return (2.0 * values[args[0]],)
    return (instruction.scale,)
