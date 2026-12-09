"""Conservative structural dependency propagation by bit masks."""

from .budget import require_limit


def infer_pattern(program, layout, limits):
    coordinates = {index: column for column, index in enumerate(layout.movable)}
    masks = []
    for inst in program.instructions:
        mask = 0
        if inst.input_index in coordinates:
            mask = 1 << coordinates[inst.input_index]
        elif inst.op != 'affine' or inst.scale != 0.0:
            for parent in inst.operands:
                mask |= masks[parent]
        masks.append(mask)
    rows = []
    count = 0
    for slot in program.output_slots:
        mask = masks[slot]
        count += mask.bit_count()
        require_limit('structural entries', count, limits.max_slots)
        columns = []
        while mask:
            bit = mask & -mask
            columns.append(bit.bit_length() - 1)
            mask ^= bit
        rows.append(tuple(columns))
    return tuple(rows), tuple(masks)
