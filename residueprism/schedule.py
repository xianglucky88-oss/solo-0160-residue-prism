"""Bind each color to the structural slice it needs to propagate."""

from .budget import require_limit


def make_schedule(program, masks, layout, coloring, limit):
    row_masks = [0] * coloring.width
    input_colors = [-1] * len(layout.inputs)
    for column, (coord, color) in enumerate(zip(layout.movable, coloring.colors, strict=True)):
        if color >= 0:
            row_masks[color] |= 1 << column
            input_colors[coord] = color
    # Charge the full deterministic schedule scan before allocating its slices.
    requires = len(masks) * coloring.width
    require_limit('tangent schedule cells', requires, limit)
    active_slots = tuple(tuple(slot for slot, mask in enumerate(masks) if mask & group)
                         for group in row_masks)
    return active_slots, tuple(input_colors)
