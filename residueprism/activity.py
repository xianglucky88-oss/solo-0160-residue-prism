"""Discover the primal closure for the selected residuals."""


def reachable(order, outputs):
    live = set(outputs)
    for node in reversed(order):
        if node.name in live:
            live.update(node.args)
    return tuple(node for node in order if node.name in live)
