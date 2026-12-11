"""Small deterministic runs through the public library workflows."""

from dataclasses import replace
from math import isclose, tanh

from . import (BudgetError, FitOptions, Limits, ModelError, Node, NumericalError,
               ResidualGraph, certify_structure, check_derivatives, compile_graph,
               fit, linearize, linearize_batch, matvec, residuals, rmatvec)
from .example_models import bridge, cancellation, chain
from .oracle import fit_exact


def require(condition, description):
    if not condition:
        raise RuntimeError(description)


def rejection(error, call):
    try:
        call()
    except error as exc:
        return str(exc)
    raise RuntimeError(f'expected {error.__name__}')


def compile_model():
    plan = compile_graph(bridge(), rows=('target',))
    result = residuals(plan, (2, 1e308, 3))
    require(result == (0,) and len(plan.program.instructions) == 4, 'live closure')
    graph = ResidualGraph((Node('a', 'sin', ('b',)), Node('b', 'sin', ('a',))), ('a',))
    return {'residuals': result, 'live_nodes': len(plan.program.instructions),
            'cycle': rejection(ModelError, lambda: compile_graph(graph))}


def compression():
    plan = compile_graph(chain(257))
    point = (0.5,) * 257
    result = linearize(plan, point)
    require(plan.coloring.width == 2, 'direction reuse')
    expected = 1.0 - tanh(0.5) ** 2
    require(all(isclose(value, expected, rel_tol=1e-14) for value in result.jacobian.values[1::2]),
            'recovered derivatives')
    require(all(value == 1.0 for value in result.jacobian.values[::2]), 'unit entries')
    return {'columns': len(plan.layout.columns), 'directions': plan.coloring.width,
            'entries': plan.structural_entries, 'updates': plan.tangent_updates}


def projection():
    plan = compile_graph(bridge(), rows=('target', 'level'), variables=('trim', 'amplitude'))
    result = linearize(plan, (2, -4, 3))
    require(result.residuals == (0.0, 0.0) and result.jacobian.values == (1.0, 1.0, 4.0),
            'projected Jacobian')
    frozen = linearize(compile_graph(bridge(), rows=('level',), variables=()), (2, -4, 3))
    require(frozen.jacobian.row_ptr == (0, 0), 'zero variable matrix')
    return {'row_order': plan.layout.rows, 'column_order': plan.layout.columns,
            'matrix_values': result.jacobian.values, 'fixed_entries': len(frozen.jacobian.values)}


def structural_zero():
    plan = compile_graph(cancellation())
    first, second = linearize_batch(plan, ((0, 0, 4), (2, 3, 8)))
    expected = (0, 2, 3, 3)
    require(first.jacobian.row_ptr == second.jacobian.row_ptr == expected, 'fixed sparse shape')
    require(first.jacobian.values == (0, 0, 0) and second.jacobian.values == (3, 2, 0),
            'numerical and structural zeros')
    return {'offsets': expected, 'at_zero': first.jacobian.values, 'away': second.jacobian.values}


def products():
    plan = compile_graph(cancellation())
    matrix = linearize(plan, (2, 3, 8)).jacobian
    forward = matvec(matrix, (2, 5, 0))
    transpose = rmatvec(matrix, (4, 6, 7))
    require(forward == (16, 0, 0) and transpose == (12, 8, 0), 'dual products')
    return {'forward': forward, 'transpose': transpose,
            'inner_products': (4 * forward[0], 2 * transpose[0] + 5 * transpose[1])}


def identifiability():
    plan = compile_graph(cancellation(), rows=('product', 'isolated'))
    evidence = certify_structure(plan)
    require(evidence.rank == 1 and evidence.neighboring_rows == ('product',), 'deficient rank')
    require(len(evidence.cover_columns) + len(evidence.cover_rows) == evidence.rank, 'cover size')
    for row, cols in zip(plan.layout.rows, plan.pattern, strict=True):
        require(all(row in evidence.cover_rows or plan.layout.columns[c] in evidence.cover_columns
                    for c in cols), 'uncovered structural edge')
    full = certify_structure(compile_graph(bridge(), rows=('level', 'target'),
                                           variables=('trim', 'amplitude')))
    require(full.rank == 2 and not full.deficient_columns, 'identifiable coordinates')
    return {'rank': evidence.rank, 'matched': evidence.matching, 'cover': evidence.cover_rows,
            'deficient': evidence.deficient_columns, 'full_rank': full.rank}


def batch():
    plan = compile_graph(bridge(), rows=('level',), limits=Limits(max_batch_cells=24))
    points = ((3, -4, 7), (1, -4, 9), (2, -4, 6), (1, -4, 9))
    results = linearize_batch(plan, iter(points))
    values = tuple(result.residuals[0] for result in results)
    require(values == (5, -3, 0, -3), 'batch order and repeats')
    fault = rejection(NumericalError, lambda: linearize_batch(plan, (points[0], (1e308, 0, 0))))
    return {'residuals': values, 'numerical_error': fault,
            'overflow': rejection(BudgetError, lambda: linearize_batch(plan, points + points[:1]))}


def limits():
    plan = compile_graph(chain())
    bound = len(plan.program.instructions) * plan.coloring.width
    limits = Limits(max_updates=bound)
    compile_graph(chain(), limits=limits)
    return {'exact_schedule_budget': bound,
            'schedule_error': rejection(BudgetError, lambda: compile_graph(
                chain(), limits=replace(limits, max_updates=bound-1))),
            'matching_error': rejection(BudgetError, lambda: certify_structure(compile_graph(
                chain(), limits=replace(limits, max_matching_edges=0))))}


def calibration():
    plan = compile_graph(bridge(), rows=('level', 'target'), variables=('trim', 'amplitude'))
    result = fit(plan, (0.25, -4, 4), weights=(2, 0.5))
    require(result.status == 'stationary' and result.point[1] == -4, 'fit status/fixed coordinate')
    require(isclose(result.point[0], 2, abs_tol=1e-7) and
            isclose(result.point[2], 3, abs_tol=1e-7), 'fit target')
    require(any(step.step_fraction < 1 for step in result.steps), 'backtracking')
    require(all(step.after < step.before for step in result.steps), 'monotone decrease')
    limited = fit(plan, (0.25, -4, 4), weights=(2, 0.5), options=FitOptions(max_trials=1))
    require(limited.status == 'no_accepted_step' and limited.point == (0.25, -4, 4),
            'discard rejected steps')
    return {'status': result.status, 'point': result.point, 'objective': result.objective,
            'step_fractions': tuple(step.step_fraction for step in result.steps),
            'limited_status': limited.status}


def derivative_check():
    plan = compile_graph(chain())
    report = check_derivatives(plan, tuple(i / 7 for i in range(7)))
    require(report.compared_entries == 42 and report.max_abs_error < 1e-9, 'finite differences')
    return {'max_error': report.max_abs_error, 'coordinates': report.compared_entries,
            'comparison_limit': rejection(BudgetError, lambda: check_derivatives(plan, (0,) * 7,
                                                                               max_cells=41))}


def unit_calibration():
    """Two stations, one device: reporting channels in different units must agree."""
    def station(small, big, bias_unit, bias):
        return ResidualGraph((
            Node('x', 'input'), Node('y', 'input'),
            Node('first', 'affine', ('x',), scale=small, offset=-2 * small),
            Node('squared', 'square', ('x',)),
            Node('sum', 'add', ('squared', 'y')),
            Node('second', 'affine', ('sum',), scale=small, offset=-4 * small),
            Node('large', 'affine', ('y',), scale=big, offset=-5 * big),
            Node('offset', 'constant', offset=bias * bias_unit),
        ), ('first', 'second', 'large', 'offset'))

    def solve(units, bias_unit, bias, options=FitOptions(max_steps=6)):
        small, big = units
        plan = compile_graph(station(small, big, bias_unit, bias), variables=('x', 'y'))
        return fit(plan, (1.5, 1.0),
                   weights=(1 / (small * small), 1 / (small * small),
                            1 / (big * big), 1 / (bias_unit * bias_unit)),
                   options=options)

    def signature(result):
        return (result.status, tuple(step.step_fraction for step in result.steps),
                tuple(step.trials for step in result.steps))

    canonical = solve((1.0, 1.0), 1.0, 0.0)
    # The two channels may differ by 2**900; every unit choice is the same job.
    span = solve((2.0 ** -450, 2.0 ** 450), 1.0, 0.0)
    mirrored = solve((2.0 ** 450, 2.0 ** -450), 1.0, 0.0)
    require(signature(canonical) == signature(span) == signature(mirrored),
            'unit-independent decisions')
    require(all(abs(a - b) <= 1e-10 * max(1.0, abs(a))
                for a, b in zip(canonical.point, span.point, strict=True)), 'unit-independent point')
    # An always-present invariant channel may dwarf the rest without hiding their decrease.
    offset = solve((2.0 ** -450, 2.0 ** 450), 2.0 ** 400, 1e140)
    require(signature(offset) == signature(span), 'invariant offset accepted steps')
    require(offset.objective_status in ('representable', 'overflow'), 'committed loss status')
    # The exact rational oracle must agree step for step with the decimal path.
    plan = compile_graph(station(2.0 ** -450, 2.0 ** 450, 1.0, 0.0), variables=('x', 'y'))
    exact = fit_exact(plan, (1.5, 1.0),
                      weights=(2.0 ** 900, 2.0 ** 900, 2.0 ** -900, 1.0),
                      options=FitOptions(max_steps=6))
    measured = solve((2.0 ** -450, 2.0 ** 450), 1.0, 0.0)
    require((measured.status, measured.point) == (exact.status, exact.point), 'exact reference point')
    require(tuple(step.step_fraction for step in measured.steps)
            == tuple(step.step_fraction for step in exact.steps), 'exact reference fractions')
    # Dropping the matching weight is a real configuration change: the same
    # reading then carries a different loss and the committed path reflects it.
    unbalanced = fit(compile_graph(station(2.0 ** 400, 1.0, 1.0, 0.0), variables=('x', 'y')),
                     (1.5, 1.0), weights=(1.0, 1.0, 1.0, 1.0), options=FitOptions(max_steps=6))
    require(unbalanced.status != canonical.status, 'configuration difference is reported')
    return {'canonical': canonical.status, 'offset_status': offset.objective_status,
            'unbalanced_status': unbalanced.status, 'steps': signature(span)[1]}


WORKFLOWS = {call.__name__: call for call in (compile_model, compression, projection, structural_zero,
                                            products, identifiability, batch, limits, calibration,
                                            unit_calibration, derivative_check)}
