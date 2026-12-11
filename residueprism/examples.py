"""Small deterministic runs through the public library workflows."""

from dataclasses import replace
from math import isclose, tanh

from . import (BudgetError, FitOptions, Limits, ModelError, Monitor, Node,
               NumericalError, ResidualGraph, certify_structure, check_derivatives,
               compile_graph, fit, linearize, linearize_batch, matvec, residuals, rmatvec)
from .example_models import bridge, cancellation, chain, telemetry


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


def monitoring():
    """On-demand segment results, atomic corrections and independent alarm progress."""
    plan = compile_graph(telemetry(), variables=('gain', 'bias'))
    monitor = Monitor(plan, {'A': ('level_a',), 'B': ('level_b',)},
                      parameter_inputs=('gain', 'bias'))
    monitor.register_sample('s1')
    monitor.register_sample('s2', fill_inputs=('b0',))
    monitor.set_parameters((3.0, 5.0))
    monitor.submit_reading('s1', 'shared', 2.0)
    monitor.submit_reading('s1', 'a0', 1.0)
    subscription = monitor.subscribe('alarm', segments=['A', 'B'])

    # Segment A is servable while the B-only bypass reading b0 is still late.
    first = monitor.query('s1')
    require([r.status for r in first] == ['available', 'missing_readings'], 'late bypass blocks B only')
    require(first[1].missing_readings == ('b0',), 'missing reading reported by logical name')
    initial_id = first[0].result_id

    # Alarm consumes the initial publication (A only; B is not yet available).
    initial_delivery = monitor.pull(subscription)
    require([d.segment for d in initial_delivery] == ['A'], 'alarm receives available publication')
    monitor.confirm(subscription, initial_delivery[-1].delivery_id)

    # Fill padding can never act as a reading.
    fill_rejection = rejection(ModelError, lambda: monitor.submit_reading('s2', 'b0', 4.0))
    monitor.submit_reading('s2', 'shared', 2.0)
    monitor.submit_reading('s2', 'a0', 1.0)
    padded = monitor.query('s2')
    require(padded[1].status == 'missing_readings' and padded[1].missing_readings == ('b0',),
            'sample fill slot stays invalid')

    # Independent quota charged in the batch unit caliber.
    bounded = Monitor(plan, {'A': ('level_a',), 'B': ('level_b',)},
                      parameter_inputs=('gain', 'bias'), query_limit=first[0].charged_units - 1)
    bounded.register_sample('s1')
    over = bounded.query('s1')
    require(all(report.status == 'over_quota' for report in over), 'independent query quota enforced')

    # Complete the late reading; A is unchanged (same result), B joins in a new version.
    version_after_first = monitor.store.current_version
    monitor.submit_reading('s1', 'b0', 4.0)
    second = monitor.query('s1')
    require(second[0].result_id == initial_id and second[0].version == 1, 'unaffected segment stable')
    require(second[1].status == 'available'
            and second[1].version == monitor.store.current_version > version_after_first,
            'new segment in new version')
    # The newly available B is delivered to the alarm as an independent change.
    pending = monitor.pull(subscription)
    b_delivery = [d for d in pending if d.sample == 's1']
    require([d.segment for d in b_delivery] == ['B'] and b_delivery[0].supersedes is None,
            'first B publication reaches the alarm')
    monitor.confirm(subscription, pending[-1].delivery_id)

    # Reference cross-check against the full effective-readings batch linearization.
    reference = linearize(plan, (2.0, 1.0, 4.0, 3.0, 5.0))
    row_index = {'A': plan.layout.rows.index('level_a'),
                 'B': plan.layout.rows.index('level_b')}
    max_error = 0.0
    structural_zero_seen = False
    for report in second:
        row = row_index[report.segment]
        result = report.result
        require(result.residuals == (reference.residuals[row],), 'residual matches reference')
        sparse = {(entry.row, entry.column): entry.value for entry in result.derivatives}
        for column in range(len(plan.layout.columns)):
            expected = dict(reference.jacobian.entries(row)).get(column, 0.0)
            actual = sparse.get((plan.layout.rows[row], plan.layout.columns[column]), 0.0)
            max_error = max(max_error, abs(expected - actual))
        structural_zero_seen |= any(entry.value == 0.0 for entry in result.derivatives)
    require(max_error <= 1e-10, 'residuals and derivatives agree within 1e-10')

    # Structural slots survive even when their numeric derivative is an explicit zero.
    zero_plan = compile_graph(cancellation(), rows=('cancelled',), variables=('x',))
    zero_monitor = Monitor(zero_plan, {'z': ('cancelled',)})
    zero_monitor.register_sample('z1')
    zero_monitor.submit_reading('z1', 'x', 2.0)
    zero_report = zero_monitor.query('z1')[0]
    structural_zero_seen = (zero_report.status == 'available'
                            and len(zero_report.result.derivatives) == 1
                            and zero_report.result.derivatives[0].value == 0.0
                            and zero_report.result.derivatives[0].column == 'x')
    require(structural_zero_seen, 'structural zero slot retained with logical coordinates')

    # Two corrections to the shared reading are published while the alarm is away.
    base_version = monitor.store.current_version
    monitor.submit_reading('s1', 'shared', 10.0)
    version_two = monitor.publish_corrections('s1')
    monitor.submit_reading('s1', 'shared', 20.0)
    version_three = monitor.publish_corrections('s1')
    require(version_two.number == base_version + 1
            and version_three.number == base_version + 2, 'each correction is a version')
    resumed = monitor.pull(subscription)
    require([d.delivery_id for d in resumed] == sorted(d.delivery_id for d in resumed),
            'resumed delivery stays in publish order')
    for delivery in resumed:
        require(delivery.supersedes is not None and delivery.result_id is not None,
                'correction names invalidated and successor results')
    repull = monitor.pull(subscription)
    require([d.delivery_id for d in repull] == [d.delivery_id for d in resumed],
            'same delivery ids de-duplicate repeated pulls')

    # Query and alarm reference the same published result, never a half correction.
    current = monitor.query('s1')
    visible_id = next(r.result_id for r in current if r.segment == 'A')
    last_version = version_three.number
    alarm_id = next(d.result_id for d in resumed
                    if d.segment == 'A' and d.version == last_version)
    require(visible_id == alarm_id, 'query and alarm share one published result')

    # A segment-specific subscription only sees its own scope.
    narrow = monitor.subscribe('only_a', segments=['A'])
    scoped = monitor.pull(narrow)
    require(scoped and all(d.segment == 'A' for d in scoped), 'subscription scope is enforced')

    return {
        'late_segment_statuses': [r.status for r in first],
        'fill_rejection': fill_rejection,
        'over_quota': [r.status for r in over],
        'reference_max_abs_error': max_error,
        'structural_zero_slot_preserved': structural_zero_seen,
        'correction_versions': (version_two.number, version_three.number),
        'resumed_delivery_ids': [d.delivery_id for d in resumed],
        'repull_identical': [d.delivery_id for d in repull] == [d.delivery_id for d in resumed],
    }


WORKFLOWS = {call.__name__: call for call in (compile_model, compression, projection, structural_zero,
                                            products, identifiability, batch, limits, calibration,
                                            derivative_check, monitoring)}
