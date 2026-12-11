"""Small deterministic runs through the public library workflows."""

from dataclasses import replace
from fractions import Fraction
from itertools import combinations
from math import isclose, tanh

from . import (BudgetError, FitOptions, Limits, ModelError, Node, NumericalError,
               ResidualGraph, certify_structure, check_derivatives, compile_graph,
               fit, linearize, linearize_batch, matvec, residuals, rmatvec)
from .example_models import bridge, cancellation, chain
from .exact import Polynomial, within_limit
from .stepping import (CandidateStep, GuardChannel, Observation, StepGuard, StepSession)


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


def step_acceptance():
    """Certify priority-ordered trial steps on a fixed direction."""
    observations = (
        # Fitting residuals tighten toward zero as the step grows.
        Observation('r_fit_a', 'fit', Polynomial((Fraction(2), Fraction(-1, 2))), 2),
        Observation('r_fit_b', 'fit', Polynomial((Fraction(-1), Fraction(1, 2))), 1),
        # A safety channel whose residual is t^2 / 4: it touches 1/16 at t=1/2.
        Observation('r_guard', 'safe', Polynomial((Fraction(0), Fraction(0), Fraction(1, 4)))),
    )
    channels = (GuardChannel('safe', Fraction(1, 16)),)
    candidates = (CandidateStep('full', Fraction(1), 0),
                  CandidateStep('half', Fraction(1, 2), 1))
    guard = StepGuard(observations, channels, candidates)
    verdicts = {verdict.identity: verdict for verdict in guard.verdicts()}
    decision = guard.decide(verdicts)
    require(decision.identity == 'half' and decision.verdict.touched == ('safe',),
            'interior touch accepted at the higher-priority failure')
    require(not verdicts['full'].safe and verdicts['full'].violations == (('r_guard', 'safe'),),
            'interior guard violation rejected')
    require(verdicts['full'].baseline == verdicts['half'].baseline == Fraction(9, 2),
            'shared baseline')

    # Two shards delivered in the opposite order reproduce the centralized verdict.
    first = guard.partial('half', ['r_guard', 'r_fit_a'])
    second = guard.partial('half', ['r_fit_b'])
    require(guard.merge('half', (second, first)) == verdicts['half'], 'shard invariance')

    # A higher-priority candidate without evidence keeps the decision pending.
    require(guard.decide({'half': verdicts['half']}).status == 'pending', 'pending priority')

    guard_step = StepGuard(
        (Observation('r_const', 'fit', Polynomial((Fraction(3),))),), (),
        (CandidateStep('flat', Fraction(1), 0),))
    require(guard_step.decide({'flat': guard_step.verdict('flat')}).status == 'retained',
            'strict decrease required')

    session = StepSession('calibration')
    session.open_round('round-1', (Fraction(0), Fraction(0)), (Fraction(1), Fraction(1)),
                       guard, coordinates=('x', 'y'))
    # The higher-priority candidate fails safety; its full evidence is banked.
    require(session.record('full', guard.partial(
        'full', ['r_fit_b', 'r_guard'])) == 'pending', 'first shard')
    require(session.record('full', guard.partial('full', ['r_fit_a'])) == 'pending',
            'higher priority needs the lower candidate to settle')
    require(session.record('half', guard.partial('half', ['r_fit_a']),
                           round_id='round-0') == 'stale', 'stale round')
    require(session.record('half', guard.partial('half', ['r_fit_a'])) == 'pending',
            'second shard')
    require(session.record('half', guard.partial('half', ['r_guard'])) == 'pending',
            'half still needs fit evidence')
    require(session.record('half', guard.partial('half', ['r_fit_b'])) == 'confirmed',
            'confirmation')
    issued = session.confirmation
    require(session.apply(issued) and session.point == (Fraction(1, 2), Fraction(1, 2)),
            'applied once')
    require(not session.apply(issued), 'replay ignored')
    resumed = StepSession.resume(session.snapshot())
    require(not resumed.apply(issued) and resumed.point == session.point, 'resumed replay')
    # A later round cannot be moved by the previous round's confirmation.
    session.open_round('round-2', session.point, (Fraction(1), Fraction(0)), guard,
                       coordinates=('x', 'y'))
    require(not session.apply(issued) and session.point == (Fraction(1, 2), Fraction(1, 2)),
            'superseded confirmation')

    # A safety channel can share the fitting batch: ending inside the limit is
    # not enough when the interior of the interval leaves it.
    dip = StepGuard(
        (Observation('r_fit', 'fit', Polynomial((Fraction(2), Fraction(-1, 2)))),
         Observation('r_guard', 'safe', Polynomial((0, Fraction(-1, 25), Fraction(1, 25))))),
        (GuardChannel('safe', Fraction(99, 10000)),),
        (CandidateStep('full', Fraction(1), 0),))
    require(dip.decide({'full': dip.verdict('full')}).status == 'retained',
            'interior-only guard violation')
    return {
        'decision': decision.identity,
        'full_safe': verdicts['full'].safe,
        'half_endpoint_loss': str(verdicts['half'].endpoint),
        'touched': verdicts['half'].touched,
        'replay_applied': session.apply(issued),
        'resumed_applied': resumed.apply(issued),
        'dip_retained': dip.decide({'full': dip.verdict('full')}).status,
    }


def interval_bound():
    """Exact rational interval bound with touching accepted."""
    inside = Polynomial((Fraction(0), Fraction(-1, 25), Fraction(1, 25)))
    require(within_limit(inside, Fraction(1, 100), 0, 1), 'interior touch accepted')
    require(not within_limit(inside, Fraction(1, 1000), 0, 1), 'interior excess rejected')
    require(within_limit(Polynomial((0, 0, 1)), 1, -1, 1), 'endpoint touch accepted')
    return {'touch_limit': str(Fraction(1, 100)),
            'excess_limit_rejected': str(Fraction(1, 1000))}


WORKFLOWS = {call.__name__: call for call in (compile_model, compression, projection, structural_zero,
                                            products, identifiability, batch, limits, calibration,
                                            derivative_check, step_acceptance, interval_bound)}
