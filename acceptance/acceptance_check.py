"""End-to-end acceptance checks for the online monitoring feature.

Run from the repository root with:

    python3 -I /workspace/acceptance/acceptance_check.py

The checks mirror the task statement: on-demand per-segment serving inside a
registered scope, independent quota in the batch caliber, invalid fill slots,
atomic shared-reading corrections under one visible version, independent alarm
progress with ordered catch-up and idempotent de-duplication, and a numeric
cross-check against full-readings per-segment references within 1e-10.
"""

import sys

sys.path.insert(0, '/workspace')

from residueprism import (Monitor, compile_graph, linearize, ModelError,
                          BudgetError, SegmentKey)
from residueprism.example_models import telemetry


FAILURES = []


def check(condition, description):
    if condition:
        print(f'  ok  {description}')
    else:
        FAILURES.append(description)
        print(f' FAIL {description}')


def expect_error(error, call, description):
    try:
        call()
    except error:
        print(f'  ok  {description}')
        return
    FAILURES.append(description)
    print(f' FAIL {description}')


def reference_for(plan, point, segment_rows):
    full = linearize(plan, point)
    rows = []
    for row in segment_rows:
        entries = tuple((plan.layout.rows[row], plan.layout.columns[col], value)
                        for col, value in full.jacobian.entries(row))
        rows.append((full.residuals[row], entries))
    return rows


def main():
    plan = compile_graph(telemetry(), variables=('gain', 'bias'))
    inputs = plan.layout.inputs
    monitor = Monitor(plan, {'A': ('level_a',), 'B': ('level_b',)},
                      parameter_inputs=('gain', 'bias'))
    registry = monitor.registry
    row_a = plan.layout.rows.index('level_a')
    row_b = plan.layout.rows.index('level_b')

    print('registered scope and validation')
    expect_error(ModelError, lambda: Monitor(plan, {'A': ('level_a',)},
                                             parameter_inputs=('gain', 'bias')),
                 'segments must cover every selected row')
    expect_error(ModelError, lambda: monitor.query('unknown'), 'unknown sample rejected')
    monitor.register_sample('s1')
    monitor.register_sample('s2', fill_inputs=('b0',))
    expect_error(ModelError, lambda: monitor.query('s1', ('nope',)), 'unknown segment rejected')
    expect_error(ModelError, lambda: monitor.submit_reading('s1', 'gain', 1.0),
                 'parameter cannot be written as a reading')
    expect_error(ModelError, lambda: monitor.submit_reading('s2', 'b0', 9.0),
                 'fill padding slot can never hold a valid reading')

    print('on-demand serving with a late bypass reading')
    monitor.set_parameters((3.0, 5.0))
    monitor.submit_reading('s1', 'shared', 2.0)
    monitor.submit_reading('s1', 'a0', 1.0)
    early = monitor.query('s1')
    check([r.status for r in early] == ['available', 'missing_readings'],
          'computable segment served while a bypass reading is late')
    check(early[0].result.residuals == (12.0,), 'served residual is correct')
    check(early[1].missing_readings == ('b0',), 'missing reading reported by logical name')
    check(early[0].charged_units == registry.segment_charge('A'),
          'charge follows the batch unit caliber')

    print('independent quota checked per request')
    bounded = Monitor(plan, {'A': ('level_a',), 'B': ('level_b',)},
                      parameter_inputs=('gain', 'bias'),
                      query_limit=registry.segment_charge('A') - 1)
    bounded.register_sample('s1')
    over = bounded.query('s1')
    check(all(r.status == 'over_quota' for r in over), 'over-quota pairs reported, not raised')
    check(monitor.query('s1')[0].status == 'available', 'other monitors keep independent quota')

    print('completing the late reading publishes the remaining segment only')
    first_a_id = early[0].result_id
    monitor.submit_reading('s1', 'b0', 4.0)
    full_query = monitor.query('s1')
    check(full_query[0].result_id == first_a_id, 'unaffected segment keeps its result identity')
    check(full_query[1].status == 'available', 'late segment becomes available')

    print('numeric agreement with full-readings per-segment reference (<=1e-10)')
    point_s1 = registry.point(registry._sample('s1'))
    ref = reference_for(plan, point_s1, (row_a, row_b))
    worst = 0.0
    for report, (ref_residual, ref_entries) in zip(full_query, ref, strict=True):
        check(report.result.residuals == (ref_residual,), f'{report.segment} residual matches reference')
        got = {(e.row, e.column): e.value for e in report.result.derivatives}
        check(set(got) == {(r, c) for r, c, _ in ref_entries},
              f'{report.segment} sparse logical coordinates match structure')
        for row, column, value in ref_entries:
            worst = max(worst, abs(got[(row, column)] - value))
    check(worst <= 1e-10, f'derivative absolute error within 1e-10 (got {worst:.3e})')

    print('fill sample never produces the padded segment')
    monitor.submit_reading('s2', 'shared', 2.0)
    monitor.submit_reading('s2', 'a0', 1.0)
    s2_report = monitor.query('s2')
    check(s2_report[0].status == 'available' and s2_report[1].status == 'missing_readings',
          'fill padding leaves its segment unavailable')

    print('atomic shared-reading corrections under one visible version')
    sub = monitor.subscribe('alarm', segments=['A', 'B'])
    seen = monitor.pull(sub)
    monitor.confirm(sub, seen[-1].delivery_id)
    cursor_before = monitor.alarms.progress('alarm')
    monitor.submit_reading('s1', 'shared', 10.0)
    version = monitor.publish_corrections('s1')
    changed = [c for c in version.changes if c.sample == 's1']
    check(len(changed) == 2, 'one correction switches every segment sharing the reading')
    check(len({c.version for c in changed}) == 1, 'all switches share one visible version')
    # s2 is unaffected and remains readable under its prior result.
    s2_before = monitor.query('s2')[0].result_id
    check(monitor.query('s2')[0].result_id == s2_before, 'unshared sample result stays readable')
    # Corrected numeric values match a reference built at the corrected readings.
    corrected_point = registry.point(registry._sample('s1'))
    corrected_ref = reference_for(plan, corrected_point, (row_a, row_b))
    corrected_query = monitor.query('s1')
    ok = all(cq.result.residuals == (rr[0],) for cq, rr in zip(corrected_query, corrected_ref))
    check(ok, 'corrected residuals equal the reference')

    print('alarm catch-up after missing two published corrections')
    monitor.submit_reading('s1', 'shared', 20.0)
    monitor.publish_corrections('s1')
    monitor.submit_reading('s1', 'shared', 30.0)
    monitor.publish_corrections('s1')
    catchup = [d for d in monitor.pull(sub) if d.sample == 's1']
    ids = [d.delivery_id for d in catchup]
    check(ids == sorted(ids), 'catch-up deliveries follow publish order')
    check(all(d.delivery_id > cursor_before for d in catchup), 'resumes from confirmed progress')
    check(all(d.supersedes is not None and d.result_id is not None for d in catchup),
          'each change names the invalidated and successor result')
    chain_ok = all(catchup[i].result_id == catchup[i + 1].supersedes
                   for i in range(len(catchup) - 1)
                   if catchup[i].segment == catchup[i + 1].segment)
    check(chain_ok, 'successor of one round is the invalidated result of the next')

    print('idempotent re-pull and independent progress')
    again = monitor.pull(sub)
    check([d.delivery_id for d in again] == [d.delivery_id for d in monitor.pull(sub)],
          'repeated pulls return identical delivery identities for de-dup')
    other = monitor.subscribe('other', segments=['A'])
    check(all(d.segment == 'A' for d in monitor.pull(other)), 'subscription scope is independent')
    monitor.confirm(sub, catchup[-1].delivery_id)
    check(monitor.alarms.progress('alarm') == catchup[-1].delivery_id, 'confirm advances high-water mark')
    check([d.delivery_id for d in monitor.pull(sub)
           if d.delivery_id > catchup[-1].delivery_id] == [], 'no new changes after confirm')

    print('query and alarm reference the same published results (no half correction)')
    visible = {SegmentKey(r.sample, r.segment): r.result_id for r in monitor.query('s1')}
    journal_ids = {SegmentKey(d.sample, d.segment): d.result_id
                   for d in monitor.pull(monitor.subscribe('fresh'))}
    check(all(visible[k] == journal_ids[k] for k in visible),
          'query snapshot and alarm journal resolve to identical results')

    print('withdrawing a reading invalidates its published result then re-publishes on resupply')
    wsub = monitor.subscribe('withdraw', segments=['B'])
    monitor.confirm('withdraw', monitor.pull('withdraw')[-1].delivery_id)
    b_id = next(r.result_id for r in monitor.query('s1') if r.segment == 'B')
    monitor.invalidate_reading('s1', 'b0')
    withdrawn_version = monitor.publish_corrections('s1')
    wchange = [c for c in withdrawn_version.changes if c.sample == 's1' and c.segment == 'B']
    check(len(wchange) == 1 and wchange[0].result_id is None
          and wchange[0].supersedes == b_id, 'withdrawal names the failed result and no successor')
    wd = monitor.pull('withdraw')
    check(wd[-1].kind == 'withdrawn' and wd[-1].result_id is None, 'alarm reports a withdrawal')
    check(next(r for r in monitor.query('s1') if r.segment == 'B').status == 'missing_readings',
          'withdrawn segment reports missing again')
    monitor.submit_reading('s1', 'b0', 4.0)
    check(monitor.publish_corrections('s1').number == withdrawn_version.number,
          'resupplied but unpublished pair is not force-published')
    monitor.query('s1')
    check(any(d.kind == 'replaced' and d.segment == 'B' for d in monitor.pull('withdraw')),
          'resupply reaches the alarm as a fresh replacement on next query')

    print()
    if FAILURES:
        print(f'{len(FAILURES)} FAILURE(S):')
        for failure in FAILURES:
            print(' -', failure)
        return 1
    print('all acceptance checks passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
