"""Deterministic end-to-end demonstration and canonical scenario factory.

Running ``python -B -m residueprism review`` executes the whole revision
protocol on hand-built jobs that cover all four release verdicts, the
positive-definite parameter response (affine *and* quadratic residuals),
station raw predictions with chained responses, missing/mixed/zero outcomes
and version-archive retention after a failed order.

The numeric expectations here are derived independently of the Jet2 engine
(explicit 2x2 normal equations and hand-derived quadratic derivatives); the
heavier randomized oracle and invariance suite live in
``tools/verify_review.py``.
"""

from __future__ import annotations

import json
import math

from .review_service import (
    ReviewService,
    run_heldout_station,
    run_job,
    review_duty,
)
from .review_protocol import PROTOCOL


def node(name, op, args=(), **extra):
    data = {'name': name, 'op': op, 'args': list(args)}
    data.update(extra)
    return data


# ---------------------------------------------------------------------------
# Canonical affine calibration job (positive definite, affine residuals)
# ---------------------------------------------------------------------------

AFFINE_JOB_ID = 'job-calib-affine'
AFFINE_VERSION = 'affine-v1'
AFFINE_X = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
AFFINE_TRUE_GAIN = 2.0
AFFINE_TRUE_BIAS = 1.0
AFFINE_WEIGHTS = (1.0, 2.0, 1.0, 3.0, 2.0, 1.0)
# sample_id -> delta applied to its observed y reading (revisions)
AFFINE_REVISIONS = {
    'c-1': 0.5,
    'c-3': -0.25,
    'c-4': 0.125,
}
AFFINE_HOLDOUT = (
    ('h-0', 0.5), ('h-1', 1.5), ('h-2', 2.25),
    ('h-3', -1.0), ('h-4', 3.0),
)


def affine_graph_spec():
    nodes = [node('gain', 'input'), node('bias', 'input')]
    outputs = []
    for i, x in enumerate(AFFINE_X):
        sid = f'c-{i}'
        nodes.append(node(f'x/{sid}', 'input'))
        nodes.append(node(f'y/{sid}', 'input'))
        nodes.append(node(f'gx/{sid}', 'mul', ('gain', f'x/{sid}')))
        nodes.append(node(f'gb/{sid}', 'add', (f'gx/{sid}', 'bias')))
        nodes.append(node(f'ny/{sid}', 'affine', (f'y/{sid}',), scale=-1.0))
        nodes.append(node(f'r/{sid}', 'add', (f'gb/{sid}', f'ny/{sid}')))
        outputs.append(f'r/{sid}')
    return {'nodes': nodes, 'outputs': outputs}


def affine_point(gain=AFFINE_TRUE_GAIN, bias=AFFINE_TRUE_BIAS, *, y_overrides=None):
    y_overrides = y_overrides or {}
    point = [gain, bias]
    for i, x in enumerate(AFFINE_X):
        sid = f'c-{i}'
        y = AFFINE_TRUE_GAIN * x + AFFINE_TRUE_BIAS
        if sid in y_overrides:
            y = y_overrides[sid]
        point.extend((x, y))
    return tuple(point)


def affine_revision_shards(*, partition=None, version=AFFINE_VERSION,
                           job_id=AFFINE_JOB_ID):
    """Build shards.

    ``partition`` maps station_id -> tuple of sample ids; the default splits
    the three revised samples across two stations.  Record/shard order is
    deterministic so the demo is reproducible.
    """
    if partition is None:
        partition = {
            'station-north': ('c-1', 'c-3'),
            'station-south': ('c-4',),
        }
    shards = []
    for shard_index, (station, sample_ids) in enumerate(partition.items()):
        records = []
        for sid in sample_ids:
            delta_y = AFFINE_REVISIONS[sid]
            i = int(sid.split('-')[1])
            old_y = AFFINE_TRUE_GAIN * AFFINE_X[i] + AFFINE_TRUE_BIAS
            records.append({
                'sample_id': sid,
                'changes': [{'input': f'y/{sid}', 'value': old_y + delta_y}],
            })
        shards.append({
            'shard_id': f'shard-{station}',
            'station_id': station,
            'job_id': job_id,
            'version': version,
            'records': records,
        })
    return shards


def affine_prediction_model(*, gain=AFFINE_TRUE_GAIN, bias=AFFINE_TRUE_BIAS,
                            version=AFFINE_VERSION, job_id=AFFINE_JOB_ID):
    graph = {'nodes': [
        node('gain', 'input'), node('bias', 'input'), node('x', 'input'),
        node('gx', 'mul', ('gain', 'x')),
        node('pred', 'add', ('gx', 'bias')),
    ], 'outputs': ['pred']}
    return {
        'job_id': job_id, 'version': version,
        'graph': graph,
        'point': [gain, bias, 0.0],
        'variables': ['gain', 'bias'],
        'prediction_outputs': ['pred'],
    }


def affine_heldout_batches(*, padding=True, reorder=False, split=False):
    samples = [{'sample_id': sid, 'inputs': {'x': x}} for sid, x in AFFINE_HOLDOUT]
    if reorder:
        samples = list(reversed(samples))
    batches = []
    if split:
        groups = [samples[:3], samples[3:]]
        stations = ['station-held-A', 'station-held-B']
        for k, group in enumerate(groups):
            if padding:
                pad = 2 if k == 0 else 3
                padded = group + [{'sample_id': None, 'inputs': {}, 'padded': True}
                                  for _ in range(pad)]
                mask = [True] * len(group) + [False] * pad
            else:
                padded, mask = group, [True] * len(group)
            batches.append({
                'batch_id': f'holdout-{k}', 'station_id': stations[k],
                'job_id': AFFINE_JOB_ID, 'version': AFFINE_VERSION,
                'samples': padded, 'mask': mask, 'pad_value': 0.0,
            })
    else:
        if padding:
            padded = samples + [
                {'sample_id': None, 'inputs': {}, 'padded': True},
                {'sample_id': 'pad-slot', 'inputs': {'x': 999.0}, 'padded': True},
            ]
            mask = [True] * len(samples) + [False, False]
        else:
            padded, mask = samples, [True] * len(samples)
        batches.append({
            'batch_id': 'holdout-main', 'station_id': 'station-held-east',
            'job_id': AFFINE_JOB_ID, 'version': AFFINE_VERSION,
            'samples': padded, 'mask': mask, 'pad_value': 0.0,
        })
    return batches


def affine_job_request(*, shards=None, batches=None, model=None, **kwargs):
    release = {
        'job_id': AFFINE_JOB_ID,
        'version': AFFINE_VERSION,
        'graph': affine_graph_spec(),
        'rows': [f'r/c-{i}' for i in range(len(AFFINE_X))],
        'variables': ['gain', 'bias'],
        'point': list(affine_point()),
        'weights': list(AFFINE_WEIGHTS),
        'loss': 0.0,
        'stop_status': 'stationary',
    }
    return {
        'protocol': PROTOCOL,
        'job_id': AFFINE_JOB_ID,
        'version': AFFINE_VERSION,
        'release': release,
        'revision_shards': affine_revision_shards() if shards is None else shards,
        'heldout_batches': affine_heldout_batches() if batches is None else batches,
        'prediction_model': model if model is not None else affine_prediction_model(),
        **kwargs,
    }


# ---------------------------------------------------------------------------
# Other verdict families (quadratic saddle / degenerate / non-stationary)
# ---------------------------------------------------------------------------

def saddle_release():
    """r = theta^2 - 4 + d at theta=0,d=0: stationary, exact H=-8."""
    graph = {'nodes': [
        node('theta', 'input'), node('d', 'input'),
        node('sq', 'square', ('theta',)),
        node('c4', 'constant', offset=-4.0),
        node('base', 'add', ('sq', 'c4')),
        node('r', 'add', ('base', 'd')),
    ], 'outputs': ['r']}
    return {
        'job_id': 'job-quad-saddle', 'version': 'saddle-v1',
        'graph': graph, 'rows': ['r'], 'variables': ['theta'],
        'point': [0.0, 0.0], 'weights': [1.0],
        'loss': 8.0, 'stop_status': 'stationary',
    }


def saddle_shards():
    return [{
        'shard_id': 'shard-saddle-1', 'station_id': 'station-quad',
        'job_id': 'job-quad-saddle', 'version': 'saddle-v1',
        'records': [{'sample_id': 'q-0',
                     'changes': [{'input': 'd', 'value': 0.7}]}],
    }]


def degenerate_release():
    """r = a + b - 2 + d at (1,1): H rank 1, PSD with a zero eigenvalue."""
    graph = {'nodes': [
        node('a', 'input'), node('b', 'input'), node('d', 'input'),
        node('ab', 'add', ('a', 'b')),
        node('c2', 'constant', offset=-2.0),
        node('base', 'add', ('ab', 'c2')),
        node('r', 'add', ('base', 'd')),
    ], 'outputs': ['r']}
    return {
        'job_id': 'job-degenerate', 'version': 'degen-v1',
        'graph': graph, 'rows': ['r'], 'variables': ['a', 'b'],
        'point': [1.0, 1.0, 0.0], 'weights': [1.0],
        'loss': 0.0, 'stop_status': 'stationary',
    }


def degenerate_shards():
    return [{
        'shard_id': 'shard-degen-1', 'station_id': 'station-degen',
        'job_id': 'job-degenerate', 'version': 'degen-v1',
        'records': [{'sample_id': 'd-0',
                     'changes': [{'input': 'd', 'delta': 0.2}]}],
    }]


def nonstationary_release():
    """The affine calibration published at a deliberately off-optimum point."""
    gain, bias = 0.3, -0.7
    point = affine_point(gain, bias)
    from .differentiate import residuals
    from .plan import compile_graph
    from .objective import objective
    graph = _graph_obj(affine_graph_spec())
    plan = compile_graph(graph, rows=[f'r/c-{i}' for i in range(len(AFFINE_X))],
                         variables=['gain', 'bias'])
    res = residuals(plan, point)
    loss = objective(res, AFFINE_WEIGHTS)
    return {
        'job_id': 'job-nonstationary', 'version': 'nonstat-v1',
        'graph': affine_graph_spec(),
        'rows': [f'r/c-{i}' for i in range(len(AFFINE_X))],
        'variables': ['gain', 'bias'],
        'point': list(point), 'weights': list(AFFINE_WEIGHTS),
        'loss': loss, 'stop_status': 'iteration_limit',
    }


def nonstationary_shards():
    return affine_revision_shards(job_id='job-nonstationary', version='nonstat-v1')


def quadratic_pd_job():
    """Crafted quadratic PD station with exact hand-derived response.

    r1 = theta^2 + d1 (weight 1), r2 = theta + d2 - 2 (weight 2).
    Release theta=1,d1=d2=0 is stationary: g = 1*1*2 + 2*(-1)*1 = 0 and
    H = 1*(2^2 + 1*2) + 2*(1^2) = 8.  With revision direction
    delta=(d1=0.3, d2=-0.1), g_lambda = 2*0.3 + 2*(-0.1) = 0.4 and
    theta' = -0.4/8 = -0.05.
    """
    release = {
        'job_id': 'job-quad-pd', 'version': 'quadpd-v1',
        'graph': {'nodes': [
            node('theta', 'input'), node('d1', 'input'), node('d2', 'input'),
            node('sq', 'square', ('theta',)),
            node('r1', 'add', ('sq', 'd1')),
            node('t2', 'add', ('theta', 'd2')),
            node('m2', 'constant', offset=-2.0),
            node('r2', 'add', ('t2', 'm2')),
        ], 'outputs': ['r1', 'r2']},
        'rows': ['r1', 'r2'], 'variables': ['theta'],
        'point': [1.0, 0.0, 0.0], 'weights': [1.0, 2.0],
        'loss': 0.5 * (1.0 ** 2 * 1.0 + (-1.0) ** 2 * 2.0),
        'stop_status': 'stationary',
        'predict_graph': {'nodes': [
            node('theta', 'input'), node('q', 'input'),
            node('sq', 'square', ('theta',)),
            node('pred', 'add', ('sq', 'q')),
        ], 'outputs': ['pred']},
        'prediction_outputs': ['pred'],
        'prediction_variables': ['theta'],
    }
    shards = [{
        'shard_id': 'shard-qpd', 'station_id': 'station-qpd',
        'job_id': 'job-quad-pd', 'version': 'quadpd-v1',
        'records': [
            {'sample_id': 'q-1', 'changes': [{'input': 'd1', 'delta': 0.3}]},
            {'sample_id': 'q-2', 'changes': [{'input': 'd2', 'delta': -0.1}]},
        ],
    }]
    batch = {
        'batch_id': 'qhold', 'station_id': 'station-qhold',
        'job_id': 'job-quad-pd', 'version': 'quadpd-v1',
        'samples': [{'sample_id': 'qh-0', 'inputs': {'q': 0.0}},
                    {'sample_id': 'qh-1', 'inputs': {'q': 0.5}}],
        'mask': [True, True],
    }
    return {'release': release, 'shards': shards, 'batch': batch}


def _graph_obj(spec):
    from .review_protocol import graph_from_spec
    return graph_from_spec(spec)


# ---------------------------------------------------------------------------
# Independent explicit reference for the affine family
# ---------------------------------------------------------------------------

def affine_reference_response():
    """2x2 normal-equation reference assembled straight from the model."""
    xs = AFFINE_X
    w = AFFINE_WEIGHTS
    delta_y = {sid: d for sid, d in AFFINE_REVISIONS.items()}
    # q_i = d r_i / d lambda at release for the aggregated y revisions.
    q = []
    for i in range(len(xs)):
        sid = f'c-{i}'
        q.append(-delta_y.get(sid, 0.0))  # dr/dy = -1
    # H = A^T W A with A rows (x_i, 1); g_lambda = A^T W q.
    h00 = math.fsum(w[i] * xs[i] ** 2 for i in range(len(xs)))
    h01 = math.fsum(w[i] * xs[i] for i in range(len(xs)))
    h11 = math.fsum(w[i] for i in range(len(xs)))
    gl0 = math.fsum(w[i] * xs[i] * q[i] for i in range(len(xs)))
    gl1 = math.fsum(w[i] * q[i] for i in range(len(xs)))
    det = h00 * h11 - h01 * h01
    # Solve H theta' = -g_lambda via exact 2x2 inverse.
    dg = (h11 * (-gl0) - h01 * (-gl1)) / det
    db = (-h01 * (-gl0) + h00 * (-gl1)) / det
    return (dg, db)


# ---------------------------------------------------------------------------
# Demo execution with assertions
# ---------------------------------------------------------------------------

def _check(checks, name, condition, detail=''):
    checks.append({'name': name, 'ok': bool(condition), 'detail': detail})
    if not condition:
        raise AssertionError(f'{name} failed: {detail}')


def demo_report():
    checks = []

    # 1) Full canonical affine job through the one-shot orchestrator.
    job = run_job(affine_job_request())
    duty = job['duty']
    _check(checks, 'affine verdict PD', duty['verdict'] == 'positive_definite',
           duty['verdict'])
    _check(checks, 'affine response available',
           duty['parameter_response_status'] == 'available',
           duty['parameter_response_status'])
    expected_resp = affine_reference_response()
    got_resp = tuple(duty['parameter_response'])
    err = max(abs(a - b) for a, b in zip(got_resp, expected_resp))
    _check(checks, 'affine parameter response vs explicit 2x2 reference',
           err < 1e-12, f'got={got_resp} expected={expected_resp} err={err:.3e}')
    _check(checks, 'affine zero flag false', duty['zero_response'] is False)

    # Station outputs: identity/mask preservation and chained responses.
    stations = job['stations']
    _check(checks, 'one station report', len(stations) == 1)
    st = stations[0]
    _check(checks, 'mask preserved', st['mask'] == [True] * 5 + [False, False],
           str(st['mask']))
    ids = [item['sample_id'] for item in st['items']]
    _check(checks, 'identity order preserved',
           ids == ['h-0', 'h-1', 'h-2', 'h-3', 'h-4', None, 'pad-slot'], str(ids))
    valid = [item for item in st['items'] if item['valid']]
    for item, (sid, x) in zip(valid, AFFINE_HOLDOUT, strict=True):
        pred_expected = AFFINE_TRUE_GAIN * x + AFFINE_TRUE_BIAS
        _check(checks, f'prediction {sid}',
               abs(item['prediction'] - pred_expected) < 1e-12,
               f"{item['prediction']} vs {pred_expected}")
        dg, db = expected_resp
        resp_expected = x * dg + db
        _check(checks, f'prediction response {sid}',
               item['response'] is not None and abs(item['response'] - resp_expected) < 1e-12,
               f"{item['response']} vs {resp_expected}")
        _check(checks, f'response status {sid}',
               item['response_status'] == 'available')
    padded = [item for item in st['items'] if not item['valid']]
    _check(checks, 'padded slots null',
           all(item['prediction'] is None and item['response'] is None
               for item in padded))

    # 2) Other three verdicts.
    saddle = review_duty(saddle_release(), saddle_shards())
    _check(checks, 'saddle verdict negative',
           saddle.verdict == 'negative_curvature', saddle.verdict)
    _check(checks, 'saddle no response',
           saddle.parameter_response_status == 'not_delivered'
           and saddle.parameter_response is None)
    degen = review_duty(degenerate_release(), degenerate_shards())
    _check(checks, 'degenerate verdict', degen.verdict == 'degenerate',
           f'{degen.verdict} eig={degen.eigenvalues}')
    _check(checks, 'degenerate eigenvalues',
           any(abs(v) < 1e-12 for v in degen.eigenvalues)
           and max(degen.eigenvalues) > 1.0, str(degen.eigenvalues))
    nonstat = review_duty(nonstationary_release(), nonstationary_shards())
    _check(checks, 'non-stationary verdict',
           nonstat.verdict == 'non_stationary',
           f'{nonstat.verdict} gnorm={nonstat.gradient_norm}')
    _check(checks, 'non-stationary gradient clear',
           nonstat.gradient_norm > 1.0, str(nonstat.gradient_norm))

    # Station still delivers raw predictions when the response is pending.
    pred_model_off = affine_prediction_model(gain=0.3, bias=-0.7,
                                             version='nonstat-v1',
                                             job_id='job-nonstationary')
    off_batch = affine_heldout_batches()[0]
    off_batch['version'] = 'nonstat-v1'
    off_report = run_heldout_station(pred_model_off, nonstat, off_batch)
    off_valid = [it for it in off_report.items if it['valid']]
    _check(checks, 'pending-response raw predictions delivered',
           off_report.prediction_status == 'ok' and len(off_valid) == 5
           and abs(off_valid[0]['prediction'] - (0.3 * 0.5 - 0.7)) < 1e-12)
    _check(checks, 'pending response marked unavailable',
           off_report.prediction_response_status == 'not_delivered'
           and all(it['response'] is None for it in off_valid),
           off_report.prediction_response_status)

    # 3) Quadratic PD response including r*R and mixed terms.
    qj = quadratic_pd_job()
    qduty = review_duty(qj['release'], qj['shards'])
    _check(checks, 'quadratic PD verdict', qduty.verdict == 'positive_definite',
           f'{qduty.verdict} H eig={qduty.eigenvalues}')
    _check(checks, 'quadratic PD response exact',
           qduty.parameter_response is not None
           and abs(qduty.parameter_response[0] - (-0.05)) < 1e-12,
           str(qduty.parameter_response))
    qstation = run_heldout_station(
        {'job_id': qj['release']['job_id'], 'version': qj['release']['version'],
         'graph': qj['release']['predict_graph'],
         'point': [1.0, 0.0], 'variables': ['theta'],
         'prediction_outputs': ['pred']},
        qduty, qj['batch'])
    # predictor pred = theta^2 + q at theta'= -0.05 -> response = 2*theta0*theta' = -0.1
    qitems = [it for it in qstation.items if it['valid']]
    _check(checks, 'quadratic prediction raw',
           abs(qitems[0]['prediction'] - 1.0) < 1e-12
           and abs(qitems[1]['prediction'] - 1.5) < 1e-12,
           str([it['prediction'] for it in qitems]))
    _check(checks, 'quadratic prediction response',
           abs(qitems[0]['response'] - (-0.1)) < 1e-12
           and abs(qitems[1]['response'] - (-0.1)) < 1e-12,
           str([it['response'] for it in qitems]))

    # 4) Missing materials / mixed version / legal zero are distinct.
    missing = review_duty(affine_job_request()['release'],
                          affine_revision_shards(partition={'station-north': ('c-1', 'c-3')}),
                          expected_stations=['station-north', 'station-south'])
    _check(checks, 'missing materials distinguishable',
           missing.review_status == 'missing_materials'
           and missing.parameter_response_status == 'missing_materials'
           and missing.parameter_response is None
           and missing.verdict == 'positive_definite'
           and any(m['identifier'] == 'station-south' for m in missing.missing))

    mixed = review_duty(affine_job_request()['release'],
                        affine_revision_shards(version='affine-v0'))
    _check(checks, 'mixed version distinguishable',
           mixed.review_status == 'version_mismatch'
           and mixed.parameter_response_status == 'version_mismatch'
           and mixed.parameter_response is None
           and mixed.version_issues[0]['actual_version'] == 'affine-v0')

    zero = review_duty(affine_job_request()['release'], [])
    _check(checks, 'legal zero response delivered',
           zero.parameter_response_status == 'available'
           and zero.parameter_response == (0.0, 0.0)
           and zero.zero_response is True,
           str(zero.parameter_response))

    # 5) Archive: a failed later order leaves the old version reviewable.
    service = ReviewService()
    v1_release = affine_job_request()['release']
    service.publish_release(v1_release, order_id='order-v1-publish')
    first = service.review(AFFINE_JOB_ID, AFFINE_VERSION, affine_revision_shards())
    first_response = tuple(first.parameter_response)
    failed_publish = service.process_order(
        {'order_id': 'order-bad', 'kind': 'publish',
         'release': {'job_id': AFFINE_JOB_ID, 'version': 'affine-v2-bad',
                     'graph': {'nodes': []}, 'point': []}})
    _check(checks, 'bad order recorded failed', failed_publish['status'] == 'failed')
    conflict = service.process_order(
        {'order_id': 'order-conflict', 'kind': 'publish',
         'release': {**v1_release, 'weights': [0.1] * 6}})
    _check(checks, 'immutable version conflict failed', conflict['status'] == 'failed')
    second = service.review(AFFINE_JOB_ID, AFFINE_VERSION, affine_revision_shards())
    _check(checks, 'old version still reviewable after failures',
           tuple(second.parameter_response) == first_response
           and second.verdict == 'positive_definite')
    _check(checks, 'versions retained',
           service.archive.versions(AFFINE_JOB_ID) == (AFFINE_VERSION,))

    return {
        'protocol': PROTOCOL,
        'demo': 'residueprism.review',
        'checks_passed': len(checks),
        'checks_failed': 0,
        'checks': checks,
        'affine_job': job,
        'classifications': {
            'saddle': _verdict_summary(saddle),
            'degenerate': _verdict_summary(degen),
            'non_stationary': _verdict_summary(nonstat),
        },
        'quadratic_pd': qduty.to_dict(),
        'error_cases': {
            'missing_materials': missing.to_dict(),
            'version_mismatch': mixed.to_dict(),
            'zero_response': zero.to_dict(),
        },
        'archive_retention': {
            'first_response': list(first_response),
            'after_failure_response': list(second.parameter_response),
            'orders': service.archive.orders,
        },
    }


def _verdict_summary(report):
    return {
        'verdict': report.verdict,
        'verdict_label_cn': report.verdict_label_cn,
        'gradient_norm': report.gradient_norm,
        'eigenvalues': list(report.eigenvalues),
        'rank': report.rank,
        'parameter_response_status': report.parameter_response_status,
    }


def demo_json():
    return json.dumps(demo_report(), ensure_ascii=False, allow_nan=False, indent=2)


def main(argv=None):
    report = demo_report()
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    return 0
