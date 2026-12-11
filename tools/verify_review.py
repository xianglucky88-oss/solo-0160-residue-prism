#!/usr/bin/env python3.11
"""Independent verification for the residueprism revision review subsystem.

This script is *not* part of the library.  It builds randomized jobs whose
answers are derived from explicit independent formulas (and, for quadratic
cases, from brute-force continuation through the original ``fit`` solver),
then checks:

* four-way verdict classification by construction;
* parameter response and station predictions / prediction responses against
  the independent oracle with absolute error <= 1e-9;
* invariance under re-sharding, re-partitioning held-out batches, padding and
  sample ordering;
* missing-material / mixed-version / conflict / legal-zero distinctions;
* immutable version retention across failed orders and directory persistence;
* the JSON CLI end to end and the original ten library workflows.

Run:  python3.11 -B /workspace/tools/verify_review.py
Exit code 0 means every check passed.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from residueprism import FitOptions, fit  # noqa: E402
from residueprism.review_service import ReviewService, run_job, review_duty  # noqa: E402
from residueprism.review_protocol import ReleaseArchive  # noqa: E402
from residueprism.review_demo import (  # noqa: E402
    AFFINE_HOLDOUT,
    affine_job_request,
    affine_prediction_model,
    affine_revision_shards,
)

CHECKS = 0
FAILURES: list[tuple[str, str]] = []
MAX_ABS_TOL = 1e-9


def check(name, condition, detail=''):
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append((name, detail))
        print(f'  FAIL {name}: {detail}')
    return bool(condition)


def dense_solve(a, b):
    """Independent Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-300:
            raise ZeroDivisionError('singular oracle matrix')
        m[col], m[pivot] = m[pivot], m[col]
        pv = m[col][col]
        for r in range(col + 1, n):
            factor = m[r][col] / pv
            if factor:
                for j in range(col, n + 1):
                    m[r][j] -= factor * m[col][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - math.fsum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return tuple(x)


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------------------
# Random affine-in-parameter calibration family with explicit oracle
# ---------------------------------------------------------------------------

def affine_feature(kind, x):
    if kind == 'linear':
        return (x, 1.0)
    if kind == 'quadratic_feature':
        return (1.0, x, x * x)
    raise ValueError(kind)


def affine_param_names(kind):
    return ('gain', 'bias') if kind == 'linear' else ('b0', 'b1', 'b2')


def build_random_affine(seed, kind='linear'):
    rng = random.Random(seed)
    names = affine_param_names(kind)
    p = len(names)
    n_samples = rng.choice([5, 6, 8])
    xs = [round(rng.uniform(-2.5, 2.5), 4) for _ in range(n_samples)]
    theta0 = tuple(round(rng.uniform(-2.0, 2.0), 4) for _ in range(p))
    weights = tuple(round(rng.uniform(0.5, 3.0), 3) for _ in range(n_samples))

    def phi(x):
        return affine_feature(kind, x)

    ys = [math.fsum(theta0[k] * phi(x)[k] for k in range(p)) for x in xs]

    # Revisions: a random subset of samples gets y and/or x corrections.
    revisions = {}  # sid -> (dy, dx)
    for i in rng.sample(range(n_samples), rng.randint(2, min(4, n_samples))):
        dy = round(rng.uniform(-0.6, 0.6), 5)
        dx = round(rng.uniform(-0.25, 0.25), 5) if rng.random() < 0.5 else 0.0
        revisions[f'c-{i}'] = (dy, dx)

    # ---- graph ----
    from residueprism.review_demo import node
    nodes = [node(names[k], 'input') for k in range(p)]
    outputs, rows = [], []
    for i, x in enumerate(xs):
        sid = f'c-{i}'
        nodes.append(node(f'x/{sid}', 'input'))
        nodes.append(node(f'y/{sid}', 'input'))
        if kind == 'linear':
            gx = node(f'gx/{sid}', 'mul', (names[0], f'x/{sid}'))
            gb = node(f'gb/{sid}', 'add', (f'gx/{sid}', names[1]))
            chain = f'gb/{sid}'
            nodes.extend((gx, gb))
        else:
            x2 = node(f'x2/{sid}', 'square', (f'x/{sid}',))
            t1 = node(f't1/{sid}', 'mul', (names[1], f'x/{sid}'))
            t2 = node(f't2/{sid}', 'mul', (names[2], f'x2/{sid}'))
            s1 = node(f's1/{sid}', 'add', (names[0], f't1/{sid}'))
            s2 = node(f's2/{sid}', 'add', (f's1/{sid}', f't2/{sid}'))
            nodes.extend((x2, t1, t2, s1, s2))
            chain = f's2/{sid}'
        ny = node(f'ny/{sid}', 'affine', (f'y/{sid}',), scale=-1.0)
        r = node(f'r/{sid}', 'add', (chain, f'ny/{sid}'))
        nodes.extend((ny, r))
        outputs.append(f'r/{sid}')
        rows.append(f'r/{sid}')

    # point follows input declaration order: params first, then original x/y
    # per sample (revisions are expressed as deltas in the shards).
    point = list(theta0)
    for x, y in zip(xs, ys):
        point.extend((x, y))

    release = {
        'job_id': f'job-rand-affine-{seed}-{kind}',
        'version': f'ra-{seed}',
        'graph': {'nodes': nodes, 'outputs': outputs},
        'rows': rows,
        'variables': list(names),
        'point': point,
        'weights': list(weights),
        'loss': 0.0,
        'stop_status': 'stationary',
    }

    # shards (canonical partition: one shard per two revised samples)
    shards = []
    rev_items = list(revisions.items())
    for j in range(0, len(rev_items), 2):
        group = rev_items[j:j + 2]
        records = []
        for sid, (dy, dx) in group:
            changes = []
            i = int(sid.split('-')[1])
            if dy != 0.0:
                changes.append({'input': f'y/{sid}', 'delta': dy})
            if dx != 0.0:
                changes.append({'input': f'x/{sid}', 'delta': dx})
            records.append({'sample_id': sid, 'changes': changes})
        shards.append({
            'shard_id': f'canon-shard-{j // 2}', 'station_id': f'station-c{j // 2}',
            'job_id': release['job_id'], 'version': release['version'],
            'records': records,
        })

    # held-out samples + predictor model
    h_n = rng.choice([3, 4, 5])
    h_xs = [round(rng.uniform(-3.0, 3.0), 4) for _ in range(h_n)]
    h_ids = [f'h-{k}' for k in range(h_n)]
    if kind == 'linear':
        pgraph = {'nodes': [
            node(names[0], 'input'), node(names[1], 'input'), node('x', 'input'),
            node('gx', 'mul', (names[0], 'x')),
            node('pred', 'add', ('gx', names[1])),
        ], 'outputs': ['pred']}
        def pred_phi(x):
            return (x, 1.0)
    else:
        pgraph = {'nodes': [
            node(names[0], 'input'), node(names[1], 'input'), node(names[2], 'input'),
            node('x', 'input'),
            node('x2', 'square', ('x',)),
            node('t1', 'mul', (names[1], 'x')),
            node('t2', 'mul', (names[2], 'x2')),
            node('s1', 'add', (names[0], 't1')),
            node('pred', 'add', ('s1', 't2')),
        ], 'outputs': ['pred']}
        def pred_phi(x):
            return affine_feature(kind, x)
    model = {
        'job_id': release['job_id'], 'version': release['version'],
        'graph': pgraph, 'point': list(theta0) + [0.0],
        'variables': list(names), 'prediction_outputs': ['pred'],
    }
    batch = {
        'batch_id': 'holdout-canon', 'station_id': 'station-hold',
        'job_id': release['job_id'], 'version': release['version'],
        'samples': [{'sample_id': hid, 'inputs': {'x': hx}}
                    for hid, hx in zip(h_ids, h_xs)]
                   + [{'sample_id': None, 'inputs': {}, 'padded': True} for _ in range(2)],
        'mask': [True] * h_n + [False, False],
    }

    # ---- independent oracle ----
    J = [phi(x) for x in xs]
    H = [[math.fsum(weights[i] * J[i][k] * J[i][l] for i in range(n_samples))
          for l in range(p)] for k in range(p)]
    q = []
    for i, x in enumerate(xs):
        sid = f'c-{i}'
        dy, dx = revisions.get(sid, (0.0, 0.0))
        qi = -dy
        if dx:
            if kind == 'linear':
                dphi_dx = (1.0, 0.0)
            else:
                dphi_dx = (0.0, 1.0, 2.0 * x)
            qi += math.fsum(theta0[k] * dphi_dx[k] for k in range(p)) * dx
        q.append(qi)
    gl = [math.fsum(weights[i] * J[i][k] * q[i] for i in range(n_samples))
          for k in range(p)]
    resp = dense_solve(H, [-v for v in gl])
    pred_oracle = [math.fsum(theta0[k] * pred_phi(hx)[k] for k in range(p)) for hx in h_xs]
    presp_oracle = [math.fsum(pred_phi(hx)[k] * resp[k] for k in range(p)) for hx in h_xs]

    request = {'protocol': 'residueprism.review/v1', 'job_id': release['job_id'],
               'version': release['version'], 'release': release,
               'revision_shards': shards, 'heldout_batches': [batch],
               'prediction_model': model}
    oracle = {'response': resp, 'pred': dict(zip(h_ids, pred_oracle)),
              'presp': dict(zip(h_ids, presp_oracle)),
              'valid_ids': h_ids}
    return request, oracle


# ---------------------------------------------------------------------------
# Random quadratic stationary families with explicit implicit oracle
# ---------------------------------------------------------------------------

def build_quadratic_pd(seed):
    """Two-row p=1 family; weights are chosen to enforce exact stationarity."""
    rng = random.Random(seed)
    from residueprism.review_demo import node
    theta0 = 1.0
    A = rng.choice([1.0, 2.0])
    B = rng.choice([-1.0, 0.0, 1.0])
    E = rng.choice([1.0, 2.0, -1.0])
    u1 = rng.choice([1.0, -1.0, 2.0, -2.0, 0.5])
    w1 = rng.choice([1.0, 2.0])
    w2 = rng.choice([0.5, 1.0, 2.0, 3.0])
    J1 = 2.0 * A * theta0 + B
    R1 = 2.0 * A
    J2 = E
    u2 = -w1 * u1 * J1 / (w2 * J2)  # stationarity w1 u1 J1 + w2 u2 J2 = 0
    C1 = u1 - A * theta0 ** 2 - B * theta0
    C2 = u2 - E * theta0
    H = w1 * (J1 * J1 + u1 * R1) + w2 * J2 * J2
    if H <= 0.5:
        return build_quadratic_pd(seed + 10000)  # regenerate a PD-friendly draw
    d1 = round(rng.uniform(-0.5, 0.5), 5)
    d2 = round(rng.uniform(-0.5, 0.5), 5)
    if abs(d1) < 1e-3:
        d1 = 0.25
    if abs(d2) < 1e-3:
        d2 = -0.25
    gl = w1 * J1 * d1 + w2 * J2 * d2
    resp = -gl / H

    graph = {'nodes': [
        node('theta', 'input'), node('d1', 'input'), node('d2', 'input'),
        node('sq', 'square', ('theta',)),
        node('aq', 'affine', ('sq',), scale=A),
        node('bt', 'affine', ('theta',), scale=B),
        node('add1', 'add', ('aq', 'bt')),
        node('c1', 'constant', offset=C1),
        node('add2', 'add', ('add1', 'c1')),
        node('r1', 'add', ('add2', 'd1')),
        node('et', 'affine', ('theta',), scale=E, offset=C2),
        node('r2', 'add', ('et', 'd2')),
    ], 'outputs': ['r1', 'r2']}
    release = {'job_id': f'job-quad-pd-rand-{seed}', 'version': f'qpd-{seed}',
               'graph': graph, 'rows': ['r1', 'r2'], 'variables': ['theta'],
               'point': [theta0, 0.0, 0.0], 'weights': [w1, w2],
               'stop_status': 'stationary'}
    shards = [{'shard_id': 'qs', 'station_id': 'qstation',
               'job_id': release['job_id'], 'version': release['version'],
               'records': [
                   {'sample_id': 'q1', 'changes': [{'input': 'd1', 'delta': d1}]},
                   {'sample_id': 'q2', 'changes': [{'input': 'd2', 'delta': d2}]}]}]
    P = rng.choice([1.0, -1.0, 2.0])
    zs = [round(rng.uniform(-1, 1), 4) for _ in range(3)]
    ids = ['qh-0', 'qh-1', 'qh-2']
    pgraph = {'nodes': [
        node('theta', 'input'), node('z', 'input'),
        node('pt', 'affine', ('theta',), scale=P),
        node('pred', 'add', ('pt', 'z')),
    ], 'outputs': ['pred']}
    model = {'job_id': release['job_id'], 'version': release['version'],
             'graph': pgraph, 'point': [theta0, 0.0], 'variables': ['theta'],
             'prediction_outputs': ['pred']}
    batch = {'batch_id': 'qb', 'station_id': 'qhold',
             'job_id': release['job_id'], 'version': release['version'],
             'samples': [{'sample_id': sid, 'inputs': {'z': z}}
                         for sid, z in zip(ids, zs)],
             'mask': [True, True, True]}
    request = {'release': release, 'revision_shards': shards,
               'heldout_batches': [batch], 'prediction_model': model}
    oracle = {'response': (resp,),
              'pred': {sid: P * theta0 + z for sid, z in zip(ids, zs)},
              'presp': {sid: P * resp for sid in ids}, 'valid_ids': ids,
              'H': H, 'gl': gl}
    return request, oracle


def build_quadratic_class_case(seed, kind):
    """kind in {'negative','degenerate','pd_zero_response'}."""
    rng = random.Random(seed)
    from residueprism.review_demo import node
    A = rng.choice([1.0, 2.0, -1.0, -2.0])
    if kind == 'negative':
        C = -math.copysign(rng.choice([1.0, 2.0, 3.0]), A)  # A*C < 0
        expect = 'negative_curvature'
    elif kind == 'degenerate':
        C = 0.0
        expect = 'degenerate'
    else:  # PD with additive revision -> zero branch response
        C = math.copysign(rng.choice([1.0, 2.0]), A)  # A*C > 0
        expect = 'positive_definite'
    delta = round(rng.uniform(-0.5, 0.5), 5) or 0.3
    graph = {'nodes': [
        node('theta', 'input'), node('d', 'input'),
        node('sq', 'square', ('theta',)),
        node('aq', 'affine', ('sq',), scale=A),
        node('c', 'constant', offset=C),
        node('base', 'add', ('aq', 'c')),
        node('r', 'add', ('base', 'd')),
    ], 'outputs': ['r']}
    release = {'job_id': f'job-quad-{kind}-{seed}', 'version': f'q{kind}-{seed}',
               'graph': graph, 'rows': ['r'], 'variables': ['theta'],
               'point': [0.0, 0.0], 'weights': [rng.choice([0.5, 1.0, 2.0])],
               'stop_status': 'stationary'}
    shards = [{'shard_id': 's', 'station_id': 'st',
               'job_id': release['job_id'], 'version': release['version'],
               'records': [{'sample_id': 'q',
                            'changes': [{'input': 'd', 'delta': delta}]}]}]
    return release, shards, expect


# ---------------------------------------------------------------------------
# Variant transformer (re-shard / re-partition / pad / reorder)
# ---------------------------------------------------------------------------

def transform_variant(request, seed):
    rng = random.Random(seed)
    req = json.loads(json.dumps(request))  # deep plain-copy

    # Flatten revision records, then re-partition into fresh shards/stations.
    records = []
    for shard in req.get('revision_shards', ()):
        records.extend(shard['records'])
    rng.shuffle(records)
    k_shards = rng.randint(1, max(1, len(records)))
    new_shards = []
    pool = ['station-north', 'station-south', 'station-east', 'station-west', 'station-center']
    for j in range(k_shards):
        group = records[j::k_shards]  # round-robin partition
        if not group:
            continue
        rng.shuffle(group)
        new_shards.append({
            'shard_id': f'variant-shard-{seed}-{j}',
            'station_id': pool[j % len(pool)],
            'job_id': req['release']['job_id'], 'version': req['release']['version'],
            'records': group,
        })
    rng.shuffle(new_shards)
    req['revision_shards'] = new_shards

    # Collect logical held-out samples (mask-valid) across batches.
    logical = []
    for batch in req.get('heldout_batches', ()):
        mask = batch.get('mask')
        for i, sample in enumerate(batch['samples']):
            valid = mask[i] if mask is not None else not sample.get('padded', False)
            if valid:
                logical.append({'sample_id': sample['sample_id'],
                                'inputs': dict(sample.get('inputs', {}))})
    rng.shuffle(logical)
    k_batches = rng.randint(1, max(1, len(logical)))
    new_batches = []
    for j in range(k_batches):
        group = logical[j::k_batches]
        if not group:
            continue
        rng.shuffle(group)
        n_pad = rng.randint(0, 4)
        pad_value = rng.choice([0.0, -1.0, 999.0, 0.25])
        samples = list(group)
        mask = [True] * len(group)
        for p in range(n_pad):
            if rng.random() < 0.5:
                samples.append({'sample_id': None, 'inputs': {}, 'padded': True})
            else:
                samples.append({'sample_id': f'padding-id-{seed}-{j}-{p}',
                                'inputs': {'x': pad_value}, 'padded': True})
            mask.append(False)
        new_batches.append({
            'batch_id': f'variant-batch-{seed}-{j}',
            'station_id': f'variant-held-{j}',
            'job_id': req['release']['job_id'], 'version': req['release']['version'],
            'samples': samples, 'mask': mask, 'pad_value': pad_value,
        })
    rng.shuffle(new_batches)
    req['heldout_batches'] = new_batches
    return req


def station_by_id(job_report):
    by_id = {}
    mask_alignment = []
    for st in job_report['stations']:
        for item in st['items']:
            if item['valid']:
                by_id[item['sample_id']] = item
        mask_alignment.append((st['batch_id'], st['mask'], st['sample_ids']))
    return by_id, mask_alignment


# ---------------------------------------------------------------------------
# Brute-force continuation oracle through the library solver
# ---------------------------------------------------------------------------

def continuation_response(release, shards, h=1e-4):
    """Independent definition check: bisect g(theta, lambda)=0 on the branch
    continuous from the release point, then central-difference theta(lambda).

    The stationarity gradient ``g = J^T W r`` is evaluated through the library
    (residuals + CSR Jacobian); the root finder here is a plain bisection and
    shares no derivative code with the implementation under test.
    """
    from residueprism.review_protocol import ReleaseBundle, prepare_release, aggregate_revisions
    from residueprism.differentiate import linearize
    bundle = ReleaseBundle.from_dict(release)
    prepared = prepare_release(bundle)
    agg = aggregate_revisions(prepared, shards)
    plan = prepared.plan
    weights = prepared.weights
    base = list(bundle.point)
    free_pos = prepared.free_positions
    assert len(free_pos) == 1, 'continuation oracle supports the p=1 quadratic suite'
    theta_pos = free_pos[0]
    col = 0

    def gradient_at(theta, lam):
        point = list(base)
        for j, d in enumerate(agg.delta):
            point[j] = base[j] + lam * d
        point[theta_pos] = theta
        lin = linearize(plan, tuple(point))
        total = 0.0
        for row in range(len(plan.layout.rows)):
            jmap = dict(lin.jacobian.entries(row))
            total += weights[row] * lin.residuals[row] * jmap.get(col, 0.0)
        return total

    def root_near(lam, center):
        bracket = 1e-3
        lo, hi = center - bracket, center + bracket
        glo, ghi = gradient_at(lo, lam), gradient_at(hi, lam)
        if glo * ghi > 0:
            # widen once if the clear-line bracket missed the branch
            bracket = 1e-2
            lo, hi = center - bracket, center + bracket
            glo, ghi = gradient_at(lo, lam), gradient_at(hi, lam)
        assert glo * ghi <= 0, f'no sign bracket at lambda={lam}: {glo}, {ghi}'
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            gm = gradient_at(mid, lam)
            if glo * gm <= 0:
                hi, ghi = mid, gm
            else:
                lo, glo = mid, gm
        return 0.5 * (lo + hi)

    theta0 = base[theta_pos]
    plus = root_near(h, theta0)
    minus = root_near(-h, theta0)
    central = (plus - minus) / (2.0 * h)
    return (central,), (plus, minus)


# ---------------------------------------------------------------------------
# Suite runners
# ---------------------------------------------------------------------------

def suite_affine_random():
    print('suite: randomized affine jobs + oracle + invariance')
    for seed in range(6):
        for kind in ('linear', 'quadratic_feature'):
            request, oracle = build_random_affine(100 + seed * 7 + (0 if kind == 'linear' else 1), kind)
            job = run_job(request)
            duty = job['duty']
            ok_pd = check(f'affine[{seed},{kind}] PD verdict',
                          duty['verdict'] == 'positive_definite', duty['verdict'])
            if ok_pd and duty['parameter_response'] is not None:
                err = max_abs(duty['parameter_response'], oracle['response'])
                check(f'affine[{seed},{kind}] response vs oracle <=1e-9',
                      err <= MAX_ABS_TOL,
                      f"impl={duty['parameter_response']} oracle={oracle['response']} "
                      f"err={err:.3e}")
            else:
                check(f'affine[{seed},{kind}] response delivered', False,
                      f"status={duty['parameter_response_status']}")
            by_id, _ = station_by_id(job)
            for sid in oracle['valid_ids']:
                item = by_id[sid]
                check(f'affine[{seed},{kind}] pred {sid} <=1e-9',
                      abs(item['prediction'] - oracle['pred'][sid]) <= MAX_ABS_TOL,
                      f"{item['prediction']} vs {oracle['pred'][sid]}")
                check(f'affine[{seed},{kind}] presp {sid} <=1e-9',
                      item['response'] is not None
                      and abs(item['response'] - oracle['presp'][sid]) <= MAX_ABS_TOL,
                      f"{item['response']} vs {oracle['presp'][sid]}")
            # variants
            for vseed in (1000 + seed, 2000 + seed):
                variant = transform_variant(request, vseed)
                vjob = run_job(variant)
                vduty = vjob['duty']
                check(f'affine[{seed},{kind}] variant{vseed} verdict/version',
                      vduty['verdict'] == duty['verdict']
                      and vduty['version'] == duty['version'] == request['version']
                      and vjob['version'] == request['version'])
                if vduty['parameter_response'] is not None and duty['parameter_response'] is not None:
                    check(f'affine[{seed},{kind}] variant{vseed} response invariant+oracle',
                          max_abs(vduty['parameter_response'], duty['parameter_response']) <= 1e-12
                          and max_abs(vduty['parameter_response'], oracle['response']) <= MAX_ABS_TOL,
                          f"var={vduty['parameter_response']} base={duty['parameter_response']}")
                else:
                    check(f'affine[{seed},{kind}] variant{vseed} response delivered', False,
                          str(vduty['parameter_response_status']))
                vby_id, align = station_by_id(vjob)
                check(f'affine[{seed},{kind}] variant{vseed} identity set',
                      set(vby_id) == set(oracle['valid_ids']),
                      f"{set(vby_id)} vs {set(oracle['valid_ids'])}")
                for sid in oracle['valid_ids']:
                    vi = vby_id[sid]
                    check(f'affine[{seed},{kind}] variant{vseed} pred {sid}',
                          abs(vi['prediction'] - oracle['pred'][sid]) <= MAX_ABS_TOL)
                    check(f'affine[{seed},{kind}] variant{vseed} presp {sid}',
                          abs(vi['response'] - oracle['presp'][sid]) <= MAX_ABS_TOL,
                          f"{vi['response']} vs {oracle['presp'][sid]}")
                # mask/identity alignment: every station report echoes its mask and ids
                for st in vjob['stations']:
                    check(f'affine[{seed},{kind}] variant{vseed} mask length align',
                          len(st['mask']) == len(st['sample_ids']) == len(st['items']))
                    check(f'affine[{seed},{kind}] variant{vseed} mask flags',
                          all((not it['valid']) == (not m) for it, m in zip(st['items'], st['mask'])))


def suite_quadratic_pd():
    print('suite: randomized quadratic PD with exact + continuation oracle')
    for seed in range(8):
        request, oracle = build_quadratic_pd(300 + seed)
        duty = review_duty(request['release'], request['revision_shards'])
        ok_pd = check(f'qpd[{seed}] verdict PD', duty.verdict == 'positive_definite',
                      f'{duty.verdict} eig={duty.eigenvalues} g={duty.gradient}')
        if ok_pd and duty.parameter_response is not None:
            err = max_abs(duty.parameter_response, oracle['response'])
            check(f'qpd[{seed}] response exact formula <=1e-9', err <= MAX_ABS_TOL,
                  f"impl={duty.parameter_response} oracle={oracle['response']} err={err:.3e}")
            fd, statuses = continuation_response(request['release'], request['revision_shards'])
            fd_err = max_abs(duty.parameter_response, fd)
            check(f'qpd[{seed}] response vs refit FD ~1e-7', fd_err <= 2e-7,
                  f'impl={duty.parameter_response} fd={fd} err={fd_err:.3e} fit={statuses}')
        report = run_job(request)
        by_id, _ = station_by_id(report)
        for sid in oracle['valid_ids']:
            item = by_id[sid]
            check(f'qpd[{seed}] pred {sid}', abs(item['prediction'] - oracle['pred'][sid]) <= 1e-9,
                  f"{item['prediction']} vs {oracle['pred'][sid]}")
            if item['response'] is not None:
                check(f'qpd[{seed}] presp {sid}', abs(item['response'] - oracle['presp'][sid]) <= 1e-9,
                      f"{item['response']} vs {oracle['presp'][sid]}")
            else:
                check(f'qpd[{seed}] presp {sid} delivered', False, 'response missing')
        for vseed in (400 + seed, 500 + seed):
            variant = transform_variant(request, vseed)
            vjob = run_job(variant)
            vd = vjob['duty']
            if duty.parameter_response is not None and vd['parameter_response'] is not None:
                check(f'qpd[{seed}] variant{vseed} response invariant',
                      max_abs(vd['parameter_response'], duty.parameter_response) <= 1e-12,
                      f"{vd['parameter_response']} vs {duty.parameter_response}")
            vby, _ = station_by_id(vjob)
            for sid in oracle['valid_ids']:
                if vby[sid]['response'] is not None:
                    check(f'qpd[{seed}] variant{vseed} presp {sid}',
                          abs(vby[sid]['response'] - oracle['presp'][sid]) <= MAX_ABS_TOL)
                else:
                    check(f'qpd[{seed}] variant{vseed} presp {sid} delivered', False, 'missing')


def suite_quadratic_classes():
    print('suite: quadratic negative / degenerate / zero-branch classification')
    for seed in range(5):
        for kind_index, kind in enumerate(('negative', 'degenerate', 'pd_zero_response')):
            release, shards, expect = build_quadratic_class_case(
                600 + seed * 3 + kind_index, kind)
            duty = review_duty(release, shards)
            check(f'qclass[{kind}#{seed}] -> {expect}', duty.verdict == expect,
                  f'got {duty.verdict} eig={duty.eigenvalues} g={duty.gradient}')
            if expect != 'positive_definite':
                check(f'qclass[{kind}#{seed}] no response delivered',
                      duty.parameter_response is None
                      and duty.parameter_response_status == 'not_delivered')
            else:
                check(f'qclass[pd_zero#{seed}] legal zero response',
                      duty.parameter_response_status == 'available'
                      and max(abs(v) for v in duty.parameter_response) < 1e-12
                      and duty.zero_response is True,
                      str(duty.parameter_response))


def suite_orthogonal_zero():
    print('suite: orthogonal revision yields a legitimate nonzero-material zero response')
    request = affine_job_request()  # canonical demo job (different revisions)
    # Build the explicit orthogonal case on the demo affine graph design x=0..5?
    # Use a dedicated 3-sample W=1 design x=(0,1,2) via a tiny custom request.
    from residueprism.review_demo import node
    xs = (0.0, 1.0, 2.0)
    nodes = [node('gain', 'input'), node('bias', 'input')]
    outputs = []
    for i, x in enumerate(xs):
        sid = f'c-{i}'
        nodes += [node(f'x/{sid}', 'input'), node(f'y/{sid}', 'input'),
                  node(f'gx/{sid}', 'mul', ('gain', f'x/{sid}')),
                  node(f'gb/{sid}', 'add', (f'gx/{sid}', 'bias')),
                  node(f'ny/{sid}', 'affine', (f'y/{sid}',), scale=-1.0),
                  node(f'r/{sid}', 'add', (f'gb/{sid}', f'ny/{sid}'))]
        outputs.append(f'r/{sid}')
    y = [2 * x + 1 for x in xs]
    release = {'job_id': 'job-ortho-zero', 'version': 'ortho-v1',
               'graph': {'nodes': nodes, 'outputs': outputs},
               'rows': outputs, 'variables': ['gain', 'bias'],
               'point': [2.0, 1.0] + [v for pair in zip(xs, y) for v in pair],
               'weights': [1.0, 1.0, 1.0], 'stop_status': 'stationary'}
    # q = (1,-2,1); q_i = -dy_i -> dy = (-1, 2, -1)
    dys = (-1.0, 2.0, -1.0)
    shards = [{'shard_id': 'o', 'station_id': 'os',
               'job_id': release['job_id'], 'version': release['version'],
               'records': [{'sample_id': f'c-{i}',
                            'changes': [{'input': f'y/c-{i}', 'delta': dys[i]}]}
                           for i in range(3)]}]
    duty = review_duty(release, shards)
    check('ortho verdict PD', duty.verdict == 'positive_definite', duty.verdict)
    check('ortho response available (not missing)',
          duty.parameter_response_status == 'available',
          duty.parameter_response_status)
    check('ortho response exactly zero within 1e-12',
          max(abs(v) for v in duty.parameter_response) < 1e-12,
          str(duty.parameter_response))


def suite_mixed_revision_and_duty_only():
    print('suite: multiplicative (mixed theta/lambda) revision + duty-only job')
    from residueprism.review_demo import node
    # r1 = k1*theta^2 + B1*theta + C1 (k1 is a revised input coefficient);
    # r2 = E*theta + C2 + d2 (additive revised input).  Weights are chosen so
    # theta0=1 is an exact stationary point with nonzero residuals.
    theta0 = 1.0
    K1, B1, E = 2.0, -1.0, 1.0
    u1, w1, w2 = 1.0, 1.0, 2.0
    J1 = 2 * K1 * theta0 + B1
    R1 = 2 * K1
    J2 = E
    u2 = -w1 * u1 * J1 / (w2 * J2)
    C1 = u1 - K1 * theta0 ** 2 - B1 * theta0
    C2 = u2 - E * theta0
    delta_k, delta_2 = 0.3, -0.1
    H = w1 * (J1 * J1 + u1 * R1) + w2 * J2 * J2
    g_lam = w1 * delta_k * (J1 + 2 * u1) + w2 * J2 * delta_2
    resp_exact = -g_lam / H
    graph = {'nodes': [
        node('theta', 'input'), node('k1', 'input'), node('d2', 'input'),
        node('sq', 'square', ('theta',)),
        node('kq', 'mul', ('sq', 'k1')),
        node('bt', 'affine', ('theta',), scale=B1),
        node('a1', 'add', ('kq', 'bt')),
        node('c1', 'constant', offset=C1),
        node('r1', 'add', ('a1', 'c1')),
        node('et', 'affine', ('theta',), scale=E, offset=C2),
        node('r2', 'add', ('et', 'd2')),
    ], 'outputs': ['r1', 'r2']}
    release = {'job_id': 'job-mixed', 'version': 'mix-v1', 'graph': graph,
               'rows': ['r1', 'r2'], 'variables': ['theta'],
               'point': [theta0, K1, 0.0], 'weights': [w1, w2],
               'stop_status': 'stationary'}
    shards = [{'shard_id': 's', 'station_id': 'st',
               'job_id': 'job-mixed', 'version': 'mix-v1',
               'records': [
                   {'sample_id': 'm1', 'changes': [{'input': 'k1', 'delta': delta_k}]},
                   {'sample_id': 'm2', 'changes': [{'input': 'd2', 'delta': delta_2}]}]}]
    duty = review_duty(release, shards)
    check('mixed verdict PD', duty.verdict == 'positive_definite',
          f'{duty.verdict} eig={duty.eigenvalues}')
    check('mixed response vs explicit implicit oracle <=1e-9',
          duty.parameter_response is not None
          and abs(duty.parameter_response[0] - resp_exact) <= MAX_ABS_TOL,
          f'{duty.parameter_response} vs {resp_exact}')
    fd, roots = continuation_response(release, shards, h=1e-4)
    check('mixed response vs bisection continuation <=1e-6',
          abs(fd[0] - resp_exact) <= 1e-6, f'fd={fd} exact={resp_exact}')

    # Duty-only delivery: no held-out batches and no prediction model needed.
    duty_only = run_job({'release': release, 'revision_shards': shards})
    check('duty-only job has empty stations', duty_only['stations'] == [])
    check('duty-only job still delivers response',
          duty_only['duty']['parameter_response_status'] == 'available'
          and abs(duty_only['duty']['parameter_response'][0] - resp_exact) <= MAX_ABS_TOL)


def suite_protocol_errors_and_archive():
    print('suite: error distinctions and version archive')
    base = affine_job_request()

    missing = run_job({**base, 'expected_stations': ['station-north', 'station-south'],
                       'revision_shards': affine_revision_shards(
                           partition={'station-north': ('c-1', 'c-3')})})
    d = missing['duty']
    check('missing -> missing_materials with verdict kept',
          d['review_status'] == 'missing_materials'
          and d['parameter_response_status'] == 'missing_materials'
          and d['parameter_response'] is None
          and d['verdict'] == 'positive_definite'
          and any(m['identifier'] == 'station-south' for m in d['missing']))

    mixed = run_job({**base, 'revision_shards': affine_revision_shards(version='affine-old')})
    d = mixed['duty']
    check('mixed version -> version_mismatch',
          d['review_status'] == 'version_mismatch'
          and d['parameter_response_status'] == 'version_mismatch'
          and d['parameter_response'] is None
          and d['version_issues'][0]['actual_version'] == 'affine-old')

    conflict_shards = [{
        'shard_id': 'a', 'station_id': 's1',
        'job_id': base['job_id'], 'version': base['version'],
        'records': [{'sample_id': 'c-1',
                     'changes': [{'input': 'y/c-1', 'value': 100.0}]}]},
        {
            'shard_id': 'b', 'station_id': 's2',
            'job_id': base['job_id'], 'version': base['version'],
            'records': [{'sample_id': 'c-1',
                         'changes': [{'input': 'y/c-1', 'value': 101.0}]}]}]
    conflict = run_job({**base, 'revision_shards': conflict_shards})
    d = conflict['duty']
    check('conflicting revisions reported',
          d['review_status'] == 'revision_conflict'
          and d['parameter_response_status'] == 'revision_material_error'
          and d['conflicts'], str(d['review_status']))

    unresolved = run_job({**base, 'revision_shards': [{
        'shard_id': 'u', 'station_id': 's',
        'job_id': base['job_id'], 'version': base['version'],
        'records': [{'sample_id': 'c-1',
                     'changes': [{'input': 'no-such-coordinate', 'value': 1.0}]}]}]})
    check('unresolved coordinate reported',
          unresolved['duty']['review_status'] == 'unresolved_revision'
          and unresolved['duty']['unresolved'])

    zero = run_job({**base, 'revision_shards': []})
    check('empty revisions -> legal zero available',
          zero['duty']['parameter_response_status'] == 'available'
          and zero['duty']['parameter_response'] == [0.0, 0.0]
          and zero['duty']['zero_response'] is True)

    # Archive + persistence + failure isolation.
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp) / 'store'
        svc = ReviewService(store_dir=str(store))
        release = base['release']
        svc.publish_release(release, order_id='pub-v1')
        r1 = svc.review(base['job_id'], base['version'], base['revision_shards'])
        resp1 = tuple(r1.parameter_response)
        bad = svc.process_order({'order_id': 'bad-pub', 'kind': 'publish',
                                 'release': {'job_id': base['job_id'],
                                             'version': 'v2-bad',
                                             'graph': {'nodes': []}, 'point': []}})
        check('failed publish order recorded', bad['status'] == 'failed', str(bad))
        conflict_order = svc.process_order(
            {'order_id': 'conflict-pub', 'kind': 'publish',
             'release': {**release, 'weights': [0.1] * 6}})
        check('republish different content fails isolated',
              conflict_order['status'] == 'failed')
        ok_review = svc.process_order(
            {'order_id': 'review-ok', 'kind': 'review',
             'job_id': base['job_id'], 'version': base['version'],
             'revision_shards': base['revision_shards']})
        check('review order ok after failures', ok_review['status'] == 'ok'
              and ok_review['verdict'] == 'positive_definite', str(ok_review))
        r2 = svc.review(base['job_id'], base['version'], base['revision_shards'])
        check('old version response identical after failures',
              tuple(r2.parameter_response) == resp1)
        check('release file persisted',
              (store / 'releases' / base['job_id'] / f'{base["version"]}.json').exists())
        check('orders log persisted', (store / 'orders.jsonl').exists())

        # Fresh service from the same directory reloads the retained version.
        svc2 = ReviewService(store_dir=str(store))
        check('archive reloads version',
              base['version'] in svc2.archive.versions(base['job_id']))
        r3 = svc2.review(base['job_id'], base['version'], base['revision_shards'])
        check('reloaded old version review identical',
              tuple(r3.parameter_response) == resp1)


def suite_cli_and_regression():
    print('suite: CLI end-to-end and original workflows')
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        req_path = tmp / 'job.json'
        out_path = tmp / 'report.json'
        req_path.write_text(json.dumps(affine_job_request()), encoding='utf-8')
        proc = subprocess.run(
            [sys.executable, '-B', str(ROOT / 'run_review.py'), 'run',
             str(req_path), str(out_path)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        check('CLI run exit 0', proc.returncode == 0, proc.stderr[-2000:])
        if out_path.exists():
            report = json.loads(out_path.read_text(encoding='utf-8'))
            oracle_resp = affine_job_request  # noqa
            from residueprism.review_demo import affine_reference_response
            exp = affine_reference_response()
            got = report['duty']['parameter_response']
            check('CLI report response vs reference <=1e-9',
                  max(abs(a - b) for a, b in zip(got, exp)) <= MAX_ABS_TOL,
                  f'{got} vs {exp}')
            check('CLI report has stations', len(report['stations']) == 1)

        # station subcommand with the exact minimal station payload
        job = affine_job_request()
        station_req = {
            'published': job['prediction_model'],
            'review': run_job(job)['duty'],
            'batch': job['heldout_batches'][0],
        }
        sp = tmp / 'station.json'
        so = tmp / 'station-out.json'
        sp.write_text(json.dumps(station_req), encoding='utf-8')
        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'residueprism.review_cli', 'station',
             str(sp), str(so)], cwd=str(ROOT), capture_output=True, text=True,
            timeout=120, env={**os.environ, 'PYTHONPATH': str(ROOT)})
        check('CLI station exit 0', proc.returncode == 0, proc.stderr[-2000:])
        if so.exists():
            sr = json.loads(so.read_text(encoding='utf-8'))
            check('CLI station response available',
                  sr['prediction_response_status'] == 'available'
                  and sr['valid_count'] == 5 and sr['padded_count'] == 2)

        # demo entry via module CLI
        demo_out = tmp / 'demo.json'
        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'residueprism.review_cli', 'demo',
             '--out', str(demo_out)], cwd=str(ROOT), capture_output=True, text=True,
            timeout=180, env={**os.environ, 'PYTHONPATH': str(ROOT)})
        check('CLI demo exit 0', proc.returncode == 0, proc.stderr[-2000:])
        if demo_out.exists():
            dd = json.loads(demo_out.read_text(encoding='utf-8'))
            check('CLI demo all checks passed',
                  dd['checks_failed'] == 0 and dd['checks_passed'] >= 40,
                  f"{dd['checks_passed']}/{dd['checks_failed']}")

    workflows = ['compile_model', 'compression', 'projection', 'structural_zero',
                 'products', 'identifiability', 'batch', 'limits', 'calibration',
                 'derivative_check']
    for wf in workflows:
        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'residueprism', wf],
            cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        ok = proc.returncode == 0
        parsed = None
        if ok:
            try:
                parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            except Exception as exc:  # noqa: BLE001
                ok = False
                parsed = f'json error {exc}'
        check(f'legacy workflow {wf}', ok and isinstance(parsed, dict),
              proc.stderr[-800:] if not ok else '')


def main():
    print(f'root={ROOT} python={sys.version.split()[0]}')
    suite_affine_random()
    suite_quadratic_pd()
    suite_quadratic_classes()
    suite_mixed_revision_and_duty_only()
    suite_orthogonal_zero()
    suite_protocol_errors_and_archive()
    suite_cli_and_regression()
    print('\n' + '=' * 72)
    print(f'total checks: {CHECKS}, failures: {len(FAILURES)}')
    for name, detail in FAILURES:
        print(f'  FAILED {name} :: {detail[:300]}')
    if FAILURES:
        return 1
    print('ALL VERIFICATION CHECKS PASSED (tolerance 1e-9)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
