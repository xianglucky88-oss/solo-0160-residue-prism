"""Deterministic acceptance drill for the relay publication protocol.

The drill builds one logical batch, repacks it into many shard layouts, splits
the holdout batch in several ways, replays revocation/correction orders, checks
every gate and status rule, round-trips a persisted store, and compares every
determinable number against an independent centralized weighted least squares
implementation.  ``run_acceptance`` raises :class:`AcceptanceError` on any
invariant violation and otherwise returns a JSON-serializable summary.
"""

from __future__ import annotations

import json
import random
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .assembly import resolved_query_vector
from .coordinator import Coordinator
from .linalg import centralized_reference
from .model import (STATUS_NON_UNIQUE, STATUS_OK, ComboRequest, HoldoutBatch,
                     Observation, QueryItem, RoundSpec, Shard)
from .registry import ParameterRegistry, bias_cid

ROUND = 'R1'
COMMON = ('P0', 'P1', 'P2')
ALIASES = {'gain0': 'P0', 'g0': 'P0', 'slope1': 'P1', 's1': 'P1', 'off2': 'P2'}
STATIONS = ('A', 'B', 'C', 'D')
OLD_VALUES = {'P0': 1.0, 'P1': 2.0, 'P2': -0.5,
              'bias:A': 0.1, 'bias:B': -0.2, 'bias:C': 0.3, 'bias:D': 0.05}
TRUE_VALUES = {'P0': 1.25, 'P1': 1.7, 'P2': -0.5,
               'bias:A': 0.0, 'bias:B': -0.1, 'bias:C': 0.35, 'bias:D': 0.1}
LOCKED = ('P2',)
NUM_TOL = 1e-9


class AcceptanceError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# World construction
# ---------------------------------------------------------------------------

def make_registry() -> ParameterRegistry:
    reg = ParameterRegistry()
    for cid in COMMON:
        reg.declare(cid, 'common')
    for alias, cid in ALIASES.items():
        reg.add_alias(alias, cid)
    for station in STATIONS:
        reg.declare_station_bias(station)
    return reg


def _alias_spelling(cid: str, rng: random.Random) -> str:
    spellings = [cid] + [a for a, target in ALIASES.items() if target == cid]
    return rng.choice(spellings)


def build_logical_world(seed: int = 20261210):
    """Return canonical logical training rows and holdout items as plain dicts."""
    rng = random.Random(seed)
    rows = []
    obs_index = 0
    per_station: dict[str, list[dict]] = {s: [] for s in STATIONS}
    # Ensure every station has several rows and the free system is full rank.
    for station in STATIONS:
        for _ in range(6):
            coeff_canonical: dict[str, float] = {}
            for cid in COMMON:
                if rng.random() < 0.75:
                    coeff_canonical[cid] = round(rng.uniform(-1.6, 1.6), 3)
            coeff_raw = {_alias_spelling(cid, rng): value
                         for cid, value in coeff_canonical.items()}
            coeff_raw['bias'] = 1.0
            h0 = sum(value * OLD_VALUES[cid] for cid, value in coeff_canonical.items())
            y = sum(value * TRUE_VALUES[cid] for cid, value in coeff_canonical.items())
            h0 += 1.0 * OLD_VALUES[f'bias:{station}']
            y += 1.0 * TRUE_VALUES[f'bias:{station}']
            residual = h0 - y
            row = {
                'obs_id': f'O{obs_index:03d}', 'version': ROUND, 'station': station,
                'weight': round(rng.uniform(0.5, 2.0), 6),
                'residual': residual, 'coefficients': coeff_raw,
                'reading': y, 'prediction_old': h0,
                'canonical_coeff': {**coeff_canonical, f'bias:{station}': 1.0},
            }
            rows.append(row)
            per_station[station].append(row)
            obs_index += 1

    queries = []
    for q in range(8):
        station = STATIONS[q % len(STATIONS)]
        coeff_canonical = {}
        for cid in COMMON:
            if rng.random() < 0.8:
                coeff_canonical[cid] = round(rng.uniform(-1.2, 1.2), 3)
        coeff_raw = {_alias_spelling(cid, rng): value
                     for cid, value in coeff_canonical.items()}
        coeff_raw['bias'] = 1.0
        p0 = sum(value * OLD_VALUES[cid] for cid, value in coeff_canonical.items())
        p0 += OLD_VALUES[f'bias:{station}']
        queries.append({
            'query_id': f'Q{q:02d}', 'station': station, 'prediction_old': p0,
            'coefficients': coeff_raw,
            'canonical_coeff': {**coeff_canonical, f'bias:{station}': 1.0},
        })
    # A query on station A that deliberately avoids the A bias column.
    queries.append({
        'query_id': 'Q_A_COMMON', 'station': 'A', 'prediction_old': OLD_VALUES['P0'] * 1.0,
        'coefficients': {'gain0': 1.0}, 'canonical_coeff': {'P0': 1.0},
    })
    combos = (
        ComboRequest('combo_gain', {'gain0': 2.0, 'slope1': 0.5}),
        ComboRequest('combo_bias_ac', {'bias:A': 1.0, 'bias:C': 1.0}),
        ComboRequest('combo_locked_p2', {'off2': 1.0, 'P0': 1.0}),
    )
    return {'rows': rows, 'per_station': per_station, 'queries': queries, 'combos': combos}


def _observation(row: dict) -> Observation:
    return Observation(
        obs_id=row['obs_id'], version=row['version'], station=row['station'],
        weight=row['weight'], residual=row['residual'],
        coefficients=dict(row['coefficients']),
        reading=row.get('reading'), prediction_old=row.get('prediction_old'))


def partition_shards(world: dict, mode: str, rng: random.Random | None = None):
    """Pack the same logical rows into shards; return (shards, manifest, owners)."""
    rng = rng or random.Random(7)
    shards: list[Shard] = []
    expected: list[str] = []
    owners: dict[str, str] = {}
    for station in STATIONS:
        station_rows = world['per_station'][station]
        if mode == 'station':
            groups = [station_rows]
            ids = [f'sh-{station}']
        elif mode == 'split2':
            groups = [station_rows[i:i + 2] for i in range(0, len(station_rows), 2)]
            ids = [f'sh-{station}-{g}' for g in range(len(groups))]
        elif mode == 'random':
            k = rng.randint(1, max(1, len(station_rows)))
            buckets: list[list[dict]] = [[] for _ in range(k)]
            for row in station_rows:
                buckets[rng.randrange(k)].append(row)
            groups = [b for b in buckets if b]
            ids = [f'sh-{station}-{g}' for g in range(len(groups))]
        else:  # overlap: station packing plus one duplicated row shard
            groups = [station_rows]
            ids = [f'sh-{station}']
        for sid, group in zip(ids, groups, strict=True):
            expected.append(sid)
            owners[sid] = station
            shards.append(Shard(ROUND, sid, station, tuple(_observation(r) for r in group)))
        if mode == 'overlap' and station == 'A':
            extra = station_rows[:1]
            sid = 'sh-A-dup'
            expected.append(sid)
            owners[sid] = station
            shards.append(Shard(ROUND, sid, station, tuple(_observation(r) for r in extra)))
    return shards, tuple(expected), owners


def make_batch(world: dict, batch_id: str = 'H1', items: list[dict] | None = None,
               reorder: bool = False) -> HoldoutBatch:
    qs = list(world['queries'] if items is None else items)
    if reorder:
        random.Random(99).shuffle(qs)
    return HoldoutBatch(batch_id, ROUND, tuple(
        QueryItem(q['query_id'], q['station'], q['prediction_old'], dict(q['coefficients']))
        for q in qs))


def build_coordinator(world: dict, mode: str = 'station', *, seed: int = 11,
                      arrival_shuffle: bool = True, duplicate_retransmit: bool = False,
                      batches: tuple[HoldoutBatch, ...] | None = None,
                      registry: ParameterRegistry | None = None,
                      store_dir: str | Path | None = None,
                      extra_shards: tuple[Shard, ...] = (),
                      omit_shards: set[str] | None = None) -> Coordinator:
    reg = registry or make_registry()
    coord = Coordinator(reg, store_dir=store_dir)
    shards, expected, owners = partition_shards(world, mode, random.Random(seed))
    if omit_shards:
        # The manifest still lists the shards (completeness must be judged
        # against the registration); only the receipt is missing.
        shards = [s for s in shards if s.shard_id not in omit_shards]
    spec = RoundSpec(ROUND, expected_shards=expected, shard_stations=owners,
                     old_values=OLD_VALUES, locked=LOCKED, combos=world['combos'])
    coord.register_round(spec)
    ordered = list(shards)
    if arrival_shuffle:
        random.Random(seed + 1).shuffle(ordered)
    for shard in ordered:
        coord.receive(shard)
    if duplicate_retransmit and ordered:
        coord.receive(ordered[0])
    for shard in extra_shards:
        coord.receive(shard)
    if batches is None:
        batches = (make_batch(world),)
    for batch in batches:
        coord.register_batch(batch)
    return coord


# ---------------------------------------------------------------------------
# Snapshot / reference comparison
# ---------------------------------------------------------------------------

def answer_snapshot(coord: Coordinator, batch_id: str) -> dict[str, tuple[str, float | None]]:
    answer = coord.answer_batch(batch_id)
    return {item.query_id: (item.status, item.prediction_updated) for item in answer.items}


def release_numbers(release) -> dict[str, Any]:
    cal = release.calibration
    return {
        'fingerprint': release.fingerprint,
        'loss_old': cal.loss_old,
        'loss_optimal': cal.loss_optimal,
        'rank': cal.rank,
        'nullity': cal.nullity,
        'coords': {cu.cid: cu.delta for cu in cal.coordinate_updates},
        'coord_unique': {cu.cid: cu.unique for cu in cal.coordinate_updates},
        'combos': {c.name: c.updated_value for c in cal.combos},
        'combo_unique': {c.name: c.unique for c in cal.combos},
        'obs_residual': {row.obs_key: row.obs.residual for row in release.batch.rows},
        'obs_station': {row.obs_key: row.obs.station for row in release.batch.rows},
        'obs_count': len(release.batch.rows),
    }


def compare_with_reference(release, world: dict, batch: HoldoutBatch,
                           errors: list[str], stats: dict) -> float:
    """Compare the engine release against the independent centralized WLS."""
    cal = release.calibration
    ref_rows = list(release.batch.row_vectors())
    ref = centralized_reference(ref_rows, cal.n_free)
    max_err = 0.0

    def note(value: float, label: str):
        nonlocal max_err
        if not (value == value and abs(value) != float('inf')):
            errors.append(f'{release.id}: non-finite reference error for {label}: {value}')
            return
        max_err = max(max_err, abs(value))
        if abs(value) > NUM_TOL:
            errors.append(f'{release.id}: {label} abs error {abs(value):.3e} > {NUM_TOL}')

    if ref.rank != cal.rank:
        errors.append(f'{release.id}: rank engine={cal.rank} reference={ref.rank}')
    note(abs(ref.loss - cal.loss_optimal), 'optimal loss')
    for cu in cal.coordinate_updates:
        if cu.locked:
            continue
        pos = cal.free_index[cu.cid]
        unit = [0.0] * cal.n_free
        unit[pos] = 1.0
        ref_unit = ref.functional(tuple(unit))
        if cu.unique != ref_unit.unique:
            errors.append(f'{release.id}: coordinate {cu.cid} uniqueness engine={cu.unique} '
                          f'reference={ref_unit.unique}')
        # Only determinable coordinate updates must agree; in rank-deficient
        # systems the two solvers may pick different representative optimizers.
        if cu.unique:
            note(cu.delta - ref.delta_free[pos], f'unique delta {cu.cid}')
    for combo in cal.combos:
        g_free = tuple(combo.coefficients.get(cid, 0.0) for cid in cal.free_coords)
        fv = ref.functional(g_free)
        if combo.unique != fv.unique:
            errors.append(f'{release.id}: combo {combo.name} uniqueness engine={combo.unique} '
                          f'ref={fv.unique}')
        if combo.unique and fv.unique:
            ref_value = combo.old_value + fv.value
            note((combo.updated_value or 0.0) - ref_value, f'combo {combo.name}')
    answer = None
    # The caller passes the live coordinator indirectly via batch items; build
    # the same evaluations here directly from the release calibration.
    from .report import evaluate_query_item
    for item in batch.items:
        qa = evaluate_query_item(cal, item)
        full, _ = resolved_query_vector(item.coefficients, item.station,
                                        release.batch.registry_snapshot, release.batch.coords)
        g_free = cal.free_vector(full)
        fv = ref.functional(g_free)
        if qa.status == STATUS_OK:
            if not fv.unique:
                errors.append(f'{release.id}: query {item.query_id} engine ok but reference '
                              f'finds null component')
            else:
                ref_updated = item.prediction_old + fv.value
                note((qa.prediction_updated or 0.0) - ref_updated, f'query {item.query_id}')
                # Exact-recovery check against the generated linear truth.
                canon = world_canonical(world, item.query_id)
                if canon is not None and release.version == 1:
                    truth_pred = sum(v * TRUE_VALUES[c] for c, v in canon.items())
                    note((qa.prediction_updated or 0.0) - truth_pred,
                         f'truth recovery {item.query_id}')
        elif qa.status == STATUS_NON_UNIQUE and fv.unique:
            errors.append(f'{release.id}: query {item.query_id} engine non_unique but '
                          f'reference says row-space')
        stats['compared_values'] += 1
    stats['max_abs_error'] = max(stats.get('max_abs_error', 0.0), max_err)
    return max_err


def world_canonical(world: dict | None, query_id: str) -> dict[str, float] | None:
    if not world:
        return None
    for q in world['queries']:
        if q['query_id'] == query_id:
            return q['canonical_coeff']
    return None


# ---------------------------------------------------------------------------
# The drill
# ---------------------------------------------------------------------------

def run_acceptance(verbose: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    checks: list[str] = []
    stats = {'compared_values': 0, 'max_abs_error': 0.0, 'variants': 0, 'random_cases': 0}

    def check(condition: bool, label: str):
        checks.append(label)
        if not condition:
            errors.append(label)

    world = build_logical_world()

    # ---- 1. sharding invariance -------------------------------------------
    variants = {}
    base_coord = None
    for mode, seed, shuffle, dup in (
            ('station', 11, True, False),
            ('split2', 22, True, False),
            ('random', 33, True, False),
            ('overlap', 44, False, True),
            ('station', 55, False, False)):
        coord = build_coordinator(world, mode, seed=seed, arrival_shuffle=shuffle,
                                  duplicate_retransmit=dup)
        out = coord.publish_round(ROUND)
        if not out.ok:
            errors.append(f'sharding variant {mode}: publish blocked: {out.reasons}')
            continue
        rel = out.release
        batch = coord.batches['H1']
        compare_with_reference(rel, world, batch, errors, stats)
        snap = answer_snapshot(coord, 'H1')
        nums = release_numbers(rel)
        variants[mode + ('-ordered' if not shuffle else '') + ('-dup' if dup else '')] = (
            coord, rel, snap, nums)
        stats['variants'] += 1
        if base_coord is None:
            base_coord = coord
            base_snap, base_nums = snap, nums
        else:
            check(nums['fingerprint'] == base_nums['fingerprint'],
                  f'fingerprint invariant under sharding {mode}')
            check(nums['obs_count'] == base_nums['obs_count'] == len(world['rows']),
                  f'unique observation count under {mode}')
            check(set(snap) == set(base_snap), f'query id set invariant under {mode}')
            for qid, (status, value) in snap.items():
                bstatus, bvalue = base_snap[qid]
                check(status == bstatus, f'status invariant {qid} under {mode}: '
                                        f'{status} vs {bstatus}')
                if status == STATUS_OK:
                    err = abs(value - bvalue)
                    if err > 1e-12:
                        errors.append(f'sharding numeric drift {qid} {mode}: {err}')
            for name, value in nums['combos'].items():
                bval = base_nums['combos'][name]
                if value is None or bval is None:
                    check(value == bval, f'combo status invariant {name} under {mode}')
                else:
                    if abs(value - bval) > 1e-12:
                        errors.append(f'combo drift {name} under {mode}: '
                                      f'{abs(value - bval)}')

    # ---- 2. holdout batch split / reorder invariance -----------------------
    qs = world['queries']
    half = len(qs) // 2
    batch_a = make_batch(world, 'HA', items=qs[:half])
    batch_b = make_batch(world, 'HB', items=qs[half:])
    batch_reordered = make_batch(world, 'HRO', items=list(reversed(qs)), reorder=False)
    split_coord = build_coordinator(world, 'station', batches=(batch_a, batch_b))
    split_out = split_coord.publish_round(ROUND)
    check(split_out.ok, 'split holdout publish')
    # Same release material as the base station packing.
    if split_out.ok and base_coord is not None:
        base_rel = base_coord.releases[-1]
        check(split_out.release.fingerprint == base_rel.fingerprint,
              'holdout split does not change training fingerprint')
        compare_with_reference(split_out.release, world, batch_a, errors, stats)
        compare_with_reference(split_out.release, world, batch_b, errors, stats)
    all_split: dict[str, tuple[str, float | None]] = {}
    for bid in ('HA', 'HB'):
        all_split.update(answer_snapshot(split_coord, bid))
    whole = answer_snapshot(base_coord, 'H1') if base_coord else {}
    for qid, entry in whole.items():
        if qid in all_split:
            check(all_split[qid] == entry, f'holdout split answer invariant {qid}')
    reorder_coord = build_coordinator(world, 'station', batches=(batch_reordered,))
    reorder_coord.publish_round(ROUND)
    ro_snap = answer_snapshot(reorder_coord, 'HRO')
    for qid, entry in whole.items():
        check(ro_snap.get(qid) == entry, f'holdout reorder answer invariant {qid}')

    # ---- 3. duplicate reporting counted once --------------------------------
    dup_coord = build_coordinator(world, 'station', duplicate_retransmit=True)
    dup_out = dup_coord.publish_round(ROUND)
    check(dup_out.ok, 'duplicate retransmission publish')
    gate = dup_out.gate
    check(gate['duplicate_submissions'] == 1,
          f"duplicate submission count == 1, got {gate['duplicate_submissions']}")
    check(dup_out.release.report['gate']['valid_observations'] == len(world['rows']),
          'duplicate rows counted once')

    # ---- 4. missing shard blocks publication and queries are incomplete ----
    miss_coord = build_coordinator(world, 'station', omit_shards={'sh-D'})
    miss_out = miss_coord.publish_round(ROUND)
    check(not miss_out.ok, 'missing shard blocks publication')
    check(any('missing_shard:R1:sh-D' in r for r in miss_out.reasons),
          f'missing shard reason present: {miss_out.reasons}')
    miss_ans = miss_coord.answer_batch('H1')
    check(not miss_ans.published and all(i.status == 'incomplete' for i in miss_ans.items),
          'query against never-published round is incomplete')
    check(miss_ans.release_id is None, 'incomplete answer has no release id')
    # Receiving the missing shard later completes the version.
    shards, expected, owners = partition_shards(world, 'station')
    d_shard = next(s for s in shards if s.shard_id == 'sh-D')
    miss_coord.receive(d_shard)
    miss_out2 = miss_coord.publish_round(ROUND)
    check(miss_out2.ok, 'late missing shard completes publication')

    # ---- 5. same-number same-version conflict blocks -----------------------
    conflict_shard = Shard(ROUND, 'sh-conflict', 'A', (
        Observation('O000', ROUND, 'A', 1.0, 999.0, {'gain0': 1.0, 'bias': 1.0}),))
    conf_coord = build_coordinator(world, 'station', extra_shards=(conflict_shard,))
    # The extra shard is not in the manifest but the conflicting observation is
    # merged first; gate must report the obs conflict.
    conf_out = conf_coord.publish_round(ROUND)
    check(not conf_out.ok, 'same-number same-version conflict blocks publication')
    check(any('obs_conflict:O000@R1' in r for r in conf_out.reasons),
          f'obs conflict reason: {conf_out.reasons}')

    # Same shard id re-reported with different content.
    bad_resend = Shard(ROUND, 'sh-A', 'A', (
        Observation('O100', ROUND, 'A', 1.0, 1.0, {'P0': 1.0}),))
    shard_conf_coord = build_coordinator(world, 'station', extra_shards=(bad_resend,))
    sc_out = shard_conf_coord.publish_round(ROUND)
    check(not sc_out.ok and any('shard_conflict:R1:sh-A' in r for r in sc_out.reasons),
          'same shard id different content conflicts')

    # ---- 6. revoke / correction arrival-order invariance ------------------
    def replay_order(changes_order):
        coord = build_coordinator(world, 'station', seed=71)
        out1 = coord.publish_round(ROUND)
        assert out1.ok
        snapshots = {'v1': answer_snapshot(coord, 'H1')}
        fingerprints = {'v1': coord.releases[-1].fingerprint}
        for label, changes in changes_order:
            coord.apply_changes(ROUND, changes)
            out = coord.publish_round(ROUND)
            assert out.ok, (label, out.reasons)
            rel = coord.releases[-1]
            compare_with_reference(rel, world, coord.batches['H1'], errors, stats)
            tag = f'after_{label}'
            snapshots[tag] = answer_snapshot(coord, 'H1')
            fingerprints[tag] = rel.fingerprint
        return coord, snapshots, fingerprints

    corrected_c = Shard(ROUND, 'sh-C', 'C', tuple(
        _observation(r) if r['obs_id'] != world['per_station']['C'][0]['obs_id']
        else _corrected_copy(r) for r in world['per_station']['C']))
    change_ab = [
        ('revA', [{'station': 'A', 'action': 'revoke'}]),
        ('revB', [{'station': 'B', 'action': 'revoke'}]),
    ]
    change_ba = [
        ('revB', [{'station': 'B', 'action': 'revoke'}]),
        ('revA', [{'station': 'A', 'action': 'revoke'}]),
    ]
    coord_ab, snap_ab, fp_ab = replay_order(change_ab)
    coord_ba, snap_ba, fp_ba = replay_order(change_ba)
    check(fp_ab['after_revB'] == fp_ba['after_revA'],
          'revocation arrival order gives same final release fingerprint')
    check(snap_ab['after_revB'] == snap_ba['after_revA'],
          'revocation arrival order gives same query statuses/values')
    # Old release remains queryable after revocations.
    old_ans = coord_ab.answer_batch('H1', 'R1#v1')
    check(old_ans.release_id == 'R1#v1' and old_ans.published, 'old release still queryable')
    v1_values = {i.query_id: i.prediction_updated for i in old_ans.items}
    check(v1_values == {qid: v for qid, (_, v) in snap_ab['v1'].items()},
          'explicit old release reproduces v1 answers')
    # Asking for a version that was never published is incomplete.
    ghost = coord_ab.answer_batch('H1', 'R1#v9')
    check(not ghost.published and all(i.status == 'incomplete' for i in ghost.items),
          'unknown published version -> incomplete')

    # Mixed revoke/correct order on distinct stations.
    mixed1 = [
        ('revA', [{'station': 'A', 'action': 'revoke'}]),
        ('corrC', [{'station': 'C', 'action': 'correct', 'shards': [corrected_c]}]),
        ('revB', [{'station': 'B', 'action': 'revoke'}]),
    ]
    mixed2 = [
        ('corrC', [{'station': 'C', 'action': 'correct', 'shards': [corrected_c]}]),
        ('revB', [{'station': 'B', 'action': 'revoke'}]),
        ('revA', [{'station': 'A', 'action': 'revoke'}]),
    ]
    _, snap_m1, fp_m1 = replay_order(mixed1)
    _, snap_m2, fp_m2 = replay_order(mixed2)
    check(fp_m1['after_revB'] == fp_m2['after_revA'],
          'mixed revoke/correct arrival order gives same fingerprint')
    check(snap_m1['after_revB'] == snap_m2['after_revA'],
          'mixed revoke/correct arrival order gives same answers')

    # ---- 7. targeted non-uniqueness after revoking station A --------------
    rev_coord = build_coordinator(world, 'station', seed=81)
    rev_coord.publish_round(ROUND)
    rev_coord.revoke_station(ROUND, 'A')
    rev_out = rev_coord.publish_round(ROUND)
    check(rev_out.ok, 'revoked station leaves a complete remaining version')
    rev_rel = rev_out.release
    check('A' in rev_rel.batch.gate.revoked_stations, 'revoked station recorded')
    check('sh-A' in rev_rel.batch.gate.withdrawn_shards, 'revoked shard withdrawn from gate')
    compare_with_reference(rev_rel, world, rev_coord.batches['H1'], errors, stats)
    rev_ans = rev_coord.answer_batch('H1')
    by_id = {i.query_id: i for i in rev_ans.items}
    check(by_id['Q00'].status == STATUS_NON_UNIQUE,
          'A-bias query becomes non_unique after A data withdrawal')
    check(by_id['Q_A_COMMON'].status == STATUS_OK,
          'query avoiding withdrawn bias remains uniquely determined')
    check(by_id['Q_A_COMMON'].prediction_updated is not None,
          'unique common-only query still returns a number')
    # v1 of this coordinator still answers with A data present.
    rev_v1 = rev_coord.answer_batch('H1', 'R1#v1')
    check(rev_v1.release_id == 'R1#v1' and by_id['Q00'].status == STATUS_NON_UNIQUE
          and rev_v1.items[0].status == STATUS_OK,
          'new release marks non-unique while original v1 stays numeric')
    versions = rev_coord.list_versions(ROUND)
    check([v['version'] for v in versions] == [1, 2], 'append-only version numbering')

    # ---- 8. correction actually changes the published numbers --------------
    corr_coord = build_coordinator(world, 'station', seed=91)
    corr_coord.publish_round(ROUND)
    before = answer_snapshot(corr_coord, 'H1')
    corr_coord.correct_station(ROUND, 'C', [corrected_c])
    corr_out = corr_coord.publish_round(ROUND)
    check(corr_out.ok and corr_out.release.version == 2, 'correction publishes v2')
    compare_with_reference(corr_out.release, world, corr_coord.batches['H1'], errors, stats)
    after = answer_snapshot(corr_coord, 'H1')
    changed = any(before[q][1] != after[q][1] for q in before if before[q][0] == STATUS_OK)
    check(changed, 'corrected station material changes predictions')
    v1_after = corr_coord.answer_batch('H1', 'R1#v1')
    check({i.query_id: i.prediction_updated for i in v1_after.items}
          == {q: v[1] for q, v in before.items()}, 'correction leaves v1 untouched')

    # ---- 9. persisted store round trip ------------------------------------
    with tempfile.TemporaryDirectory(prefix='relay-accept-') as tmp:
        store = Path(tmp) / 'state'
        pcoord = build_coordinator(world, 'station', seed=101, store_dir=store)
        pcoord.publish_round(ROUND)
        pcoord.revoke_station(ROUND, 'A')
        pcoord.publish_round(ROUND)
        live_latest = pcoord.answer_batch('H1', 'latest').to_dict()
        live_v1 = pcoord.answer_batch('H1', 'R1#v1').to_dict()
        loaded = Coordinator(store_dir=store)
        check(len(loaded.releases) == 2, 'reopened store has both releases')
        load_latest = loaded.answer_batch('H1', 'latest').to_dict()
        load_v1 = loaded.answer_batch('H1', 'R1#v1').to_dict()
        check(json.dumps(live_latest, sort_keys=True) == json.dumps(load_latest, sort_keys=True),
              'persistence round trip preserves latest answers')
        check(json.dumps(live_v1, sort_keys=True) == json.dumps(load_v1, sort_keys=True),
              'persistence round trip preserves v1 answers')
        report_blob = json.loads((store / 'releases' / 'R1__v1.json').read_text(encoding='utf-8'))
        check(report_blob['report']['loss']['optimal'] >= 0.0, 'release report persisted')

    # ---- 10. randomized property cases vs independent WLS -----------------
    rng = random.Random(424242)
    for case in range(60):
        stats['random_cases'] += 1
        k = rng.randint(1, 4)
        ns = rng.randint(1, 4)
        commons = [f'C{i}' for i in range(k)]
        stations = [f'S{i}' for i in range(ns)]
        reg = ParameterRegistry()
        for cid in commons:
            reg.declare(cid, 'common')
        for s in stations:
            reg.declare_station_bias(s)
        all_coords = commons + [bias_cid(s) for s in stations]
        old = {cid: round(rng.uniform(-1.5, 1.5), 4) for cid in all_coords}
        locked = tuple(rng.sample(commons, rng.randint(0, min(1, k)))) if rng.random() < 0.4 else ()
        per_station_rows: dict[str, list[Observation]] = {s: [] for s in stations}
        nrows = rng.randint(1, 26)
        for i in range(nrows):
            st = rng.choice(stations)
            coeff = {}
            for cid in commons:
                if rng.random() < 0.7:
                    coeff[cid] = round(rng.uniform(-2.0, 2.0), 4)
            bias_value = rng.choice([1.0, 1.0, 1.0, 0.0, round(rng.uniform(0.4, 1.6), 3)])
            coeff['bias'] = bias_value
            per_station_rows[st].append(Observation(
                f'X{case:02d}_{i:03d}', ROUND, st, round(rng.uniform(0.2, 3.0), 4),
                round(rng.uniform(-1.0, 1.0), 6), coeff))
        shards = []
        expected = []
        owners = {}
        for st in stations:
            rows = per_station_rows[st]
            if not rows:
                continue
            sid = f'sh-{st}'
            expected.append(sid)
            owners[sid] = st
            shards.append(Shard(ROUND, sid, st, tuple(rows)))
        qitems = []
        for q in range(rng.randint(1, 6)):
            st = rng.choice(stations)
            coeff = {c: round(rng.uniform(-1, 1), 3) for c in commons if rng.random() < 0.7}
            coeff['bias'] = rng.choice([0.0, 1.0, 1.0])
            qitems.append(QueryItem(f'Q{case}_{q}', st, round(rng.uniform(-5, 5), 4), coeff))
        batch = HoldoutBatch(f'HR{case}', ROUND, tuple(qitems))
        spec = RoundSpec(ROUND, expected_shards=tuple(expected), shard_stations=owners,
                        old_values=old, locked=locked)
        coord = Coordinator(reg)
        coord.register_round(spec)
        for shard in shards:
            coord.receive(shard)
        coord.register_batch(batch)
        out = coord.publish_round(ROUND)
        if not out.ok:
            errors.append(f'random case {case}: unexpectedly blocked: {out.reasons}')
            continue
        rel = out.release
        compare_with_reference(rel, None, batch, errors, stats)
        # Direct functional status/value agreement on random and row-space g.
        cal = rel.calibration
        ref = centralized_reference(list(rel.batch.row_vectors()), cal.n_free)
        free = cal.free_coords
        A_free = [[0.0] * cal.n_free for _ in rel.batch.rows]
        for ri, (_, _, vec) in enumerate(rel.batch.row_vectors()):
            A_free[ri] = list(vec)
        for _ in range(4):
            g = tuple(round(rng.uniform(-2, 2), 5) for _ in range(cal.n_free))
            eng = cal.qr.functional(g) if cal.qr else None
            rf = ref.functional(g)
            if eng is not None and eng.unique != rf.unique:
                errors.append(f'random case {case}: functional uniqueness mismatch '
                              f'g={g} engine={eng.unique} ref={rf.unique}')
            if eng is not None and eng.unique and rf.unique and abs(eng.value - rf.value) > NUM_TOL:
                errors.append(f'random case {case}: functional value error '
                              f'{abs(eng.value - rf.value):.3e}')
            stats['compared_values'] += 1
        # Row-space vectors must always be unique and match.
        if cal.n_free and rel.batch.rows:
            y = [rng.uniform(-1, 1) for _ in rel.batch.rows]
            g_rows = [0.0] * cal.n_free
            for ri, row in enumerate(A_free):
                for j, a in enumerate(row):
                    g_rows[j] += a * y[ri]
            g_rows = tuple(g_rows)
            eng = cal.qr.functional(g_rows)
            rf = ref.functional(g_rows)
            if not eng.unique or not rf.unique:
                errors.append(f'random case {case}: row-space functional not unique '
                              f'engine={eng.unique} ref={rf.unique}')
            if abs(eng.value - rf.value) > NUM_TOL:
                errors.append(f'random case {case}: row-space value error '
                              f'{abs(eng.value - rf.value):.3e}')

    summary = {
        'ok': not errors,
        'checks_run': len(checks),
        'variants_compared': stats['variants'],
        'random_cases': stats['random_cases'],
        'determinable_values_compared': stats['compared_values'],
        'max_abs_error': stats['max_abs_error'],
        'tolerance': NUM_TOL,
        'errors': errors[:50],
        'error_count': len(errors),
    }
    if verbose:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        raise AcceptanceError('acceptance drill failed:\n  - ' + '\n  - '.join(errors[:20]))
    if stats['max_abs_error'] > NUM_TOL:
        raise AcceptanceError(
            f"max abs error {stats['max_abs_error']} exceeds {NUM_TOL}")
    return summary


def _corrected_copy(row: dict) -> Observation:
    """A corrected version of one station-C row: same identity, new reading."""
    corrected = dict(row)
    if row['obs_id'] == 'O012':  # first C row id is O012 (4 stations * 6, C starts at 12)
        corrected = dict(row)
        corrected['residual'] = row['residual'] + 0.07
        corrected['prediction_old'] = (row['prediction_old'] or 0.0) + 0.07
    return _observation(corrected)
