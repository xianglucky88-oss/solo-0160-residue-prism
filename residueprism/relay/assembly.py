"""Assemble one complete observation version from received shards.

Assembly is a pure function of the round specification, the registry snapshot,
the append-only intake ledger and the final per-station control state.  It does
not depend on arrival ordering beyond the stored records, and all ordering of
the emitted logical rows is by stable logical keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .model import (HoldoutBatch, Observation, RoundSpec, Shard, fingerprint)
from .registry import ParameterRegistry, bias_cid


def _training_signature(obs: Observation, resolved_items: tuple[tuple[str, float], ...]):
    """Calibration-relevant content of one logical observation.

    Audit-only fields (raw reading / old prediction) do not participate in the
    weighted least squares and must not turn an otherwise identical repeated
    report into a same-number/same-version conflict.
    """
    return (obs.station, obs.weight, obs.residual, tuple(resolved_items))


@dataclass(frozen=True, slots=True)
class Intake:
    seq: int
    shard: Shard


@dataclass(frozen=True, slots=True)
class StationControl:
    """Final lifecycle state of one station for a round.

    action is ``revoke`` (all station material withdrawn) or ``correct`` (the
    listed intake ids replace every earlier shard of the station).  Absence of a
    control means all received shards of the station are active.
    """

    action: str = 'active'
    seq: int = 0
    intake_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if self.action not in ('active', 'revoke', 'correct'):
            raise ValueError(f'unknown station control {self.action!r}')


@dataclass(frozen=True, slots=True)
class DuplicateNote:
    kind: str               # 'shard_retransmission' | 'observation'
    key: str
    kept: str               # chosen representative descriptor
    copies: int


@dataclass(frozen=True, slots=True)
class GateReport:
    complete: bool
    blocked: bool
    expected_shards: tuple[str, ...]
    present_shards: tuple[str, ...]
    withdrawn_shards: tuple[str, ...]
    missing_shards: tuple[str, ...]
    duplicate_submissions: int
    duplicate_observations: tuple[DuplicateNote, ...]
    conflicts: tuple[str, ...]
    valid_observations: int
    revoked_stations: tuple[str, ...]
    corrected_stations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            'complete': self.complete,
            'blocked': self.blocked,
            'expected_shards': list(self.expected_shards),
            'present_shards': list(self.present_shards),
            'withdrawn_shards': list(self.withdrawn_shards),
            'missing_shards': list(self.missing_shards),
            'duplicate_submissions': self.duplicate_submissions,
            'duplicate_observations': [
                {'kind': d.kind, 'key': d.key, 'kept': d.kept, 'copies': d.copies}
                for d in self.duplicate_observations],
            'conflicts': list(self.conflicts),
            'valid_observations': self.valid_observations,
            'revoked_stations': list(self.revoked_stations),
            'corrected_stations': list(self.corrected_stations),
        }


@dataclass(frozen=True, slots=True)
class LogicalRow:
    obs: Observation
    shard_id: str
    intake_seq: int
    resolved: tuple[tuple[str, float], ...]   # canonical cid -> coefficient, sorted
    vector: tuple[float, ...]                 # aligned to LogicalBatch.coords

    @property
    def obs_key(self) -> tuple[str, str]:
        return self.obs.key()

    def audit_dict(self) -> dict:
        recomputed = None
        residual_match = None
        if self.obs.reading is not None and self.obs.prediction_old is not None:
            recomputed = self.obs.prediction_old - self.obs.reading
            residual_match = abs(recomputed - self.obs.residual) <= 1e-9 * max(
                1.0, abs(recomputed), abs(self.obs.residual))
        return {
            'obs_id': self.obs.obs_id,
            'version': self.obs.version,
            'station': self.obs.station,
            'shard_id': self.shard_id,
            'intake_seq': self.intake_seq,
            'weight': self.obs.weight,
            'residual_old': self.obs.residual,
            'reading': self.obs.reading,
            'prediction_old': self.obs.prediction_old,
            'residual_recomputed_prediction_minus_reading': recomputed,
            'residual_audit_match': residual_match,
            'coefficients_resolved': dict(self.resolved),
        }


@dataclass(frozen=True, slots=True)
class LogicalBatch:
    round_id: str
    coords: tuple[str, ...]
    old_values: dict[str, float]
    locked: tuple[str, ...]
    rows: tuple[LogicalRow, ...]
    gate: GateReport
    registry_snapshot: ParameterRegistry
    fingerprint: str
    combo_refs: tuple[tuple[str, dict[str, float]], ...] = ()

    def row_vectors(self, free_index: dict[str, int] | None = None):
        """Yield ``(weight, residual, free-coefficient tuple)`` for the reference."""
        if free_index is None:
            idx = {cid: i for i, cid in enumerate(self.coords)}
        else:
            idx = free_index
        locked = set(self.locked)
        free_coords = tuple(c for c in self.coords if c not in locked)
        positions = {cid: i for i, cid in enumerate(free_coords)}
        for row in self.rows:
            values = [0.0] * len(free_coords)
            for cid, value in row.resolved:
                if cid in locked:
                    continue
                values[positions[cid]] = value
            yield row.obs.weight, row.obs.residual, tuple(values)


def _station_shard_ids(round_spec: RoundSpec, intakes: list[Intake]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for shard_id, station in round_spec.shard_stations.items():
        mapping.setdefault(station, set()).add(shard_id)
    for intake in intakes:
        shard = intake.shard
        if shard.round_id == round_spec.round_id:
            mapping.setdefault(shard.station, set()).add(shard.shard_id)
    return mapping


def assemble(round_spec: RoundSpec,
             registry: ParameterRegistry,
             intakes: list[Intake],
             controls: dict[str, StationControl],
             holdout_batches: tuple[HoldoutBatch, ...] = ()) -> LogicalBatch:
    round_id = round_spec.round_id
    round_intakes = [it for it in intakes if it.shard.round_id == round_id]
    by_seq = {it.seq: it for it in round_intakes}

    station_shards = _station_shard_ids(round_spec, round_intakes)
    stations = set(station_shards) | set(controls)
    for it in round_intakes:
        stations.add(it.shard.station)
    for batch in holdout_batches:
        if batch.round_id == round_id:
            for item in batch.items:
                stations.add(item.station)

    conflicts: list[str] = []
    revoked_stations: list[str] = []
    corrected_stations: list[str] = []
    active_intakes: list[Intake] = []
    withdrawn_shards: set[str] = set()

    for station in sorted(stations):
        control = controls.get(station, StationControl())
        if control.action == 'revoke':
            revoked_stations.append(station)
            for sid in station_shards.get(station, ()):  # type: ignore[arg-type]
                withdrawn_shards.add(sid)
            continue
        if control.action == 'correct':
            corrected_stations.append(station)
            chosen = [by_seq[seq] for seq in control.intake_ids if seq in by_seq]
            if not chosen:
                conflicts.append(f'correct:{station}: correction bundle has no received shards')
            active_intakes.extend(chosen)
            continue
        active_intakes.extend(it for it in round_intakes if it.shard.station == station)

    # ---- shard-level retransmission dedup / same-shard conflicting reports ----
    duplicate_submissions = 0
    kept_shards: dict[str, tuple[Shard, int]] = {}   # shard_id -> (shard, intake seq)
    shard_groups: dict[str, list[Intake]] = {}
    for intake in sorted(active_intakes, key=lambda it: (it.shard.shard_id, it.seq)):
        shard_groups.setdefault(intake.shard.shard_id, []).append(intake)
    for shard_id in sorted(shard_groups):
        group = sorted(shard_groups[shard_id], key=lambda it: it.seq)
        first = group[0]
        sig = first.shard.signature()
        identical = [it for it in group if it.shard.signature() == sig]
        if len(identical) != len(group):
            conflicts.append(
                f'shard_conflict:{round_id}:{shard_id}: same shard id reported with different content')
            # Keep the lowest-seq copy so downstream assembly stays deterministic.
        duplicate_submissions += len(group) - 1 if len(identical) == len(group) else 0
        kept_shards[shard_id] = (first.shard, first.seq)

    # ---- observation merge by (obs_id, version) ----
    merged: dict[tuple[str, str], LogicalRow] = {}
    duplicate_notes: list[DuplicateNote] = []
    # Stable processing order: shard id then intake seq then observation order.
    ordered_shards = sorted(kept_shards.items(), key=lambda kv: (kv[0], kv[1][1]))
    for shard_id, (shard, seq) in ordered_shards:
        for obs in shard.observations:
            try:
                resolved_items = tuple(sorted(
                    (registry.resolve(ref, obs.station), float(value))
                    for ref, value in obs.coefficients.items()))
            except Exception as exc:  # unregistered reference is a material conflict
                conflicts.append(f'unresolved_reference:{obs.obs_id}@{obs.version}: {exc}')
                continue
            sig = _training_signature(obs, resolved_items)
            key = obs.key()
            existing = merged.get(key)
            if existing is None:
                row = LogicalRow(obs=obs, shard_id=shard_id, intake_seq=seq,
                                 resolved=resolved_items, vector=())
                merged[key] = row
                continue
            existing_sig = _training_signature(existing.obs, existing.resolved)
            if existing_sig == sig:
                duplicate_notes.append(DuplicateNote(
                    kind='observation', key=f'{key[0]}@{key[1]}',
                    kept=f'{existing.shard_id}#{existing.intake_seq}', copies=2))
            else:
                conflicts.append(
                    f'obs_conflict:{key[0]}@{key[1]}: same observation number and version '
                    f'reported with different content (stations {existing.obs.station!r} and '
                    f'{obs.station!r})')

    # ---- completeness gate against the registered expected shard manifest ----
    present_shards = tuple(sorted(kept_shards))
    required = [sid for sid in round_spec.expected_shards if sid not in withdrawn_shards]
    missing = tuple(sorted(sid for sid in required if sid not in kept_shards))
    for sid in missing:
        owner = round_spec.shard_stations.get(sid)
        conflicts.append(f'missing_shard:{round_id}:{sid}' +
                         (f' (station {owner})' if owner else ''))

    # ---- coordinate universe: registry + every referenced coordinate ----
    universe = set(registry.coordinates)
    for row in merged.values():
        universe.update(cid for cid, _ in row.resolved)
    for combo in round_spec.combos:
        for ref in combo.coefficients:
            universe.add(registry.resolve(ref, None) if ref != 'bias' else ref)
    for batch in holdout_batches:
        if batch.round_id != round_id:
            continue
        for item in batch.items:
            for ref in item.coefficients:
                universe.add(registry.resolve(ref, item.station))
    for cid in round_spec.locked:
        universe.add(cid)
    coords = tuple(sorted(universe))
    coord_index = {cid: i for i, cid in enumerate(coords)}

    old_values = dict(round_spec.old_values)
    for cid in coords:
        if cid not in old_values:
            # Bias coordinates without an explicit old value still have a
            # well-defined old point of zero only if declared so; require the
            # round registration to carry the old parameter point.
            raise ValueError(f'round {round_id}: missing old value for coordinate {cid!r}')
    for cid in round_spec.locked:
        if cid not in coord_index:
            raise ValueError(f'round {round_id}: locked coordinate {cid!r} not in coordinate universe')

    rows: list[LogicalRow] = []
    for key in sorted(merged):
        row = merged[key]
        vector = [0.0] * len(coords)
        for cid, value in row.resolved:
            vector[coord_index[cid]] = value
        rows.append(LogicalRow(obs=row.obs, shard_id=row.shard_id, intake_seq=row.intake_seq,
                               resolved=row.resolved, vector=tuple(vector)))

    conflict_tuple = tuple(conflicts)
    gate = GateReport(
        complete=not missing and not conflict_tuple,
        blocked=bool(conflict_tuple),
        expected_shards=tuple(round_spec.expected_shards),
        present_shards=present_shards,
        withdrawn_shards=tuple(sorted(withdrawn_shards)),
        missing_shards=missing,
        duplicate_submissions=duplicate_submissions,
        duplicate_observations=tuple(duplicate_notes),
        conflicts=conflict_tuple,
        valid_observations=len(rows),
        revoked_stations=tuple(sorted(revoked_stations)),
        corrected_stations=tuple(sorted(corrected_stations)),
    )
    content = {
        'round_id': round_id,
        'coords': coords,
        'old_values': {cid: old_values[cid] for cid in coords},
        'locked': tuple(sorted(round_spec.locked)),
        'rows': [[row.obs.obs_id, row.obs.version, row.obs.station, row.obs.weight,
                  row.obs.residual, list(row.resolved)] for row in rows],
    }
    batch = LogicalBatch(
        round_id=round_id,
        coords=coords,
        old_values={cid: float(old_values[cid]) for cid in coords},
        locked=tuple(sorted(round_spec.locked)),
        rows=tuple(rows),
        gate=gate,
        registry_snapshot=registry.snapshot(),
        fingerprint=fingerprint(content),
        combo_refs=tuple((c.name, dict(c.coefficients)) for c in round_spec.combos),
    )
    return batch


def resolved_query_vector(item_coefficients: Mapping[str, float], station: str,
                           registry: ParameterRegistry, coords: tuple[str, ...]):
    """Resolve a holdout/combo coefficient map into a vector over batch coords."""
    index = {cid: i for i, cid in enumerate(coords)}
    vector = [0.0] * len(coords)
    resolved = {}
    for ref, value in item_coefficients.items():
        cid = registry.resolve(ref, station)
        resolved[cid] = float(value)
        if cid not in index:
            raise ValueError(f'coordinate {cid!r} absent from release coordinate universe')
        vector[index[cid]] = float(value)
    return tuple(vector), tuple(sorted(resolved.items()))


def batch_to_dict(batch: LogicalBatch) -> dict:
    return {
        'round_id': batch.round_id,
        'coords': list(batch.coords),
        'old_values': dict(batch.old_values),
        'locked': list(batch.locked),
        'fingerprint': batch.fingerprint,
        'registry': batch.registry_snapshot.to_dict(),
        'combo_refs': [{'name': name, 'coefficients': dict(coeffs)}
                       for name, coeffs in batch.combo_refs],
        'gate': batch.gate.to_dict(),
        'rows': [
            {'obs': row.obs.to_dict(), 'shard_id': row.shard_id,
             'intake_seq': row.intake_seq, 'resolved': [list(pair) for pair in row.resolved],
             'vector': list(row.vector)}
            for row in batch.rows],
    }


def batch_from_dict(data: Mapping) -> LogicalBatch:
    registry = ParameterRegistry.from_dict(dict(data.get('registry', {})))
    rows = []
    for raw in data.get('rows', ()):
        obs = Observation.from_dict(raw['obs'])
        rows.append(LogicalRow(
            obs=obs, shard_id=str(raw['shard_id']), intake_seq=int(raw['intake_seq']),
            resolved=tuple((str(cid), float(value)) for cid, value in raw['resolved']),
            vector=tuple(float(v) for v in raw['vector'])))
    gate_data = dict(data.get('gate', {}))
    gate = GateReport(
        complete=bool(gate_data.get('complete', True)),
        blocked=bool(gate_data.get('blocked', False)),
        expected_shards=tuple(gate_data.get('expected_shards', ())),
        present_shards=tuple(gate_data.get('present_shards', ())),
        withdrawn_shards=tuple(gate_data.get('withdrawn_shards', ())),
        missing_shards=tuple(gate_data.get('missing_shards', ())),
        duplicate_submissions=int(gate_data.get('duplicate_submissions', 0)),
        duplicate_observations=tuple(
            DuplicateNote(kind=d['kind'], key=d['key'], kept=d['kept'], copies=int(d['copies']))
            for d in gate_data.get('duplicate_observations', ())),
        conflicts=tuple(gate_data.get('conflicts', ())),
        valid_observations=int(gate_data.get('valid_observations', len(rows))),
        revoked_stations=tuple(gate_data.get('revoked_stations', ())),
        corrected_stations=tuple(gate_data.get('corrected_stations', ())))
    combo_refs = tuple((str(c['name']), {str(k): float(v) for k, v in c['coefficients'].items()})
                       for c in data.get('combo_refs', ()))
    return LogicalBatch(
        round_id=str(data['round_id']),
        coords=tuple(data['coords']),
        old_values={str(k): float(v) for k, v in data.get('old_values', {}).items()},
        locked=tuple(data.get('locked', ())),
        rows=tuple(rows),
        gate=gate,
        registry_snapshot=registry,
        fingerprint=str(data.get('fingerprint', '')),
        combo_refs=combo_refs)
