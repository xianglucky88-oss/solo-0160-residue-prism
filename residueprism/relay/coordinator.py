"""The coordination end: intake ledger, immutable releases and queries."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .assembly import (Intake, StationControl, assemble, batch_from_dict,
                       batch_to_dict)
from .engine import Calibration, calibrate
from .errors import ModelError, RelayError, UnknownRelease
from .model import (BLOCKED, PUBLISHED, HoldoutBatch, RoundSpec, Shard)
from .registry import ParameterRegistry
from .report import (BatchAnswer, answer_against_release,
                     build_training_report, incomplete_batch_answer)


@dataclass(frozen=True, slots=True)
class PublishOutcome:
    ok: bool
    round_id: str
    release: 'Release | None'
    reasons: tuple[str, ...]
    gate: dict[str, Any]
    reused: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            'ok': self.ok,
            'round_id': self.round_id,
            'release_id': self.release.id if self.release else None,
            'version': self.release.version if self.release else None,
            'reused': self.reused,
            'reasons': list(self.reasons),
            'gate': self.gate,
        }


@dataclass(frozen=True, slots=True)
class Release:
    id: str
    round_id: str
    version: int
    seq: int
    fingerprint: str
    batch: Any  # LogicalBatch
    calibration: Calibration
    report: dict[str, Any]
    control_summary: dict[str, str]

    def summary(self) -> dict[str, Any]:
        return {
            'release_id': self.id,
            'round_id': self.round_id,
            'version': self.version,
            'seq': self.seq,
            'fingerprint': self.fingerprint,
            'status': PUBLISHED,
            'observations': len(self.batch.rows),
            'coordinates': list(self.batch.coords),
            'rank': self.calibration.rank,
            'nullity': self.calibration.nullity,
            'optimal_loss': self.calibration.loss_optimal,
            'revoked_stations': list(self.batch.gate.revoked_stations),
            'corrected_stations': list(self.batch.gate.corrected_stations),
            'control_summary': dict(self.control_summary),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'round_id': self.round_id,
            'version': self.version,
            'seq': self.seq,
            'fingerprint': self.fingerprint,
            'control_summary': dict(self.control_summary),
            'batch': batch_to_dict(self.batch),
            'report': self.report,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'Release':
        batch = batch_from_dict(dict(data['batch']))
        calibration = calibrate(batch)
        return cls(
            id=str(data['id']), round_id=str(data['round_id']),
            version=int(data['version']), seq=int(data['seq']),
            fingerprint=str(data['fingerprint']), batch=batch,
            calibration=calibration, report=dict(data.get('report', {})),
            control_summary={str(k): str(v) for k, v in dict(data.get('control_summary', {})).items()})


class Coordinator:
    """In-memory (and optionally directory-persisted) coordination ledger."""

    def __init__(self, registry: ParameterRegistry | None = None,
                 store_dir: str | os.PathLike[str] | None = None):
        self.registry = registry or ParameterRegistry()
        self.store_dir = Path(store_dir) if store_dir is not None else None
        self.rounds: dict[str, RoundSpec] = {}
        self.batches: dict[str, HoldoutBatch] = {}
        self.intakes: list[Intake] = []
        self.controls: dict[tuple[str, str], StationControl] = {}
        self.releases: list[Release] = []
        self.release_index: dict[str, Release] = {}
        self.round_versions: dict[str, int] = {}
        self.last_gate: dict[str, dict[str, Any]] = {}
        self.last_blocked: dict[str, tuple[str, ...]] = {}
        self._intake_seq = 0
        self._op_seq = 0
        self._release_seq = 0
        if self.store_dir is not None:
            self.store_dir.mkdir(parents=True, exist_ok=True)
            (self.store_dir / 'releases').mkdir(exist_ok=True)
            self._load_state()

    # ------------------------------------------------------------------ setup
    def register_round(self, spec: RoundSpec) -> None:
        if not isinstance(spec, RoundSpec):
            raise ModelError('register_round expects a RoundSpec')
        self.rounds[spec.round_id] = spec
        self._save_state()

    def register_batch(self, batch: HoldoutBatch) -> None:
        if not isinstance(batch, HoldoutBatch):
            raise ModelError('register_batch expects a HoldoutBatch')
        self.batches[batch.batch_id] = batch
        self._save_state()

    def merge_registry(self, registry: ParameterRegistry) -> None:
        for cid, spec in registry.coordinates.items():
            self.registry.declare(cid, spec.kind, spec.station)
        for alias, cid in registry.aliases.items():
            self.registry.add_alias(alias, cid)
        self._save_state()

    # ------------------------------------------------------------- intake ops
    def receive(self, shard: Shard) -> Intake:
        if not isinstance(shard, Shard):
            raise ModelError('receive expects a Shard')
        self._intake_seq += 1
        intake = Intake(seq=self._intake_seq, shard=shard)
        self.intakes.append(intake)
        self._save_state()
        return intake

    def revoke_station(self, round_id: str, station: str) -> StationControl:
        if round_id not in self.rounds:
            raise ModelError(f'unknown round {round_id!r}')
        self._op_seq += 1
        control = StationControl(action='revoke', seq=self._op_seq)
        self.controls[(round_id, station)] = control
        self._save_state()
        return control

    def correct_station(self, round_id: str, station: str,
                        shards: list[Shard] | tuple[Shard, ...]) -> StationControl:
        if round_id not in self.rounds:
            raise ModelError(f'unknown round {round_id!r}')
        intake_ids: list[int] = []
        for shard in shards:
            if shard.round_id != round_id or shard.station != station:
                raise ModelError('correction shards must match the round and station')
            intake_ids.append(self.receive(shard).seq)
        self._op_seq += 1
        control = StationControl(action='correct', seq=self._op_seq,
                                 intake_ids=tuple(intake_ids))
        self.controls[(round_id, station)] = control
        self._save_state()
        return control

    def apply_changes(self, round_id: str, changes) -> dict[str, StationControl]:
        """Apply a batch of station changes; each change is a mapping with
        ``station`` and ``action`` (``revoke`` or ``correct`` plus ``shards``)."""
        result = {}
        for change in changes:
            station = str(change['station'])
            action = str(change.get('action', 'revoke'))
            if action == 'revoke':
                result[station] = self.revoke_station(round_id, station)
            elif action == 'correct':
                shards = change.get('shards', ())
                result[station] = self.correct_station(round_id, station, shards)
            else:
                raise ModelError(f'unknown station change action {action!r}')
        return result

    # ------------------------------------------------------------ publication
    def _controls_for_round(self, round_id: str) -> dict[str, StationControl]:
        return {station: control for (r, station), control in self.controls.items()
                if r == round_id}

    def publish_round(self, round_id: str, combos=None) -> PublishOutcome:
        spec = self.rounds.get(round_id)
        if spec is None:
            raise ModelError(f'unknown round {round_id!r}')
        if combos is not None:
            from dataclasses import replace
            effective_spec = replace(spec, combos=tuple(combos))
        else:
            effective_spec = spec
        round_batches = tuple(b for b in self.batches.values() if b.round_id == round_id)
        controls = self._controls_for_round(round_id)
        batch = assemble(effective_spec, self.registry, self.intakes, controls, round_batches)
        gate_dict = batch.gate.to_dict()
        self.last_gate[round_id] = gate_dict

        if batch.gate.blocked:
            self.last_blocked[round_id] = tuple(batch.gate.conflicts)
            self._save_state()
            return PublishOutcome(ok=False, round_id=round_id, release=None,
                                  reasons=batch.gate.conflicts, gate=gate_dict)

        calibration = calibrate(batch, effective_spec.combos)
        report = build_training_report(batch, calibration)

        # Idempotent re-publication of the same logical material returns the
        # existing immutable release (repeated reporting counted once).
        for existing in self.releases:
            if existing.round_id == round_id and existing.fingerprint == batch.fingerprint:
                return PublishOutcome(ok=True, round_id=round_id, release=existing,
                                      reasons=(), gate=gate_dict, reused=True)

        version = self.round_versions.get(round_id, 0) + 1
        self.round_versions[round_id] = version
        self._release_seq += 1
        release_id = f'{round_id}#v{version}'
        control_summary = {
            station: control.action for station, control in sorted(controls.items())
        }
        release = Release(id=release_id, round_id=round_id, version=version,
                          seq=self._release_seq, fingerprint=batch.fingerprint,
                          batch=batch, calibration=calibration, report=report,
                          control_summary=control_summary)
        self.releases.append(release)
        self.release_index[release_id] = release
        self._save_release(release)
        self._save_state()
        return PublishOutcome(ok=True, round_id=round_id, release=release,
                              reasons=(), gate=gate_dict)

    def publish_strict(self, round_id: str, combos=None) -> Release:
        outcome = self.publish_round(round_id, combos=combos)
        if not outcome.ok:
            from .errors import PublicationBlocked
            raise PublicationBlocked(outcome.reasons)
        assert outcome.release is not None
        return outcome.release

    # ------------------------------------------------------------- retrieval
    def latest_release(self, round_id: str) -> Release | None:
        candidates = [r for r in self.releases if r.round_id == round_id]
        return candidates[-1] if candidates else None

    def resolve_release(self, round_id: str | None, ref: str) -> Release | None:
        if ref == 'latest':
            if round_id is None:
                raise ModelError('latest release requires a round id')
            return self.latest_release(round_id)
        if ref in self.release_index:
            return self.release_index[ref]
        # Tolerate "R1/v2" or "R1@v2" spellings of the canonical "R1#v2".
        for sep in ('#v', '/v', '@v'):
            if sep in ref:
                head, tail = ref.rsplit(sep, 1)
                canonical = f'{head}#v{tail}'
                if canonical in self.release_index:
                    return self.release_index[canonical]
        if round_id is not None and ref == f'{round_id}#latest':
            return self.latest_release(round_id)
        return None

    def list_versions(self, round_id: str) -> list[dict[str, Any]]:
        return [r.summary() for r in self.releases if r.round_id == round_id]

    def answer_batch(self, batch_id: str, release_ref: str = 'latest') -> BatchAnswer:
        batch = self.batches.get(batch_id)
        if batch is None:
            raise ModelError(f'unknown pre-registered holdout batch {batch_id!r}')
        release = self.resolve_release(batch.round_id, release_ref)
        if release is None:
            reasons = [f'requested release {release_ref!r} is not a published version '
                       f'of round {batch.round_id}']
            blocked = self.last_blocked.get(batch.round_id)
            if blocked:
                reasons.extend(blocked)
            elif not any(r.round_id == batch.round_id for r in self.releases):
                reasons.append('no release has been published for this round; the '
                               'observation version is missing shards or has a '
                               'same-number/same-version conflict (资料未齐)')
            return incomplete_batch_answer(batch, release_ref, tuple(reasons))
        return answer_against_release(batch, release_ref, release.id, release.calibration)

    # ------------------------------------------------------------ persistence
    def _state_path(self) -> Path | None:
        return self.store_dir / 'state.json' if self.store_dir else None

    def _save_state(self) -> None:
        path = self._state_path()
        if path is None:
            return
        state = {
            'registry': self.registry.to_dict(),
            'rounds': [spec.to_dict() for spec in self.rounds.values()],
            'batches': [b.to_dict() for b in self.batches.values()],
            'intakes': [{'seq': it.seq, 'shard': it.shard.to_dict()} for it in self.intakes],
            'controls': [
                {'round_id': r, 'station': s, 'action': c.action, 'seq': c.seq,
                 'intake_ids': list(c.intake_ids)}
                for (r, s), c in sorted(self.controls.items(), key=lambda kv: kv[1].seq)],
            'round_versions': dict(self.round_versions),
            'release_ids': [r.id for r in self.releases],
            'seq': {'intake': self._intake_seq, 'op': self._op_seq,
                    'release': self._release_seq},
            'last_gate': self.last_gate,
            'last_blocked': {k: list(v) for k, v in self.last_blocked.items()},
        }
        self._atomic_write_json(path, state)

    def _save_release(self, release: Release) -> None:
        if self.store_dir is None:
            return
        safe = release.id.replace('/', '_').replace('#', '__')
        self._atomic_write_json(self.store_dir / 'releases' / f'{safe}.json',
                                release.to_dict())

    @staticmethod
    def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2,
                          sort_keys=False)
                handle.write('\n')
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _load_state(self) -> None:
        path = self._state_path()
        if path is None or not path.exists():
            return
        with open(path, encoding='utf-8') as handle:
            state = json.load(handle)
        self.registry = ParameterRegistry.from_dict(state.get('registry', {}))
        self.rounds = {s['round_id']: RoundSpec.from_dict(s) for s in state.get('rounds', ())}
        self.batches = {b['batch_id']: HoldoutBatch.from_dict(b) for b in state.get('batches', ())}
        from .model import Shard as _Shard
        self.intakes = [Intake(seq=int(i['seq']), shard=_Shard.from_dict(i['shard']))
                        for i in state.get('intakes', ())]
        self._intake_seq = int(state.get('seq', {}).get('intake', len(self.intakes)))
        self._op_seq = int(state.get('seq', {}).get('op', 0))
        self._release_seq = int(state.get('seq', {}).get('release', 0))
        self.round_versions = {k: int(v) for k, v in state.get('round_versions', {}).items()}
        self.last_gate = dict(state.get('last_gate', {}))
        self.last_blocked = {k: tuple(v) for k, v in state.get('last_blocked', {}).items()}
        self.controls = {}
        for c in state.get('controls', ()):
            self.controls[(c['round_id'], c['station'])] = StationControl(
                action=c['action'], seq=int(c.get('seq', 0)),
                intake_ids=tuple(int(x) for x in c.get('intake_ids', ())))
        for release_id in state.get('release_ids', ()):
            safe = release_id.replace('/', '_').replace('#', '__')
            rpath = self.store_dir / 'releases' / f'{safe}.json'
            if not rpath.exists():
                raise RelayError(f'persisted release file missing for {release_id!r}')
            with open(rpath, encoding='utf-8') as handle:
                release = Release.from_dict(json.load(handle))
            self.releases.append(release)
            self.release_index[release.id] = release
