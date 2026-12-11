"""Immutable domain records and JSON conversion for the relay layer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..numbers import scalar
from .errors import SubmissionError

# Query / batch status markers (the Chinese labels are part of the contract).
STATUS_OK = 'ok'                 # 所有合法最优更新下预测相同，返回数值
STATUS_NON_UNIQUE = 'non_unique'  # 无唯一值
STATUS_INCOMPLETE = 'incomplete'  # 资料未齐

# Gate / publication outcomes.
PUBLISHED = 'published'
BLOCKED = 'blocked'

BIAS_REF = 'bias'  # coefficient key meaning "the submitting station's bias"


def _finite(value: Any, label: str) -> float:
    try:
        result = scalar(value, label)
    except Exception as exc:  # scalar raises ModelError
        raise SubmissionError(str(exc)) from exc
    return result


def _str_tuple(values: Any, label: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        raise SubmissionError(f'{label} must be a list of strings')
    try:
        return tuple(str(v) for v in values)
    except TypeError as exc:
        raise SubmissionError(f'{label} must be an iterable of strings') from exc


def canonical_json(obj: Any) -> str:
    """Deterministic JSON text used for fingerprints and equality signatures."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False)


def fingerprint(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode('utf-8')).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class CoordinateSpec:
    """One canonical parameter coordinate.

    ``kind`` is ``'common'`` for device common parameters or ``'bias'`` for a
    station bias.  A bias coordinate has ``station`` set.
    """

    cid: str
    kind: str = 'common'
    station: str | None = None

    def __post_init__(self):
        if not isinstance(self.cid, str) or not self.cid:
            raise SubmissionError('coordinate id must be a non-empty string')
        if self.kind not in ('common', 'bias'):
            raise SubmissionError(f'unknown coordinate kind {self.kind!r}')
        if self.kind == 'bias' and not self.station:
            object.__setattr__(self, 'station', self.cid[5:] if self.cid.startswith('bias:') else self.cid)

    def to_dict(self) -> dict[str, Any]:
        return {'id': self.cid, 'kind': self.kind, 'station': self.station}


@dataclass(frozen=True, slots=True)
class Observation:
    """One valid observation row as kept by a station.

    ``residual`` is the residual at the old parameter point under the library
    convention ``model_prediction - reading``; ``coefficients`` map parameter
    references (canonical ids, registered aliases, or the ``bias`` token) to
    the per-coordinate derivatives at that old point.
    """

    obs_id: str
    version: str
    station: str
    weight: float
    residual: float
    coefficients: Mapping[str, float] = field(default_factory=dict)
    reading: float | None = None
    prediction_old: float | None = None

    def __post_init__(self):
        if not isinstance(self.obs_id, str) or not self.obs_id:
            raise SubmissionError('observation id is required')
        if not isinstance(self.version, str) or not self.version:
            raise SubmissionError(f'observation {self.obs_id}: version is required')
        if not isinstance(self.station, str) or not self.station:
            raise SubmissionError(f'observation {self.obs_id}: station is required')
        w = _finite(self.weight, f'observation {self.obs_id} weight')
        if w <= 0.0:
            raise SubmissionError(f'observation {self.obs_id}: weight must be strictly positive')
        object.__setattr__(self, 'weight', w)
        object.__setattr__(self, 'residual', _finite(self.residual, f'observation {self.obs_id} residual'))
        coeff: dict[str, float] = {}
        for key, value in dict(self.coefficients).items():
            if not isinstance(key, str) or not key:
                raise SubmissionError(f'observation {self.obs_id}: coefficient keys must be strings')
            coeff[key] = _finite(value, f'observation {self.obs_id} coefficient {key}')
        object.__setattr__(self, 'coefficients', dict(sorted(coeff.items())))
        if self.reading is not None:
            object.__setattr__(self, 'reading', _finite(self.reading, f'observation {self.obs_id} reading'))
        if self.prediction_old is not None:
            object.__setattr__(self, 'prediction_old',
                               _finite(self.prediction_old, f'observation {self.obs_id} prediction_old'))
        if (self.reading is not None and self.prediction_old is not None):
            expected = self.prediction_old - self.reading
            if abs(expected - self.residual) > 1e-9 * max(1.0, abs(expected), abs(self.residual)):
                raise SubmissionError(
                    f'observation {self.obs_id}: residual {self.residual!r} is not '
                    f'prediction_old - reading = {expected!r}')

    def key(self) -> tuple[str, str]:
        return (self.obs_id, self.version)

    def signature(self, resolved: Mapping[str, float]) -> tuple[Any, ...]:
        """Content signature after alias resolution (attribution-independent)."""
        return (self.station, self.weight, self.residual, tuple(sorted(resolved.items())),
                self.reading, self.prediction_old)

    def to_dict(self) -> dict[str, Any]:
        return {
            'obs_id': self.obs_id,
            'version': self.version,
            'station': self.station,
            'weight': self.weight,
            'residual': self.residual,
            'coefficients': dict(self.coefficients),
            'reading': self.reading,
            'prediction_old': self.prediction_old,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'Observation':
        if not isinstance(data, Mapping):
            raise SubmissionError('observation must be an object')
        coeff = data.get('coefficients') or {}
        if not isinstance(coeff, Mapping):
            raise SubmissionError('observation coefficients must be an object')
        return cls(
            obs_id=str(data['obs_id']),
            version=str(data.get('version') or data.get('round_id') or ''),
            station=str(data['station']),
            weight=data.get('weight', 1.0),
            residual=data['residual'],
            coefficients={str(k): v for k, v in coeff.items()},
            reading=data.get('reading'),
            prediction_old=data.get('prediction_old', data.get('prediction')),
        )


@dataclass(frozen=True, slots=True)
class Shard:
    """One station shard submission for an observation round."""

    round_id: str
    shard_id: str
    station: str
    observations: tuple[Observation, ...]
    revision: int = 1

    def __post_init__(self):
        if not isinstance(self.round_id, str) or not self.round_id:
            raise SubmissionError('round id is required')
        if not isinstance(self.shard_id, str) or not self.shard_id:
            raise SubmissionError('shard id is required')
        if not isinstance(self.station, str) or not self.station:
            raise SubmissionError(f'shard {self.shard_id}: station is required')
        obs = tuple(self.observations)
        if any(not isinstance(o, Observation) for o in obs):
            raise SubmissionError(f'shard {self.shard_id}: observations must be Observation records')
        for o in obs:
            if o.station != self.station:
                raise SubmissionError(
                    f'shard {self.shard_id} station {self.station!r} disagrees with '
                    f'observation {o.obs_id} station {o.station!r}')
        if type(self.revision) is not int or self.revision < 1:
            raise SubmissionError(f'shard {self.shard_id}: revision must be a positive integer')
        object.__setattr__(self, 'observations', obs)

    def signature(self) -> str:
        return fingerprint([o.to_dict() for o in self.observations])

    def to_dict(self) -> dict[str, Any]:
        return {
            'round_id': self.round_id,
            'shard_id': self.shard_id,
            'station': self.station,
            'revision': self.revision,
            'observations': [o.to_dict() for o in self.observations],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'Shard':
        if not isinstance(data, Mapping):
            raise SubmissionError('shard must be an object')
        obs_data = data.get('observations', ())
        if not isinstance(obs_data, (list, tuple)):
            raise SubmissionError('shard observations must be a list')
        return cls(
            round_id=str(data['round_id']),
            shard_id=str(data['shard_id']),
            station=str(data['station']),
            observations=tuple(Observation.from_dict(o) for o in obs_data),
            revision=int(data.get('revision', 1)),
        )


@dataclass(frozen=True, slots=True)
class ComboRequest:
    """A queried linear combination of common (or any canonical) parameters."""

    name: str
    coefficients: Mapping[str, float]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise SubmissionError('combination name is required')
        coeff = {str(k): _finite(v, f'combination {self.name} coefficient')
                 for k, v in dict(self.coefficients).items()}
        object.__setattr__(self, 'coefficients', dict(sorted(coeff.items())))

    def to_dict(self) -> dict[str, Any]:
        return {'name': self.name, 'coefficients': dict(self.coefficients)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'ComboRequest':
        return cls(name=str(data['name']), coefficients=data.get('coefficients') or {})


@dataclass(frozen=True, slots=True)
class RoundSpec:
    """Registration of one complete observation version (round)."""

    round_id: str
    expected_shards: tuple[str, ...] = ()
    shard_stations: Mapping[str, str] = field(default_factory=dict)
    old_values: Mapping[str, float] = field(default_factory=dict)
    locked: tuple[str, ...] = ()
    combos: tuple[ComboRequest, ...] = ()

    def __post_init__(self):
        if not isinstance(self.round_id, str) or not self.round_id:
            raise SubmissionError('round id is required')
        object.__setattr__(self, 'expected_shards', _str_tuple(self.expected_shards, 'expected_shards'))
        stations = {str(k): str(v) for k, v in dict(self.shard_stations).items()}
        object.__setattr__(self, 'shard_stations', dict(sorted(stations.items())))
        old = {str(k): _finite(v, f'old value of {k}') for k, v in dict(self.old_values).items()}
        object.__setattr__(self, 'old_values', dict(sorted(old.items())))
        object.__setattr__(self, 'locked', tuple(sorted(_str_tuple(self.locked, 'locked'))))
        combos = tuple(self.combos)
        if any(not isinstance(c, ComboRequest) for c in combos):
            raise SubmissionError('combos must be ComboRequest records')
        object.__setattr__(self, 'combos', combos)
        if len(set(self.expected_shards)) != len(self.expected_shards):
            raise SubmissionError(f'round {self.round_id}: duplicate expected shard ids')

    def to_dict(self) -> dict[str, Any]:
        return {
            'round_id': self.round_id,
            'expected_shards': list(self.expected_shards),
            'shard_stations': dict(self.shard_stations),
            'old_values': dict(self.old_values),
            'locked': list(self.locked),
            'combos': [c.to_dict() for c in self.combos],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'RoundSpec':
        combos = [ComboRequest.from_dict(c) for c in (data.get('combos') or ())]
        return cls(
            round_id=str(data['round_id']),
            expected_shards=data.get('expected_shards', ()),
            shard_stations=data.get('shard_stations', {}) or {},
            old_values=data.get('old_values', {}) or {},
            locked=data.get('locked', ()),
            combos=tuple(combos),
        )


@dataclass(frozen=True, slots=True)
class QueryItem:
    """One pre-registered holdout query (a linearized prediction row)."""

    query_id: str
    station: str
    prediction_old: float
    coefficients: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.query_id, str) or not self.query_id:
            raise SubmissionError('query id is required')
        if not isinstance(self.station, str) or not self.station:
            raise SubmissionError(f'query {self.query_id}: station is required')
        object.__setattr__(self, 'prediction_old',
                           _finite(self.prediction_old, f'query {self.query_id} prediction_old'))
        coeff = {str(k): _finite(v, f'query {self.query_id} coefficient {k}')
                 for k, v in dict(self.coefficients).items()}
        object.__setattr__(self, 'coefficients', dict(sorted(coeff.items())))

    def to_dict(self) -> dict[str, Any]:
        return {'query_id': self.query_id, 'station': self.station,
                'prediction_old': self.prediction_old, 'coefficients': dict(self.coefficients)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'QueryItem':
        return cls(
            query_id=str(data['query_id']),
            station=str(data['station']),
            prediction_old=data['prediction_old'],
            coefficients=data.get('coefficients') or {},
        )


@dataclass(frozen=True, slots=True)
class HoldoutBatch:
    """A pre-registered holdout batch bound to one observation round."""

    batch_id: str
    round_id: str
    items: tuple[QueryItem, ...]

    def __post_init__(self):
        if not isinstance(self.batch_id, str) or not self.batch_id:
            raise SubmissionError('batch id is required')
        if not isinstance(self.round_id, str) or not self.round_id:
            raise SubmissionError(f'batch {self.batch_id}: round id is required')
        items = tuple(self.items)
        if any(not isinstance(q, QueryItem) for q in items):
            raise SubmissionError(f'batch {self.batch_id}: items must be QueryItem records')
        ids = [q.query_id for q in items]
        if len(set(ids)) != len(ids):
            raise SubmissionError(f'batch {self.batch_id}: duplicate query ids')
        object.__setattr__(self, 'items', items)

    def to_dict(self) -> dict[str, Any]:
        return {'batch_id': self.batch_id, 'round_id': self.round_id,
                'items': [q.to_dict() for q in self.items]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'HoldoutBatch':
        return cls(batch_id=str(data['batch_id']), round_id=str(data['round_id']),
                   items=tuple(QueryItem.from_dict(q) for q in data.get('items', ())))
