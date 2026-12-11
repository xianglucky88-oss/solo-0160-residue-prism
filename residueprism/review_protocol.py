"""Canonical data records, JSON contract and immutable version archive.

The review protocol is file/JSON friendly (see ``review_cli``) and works with
plain Python objects.  Every release is an immutable snapshot identified by
``(job_id, version)`` and a content fingerprint.  Revision shards and
held-out batches carry their own ``job_id``/``version`` so mixed-version
material can be detected instead of silently merged.
"""

from __future__ import annotations

import json
import os
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ModelError
from .graph import ResidualGraph
from .nodes import Node
from .plan import compile_graph
from .numbers import scalar
from .review_errors import VersionConflictError

PROTOCOL = 'residueprism.review/v1'


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return 'sha256:' + hashlib.sha256(canonical_json(value).encode('utf-8')).hexdigest()


def _num(value, label):
    return scalar(value, label)


def _str(value, label, *, required=False):
    if value is None:
        if required:
            raise ModelError(f'{label} is required')
        return None
    text = str(value)
    if not text.strip():
        raise ModelError(f'{label} must be a nonempty string')
    return text


def _names(value, label):
    if value is None:
        return None
    if isinstance(value, str):
        value = (value,)
    result = tuple(str(name) for name in value)
    if any(not name.strip() for name in result) or len(set(result)) != len(result):
        raise ModelError(f'{label} must be distinct nonempty names')
    return result


def graph_to_dict(graph):
    if isinstance(graph, dict):
        return graph
    if not isinstance(graph, ResidualGraph):
        raise ModelError('graph must be a ResidualGraph or a graph spec dict')
    return {
        'nodes': [
            {'name': n.name, 'op': n.op, 'args': list(n.args),
             'scale': n.scale, 'offset': n.offset}
            for n in graph.nodes
        ],
        'outputs': list(graph.outputs),
    }


def graph_from_spec(spec):
    if spec is None:
        return None
    if isinstance(spec, ResidualGraph):
        return spec
    if not isinstance(spec, dict):
        raise ModelError('graph spec must be a dict or ResidualGraph')
    raw_nodes = spec.get('nodes')
    if not isinstance(raw_nodes, (list, tuple)) or not raw_nodes:
        raise ModelError('graph spec requires a nonempty nodes list')
    nodes = []
    for index, raw in enumerate(raw_nodes):
        if not isinstance(raw, dict):
            raise ModelError(f'graph node {index} must be an object')
        args = raw.get('args', ())
        if isinstance(args, str):
            args = (args,)
        # Preserve explicit zero values (scale=0 is a legitimate affine gain).
        scale = float(raw['scale']) if 'scale' in raw and raw['scale'] is not None else 1.0
        offset = float(raw['offset']) if 'offset' in raw and raw['offset'] is not None else 0.0
        nodes.append(Node(
            _str(raw.get('name'), f'node {index} name', required=True),
            str(raw.get('op')),
            tuple(str(a) for a in args),
            scale=scale,
            offset=offset,
        ))
    outputs = _names(spec.get('outputs'), 'graph outputs')
    if outputs is None:
        outputs = tuple(n.name for n in nodes if n.op in ('input',))
    return ResidualGraph(tuple(nodes), outputs)


def input_names(graph):
    return tuple(node.name for node in graph.nodes if node.op == 'input')


# ---------------------------------------------------------------------------
# Release material
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ReleaseBundle:
    """Approved, retained same-version release material."""

    job_id: str
    version: str
    graph: object                      # ResidualGraph or graph spec dict
    point: tuple[float, ...]          # full input vector in input declaration order
    rows: tuple[str, ...] | None = None
    variables: tuple[str, ...] | None = None
    weights: tuple[float, ...] | None = None
    loss: float | None = None
    stop_status: str | None = None
    predict_graph: object = None        # optional single-sample prediction template
    prediction_outputs: tuple[str, ...] | None = None
    prediction_variables: tuple[str, ...] | None = None
    sample_manifest: dict | None = None
    locks: tuple[dict, ...] | None = None
    order_id: str | None = None
    fingerprint: str | None = None

    def graph_obj(self):
        return graph_from_spec(self.graph)

    def predict_graph_obj(self):
        return graph_from_spec(self.predict_graph)

    def content_dict(self):
        return {
            'job_id': self.job_id,
            'version': self.version,
            'graph': graph_to_dict(self.graph),
            'rows': list(self.rows) if self.rows is not None else None,
            'variables': list(self.variables) if self.variables is not None else None,
            'point': [float(v) for v in self.point],
            'weights': list(self.weights) if self.weights is not None else None,
            'loss': self.loss,
            'stop_status': self.stop_status,
            'predict_graph': graph_to_dict(self.predict_graph) if self.predict_graph is not None else None,
            'prediction_outputs': list(self.prediction_outputs) if self.prediction_outputs is not None else None,
            'prediction_variables': list(self.prediction_variables) if self.prediction_variables is not None else None,
            'sample_manifest': self.sample_manifest,
            'locks': [dict(item) for item in self.locks] if self.locks is not None else None,
        }

    def to_dict(self):
        data = self.content_dict()
        data['fingerprint'] = self.fingerprint or fingerprint(self.content_dict())
        data['order_id'] = self.order_id
        return data

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ModelError('release must be an object')
        job_id = _str(data.get('job_id', data.get('job')), 'job_id', required=True)
        version = _str(data.get('version', data.get('release_version', data.get('edition'))),
                        'version', required=True)
        graph = data.get('graph')
        if graph is None and 'nodes' in data:
            graph = data
        if graph is None:
            raise ModelError('release requires a graph declaration')
        point = data.get('point', data.get('release_point', data.get('coordinates')))
        if point is None:
            params = data.get('parameters', data.get('published_parameters'))
            if isinstance(params, dict):
                graph_obj = graph_from_spec(graph)
                names = input_names(graph_obj)
                point = [float(params.get(name, 0.0)) for name in names]
            else:
                raise ModelError('release requires the full input point')
        point = tuple(_num(v, 'release point coordinate') for v in point)
        weights = data.get('weights')
        if weights is not None:
            weights = tuple(_num(v, 'release weight') for v in weights)
        locks = data.get('locks')
        if locks is not None:
            locks = tuple(dict(item) for item in locks)
        bundle = cls(
            job_id=job_id,
            version=version,
            graph=graph,
            point=point,
            rows=_names(data.get('rows', data.get('residual_rows')), 'rows'),
            variables=_names(data.get('variables', data.get('free_variables', data.get('parameters'))),
                              'variables'),
            weights=weights,
            loss=_num(data['loss'], 'loss') if data.get('loss') is not None else None,
            stop_status=data.get('stop_status', data.get('status')),
            predict_graph=data.get('predict_graph'),
            prediction_outputs=_names(data.get('prediction_outputs', data.get('predictions')),
                                      'prediction_outputs'),
            prediction_variables=_names(data.get('prediction_variables'),
                                         'prediction_variables'),
            sample_manifest=data.get('sample_manifest'),
            locks=locks,
            order_id=data.get('order_id'),
            fingerprint=data.get('fingerprint'),
        )
        if bundle.fingerprint is None:
            object.__setattr__(bundle, 'fingerprint', fingerprint(bundle.content_dict()))
        return bundle


@dataclass(frozen=True, slots=True)
class PreparedRelease:
    bundle: ReleaseBundle
    plan: object
    input_names: tuple[str, ...]
    free_positions: tuple[int, ...]
    weights: tuple[float, ...]
    fingerprint: str
    predict_plan: object | None = None
    predict_input_names: tuple[str, ...] | None = None
    predict_variables: tuple[str, ...] | None = None


def prepare_release(bundle):
    """Compile and validate the release's actual weighted fit objective."""
    graph = bundle.graph_obj()
    names = input_names(graph)
    if len(bundle.point) != len(names):
        raise ModelError(
            f'release point has {len(bundle.point)} coordinates but graph declares '
            f'{len(names)} inputs {names!r}')
    rows = bundle.rows if bundle.rows is not None else graph.outputs
    variables = bundle.variables
    plan = compile_graph(graph, rows=rows, variables=variables)
    weights = bundle.weights
    if weights is None:
        weights = (1.0,) * len(plan.layout.rows)
    else:
        if len(weights) != len(plan.layout.rows):
            raise ModelError('release weights must cover every selected row')
        if any(w <= 0.0 for w in weights):
            raise ModelError('release weights must be strictly positive')
    predict_plan = None
    predict_input_names = None
    predict_variables = None
    if bundle.predict_graph is not None:
        pg = bundle.predict_graph_obj()
        predict_input_names = input_names(pg)
        predict_variables = (bundle.prediction_variables
                              if bundle.prediction_variables is not None
                              else bundle.variables)
        predict_plan = compile_graph(pg, rows=bundle.prediction_outputs,
                                      variables=predict_variables)
        if len(bundle.point) != len(names):
            pass  # fit graph point length already validated above
    return PreparedRelease(
        bundle=bundle,
        plan=plan,
        input_names=names,
        free_positions=plan.layout.movable,
        weights=weights,
        fingerprint=bundle.fingerprint or fingerprint(bundle.content_dict()),
        predict_plan=predict_plan,
        predict_input_names=predict_input_names,
        predict_variables=predict_variables,
    )


# ---------------------------------------------------------------------------
# Revision shards and aggregation
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Change:
    input: str
    value: float | None = None
    delta: float | None = None

    def to_dict(self):
        out = {'input': self.input}
        if self.value is not None:
            out['value'] = self.value
        if self.delta is not None:
            out['delta'] = self.delta
        return out

    @classmethod
    def coerce(cls, data):
        if isinstance(data, Change):
            return data
        if not isinstance(data, dict):
            raise ModelError('revision change must be an object')
        name = data.get('input', data.get('name', data.get('coordinate', data.get('node'))))
        if name is None:
            raise ModelError('revision change requires an input coordinate name')
        value = data.get('value', data.get('new_value', data.get('new', data.get('reading'))))
        delta = data.get('delta', data.get('change', data.get('difference')))
        if value is not None:
            value = _num(value, 'revision value')
        if delta is not None:
            delta = _num(delta, 'revision delta')
        if value is None and delta is None:
            raise ModelError('revision change requires value or delta')
        return cls(str(name), value=value, delta=delta)


@dataclass(frozen=True, slots=True)
class RevisionRecord:
    sample_id: str
    changes: tuple[Change, ...]

    def to_dict(self):
        return {'sample_id': self.sample_id,
                'changes': [c.to_dict() for c in self.changes]}

    @classmethod
    def coerce(cls, data):
        if isinstance(data, RevisionRecord):
            return data
        if not isinstance(data, dict):
            raise ModelError('revision record must be an object')
        sample_id = _str(data.get('sample_id', data.get('sample', data.get('id'))),
                         'sample_id', required=True)
        raw_changes = data.get('changes')
        if raw_changes is None:
            # Flat form: {"sample_id": ..., "input": name, "value": ...}
            if 'input' in data or 'name' in data:
                raw_changes = [data]
            else:
                raise ModelError(f'revision record {sample_id!r} has no changes')
        changes = tuple(Change.coerce(item) for item in raw_changes)
        if not changes:
            raise ModelError(f'revision record {sample_id!r} is empty')
        return cls(sample_id, changes)


@dataclass(frozen=True, slots=True)
class RevisionShard:
    shard_id: str
    station_id: str
    records: tuple[RevisionRecord, ...]
    job_id: str | None = None
    version: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            'shard_id': self.shard_id,
            'station_id': self.station_id,
            'job_id': self.job_id,
            'version': self.version,
            'records': [r.to_dict() for r in self.records],
            'metadata': self.metadata,
        }

    @classmethod
    def coerce(cls, data, index=0):
        if isinstance(data, RevisionShard):
            return data
        if not isinstance(data, dict):
            raise ModelError(f'revision shard {index} must be an object')
        shard_id = _str(data.get('shard_id', data.get('id', f'shard-{index}')),
                        'shard_id', required=True)
        station_id = _str(data.get('station_id', data.get('station', data.get('source'))),
                           'station_id', required=True)
        raw_records = data.get('records', data.get('revisions', data.get('entries', ())))
        records = tuple(RevisionRecord.coerce(item) for item in raw_records)
        return cls(
            shard_id=shard_id,
            station_id=station_id,
            records=records,
            job_id=data.get('job_id', data.get('job')),
            version=data.get('version', data.get('release_version', data.get('edition'))),
            metadata=dict(data.get('metadata') or {}),
        )


@dataclass(frozen=True, slots=True)
class AggregationResult:
    delta: tuple[float, ...]
    changed_inputs: tuple[str, ...]
    sample_ids: tuple[str, ...]
    shard_ids: tuple[str, ...]
    station_ids: tuple[str, ...]
    record_count: int
    change_count: int
    version_issues: tuple[dict, ...]
    missing: tuple[dict, ...]
    conflicts: tuple[dict, ...]
    unresolved: tuple[dict, ...]
    warnings: tuple[str, ...]

    @property
    def usable(self):
        return not (self.version_issues or self.conflicts or self.unresolved
                    or self.missing)


def aggregate_revisions(prepared, shards, *, expected_stations=None,
                         expected_shard_ids=None):
    """Merge shards into one canonical delta vector keyed by input coordinate.

    Re-sharding, record ordering and shard ordering cannot change the result:
    every change is resolved to a graph input position and summed/merged in
    canonical coordinate order.  Identical repeated changes merge; conflicting
    values are reported rather than silently last-wins.
    """
    names = prepared.input_names
    index_of = {name: i for i, name in enumerate(names)}
    n = len(names)
    delta = [0.0] * n
    # Canonical key -> (resulting value or None for explicit delta, provenance)
    resolved = {}
    sample_ids_seen = set()
    shard_ids, station_ids = [], []
    record_count = change_count = 0
    version_issues, conflicts, unresolved, missing, warnings = [], [], [], [], []

    expected_station_set = set(expected_stations or ())
    expected_shard_set = set(expected_shard_ids or ())
    seen_stations = set()
    seen_shards = set()

    release_job = prepared.bundle.job_id
    release_version = prepared.bundle.version

    for raw_shard in shards:
        shard = RevisionShard.coerce(raw_shard)
        if shard.shard_id in seen_shards:
            warnings.append(f'duplicate shard id {shard.shard_id!r} merged once')
        seen_shards.add(shard.shard_id)
        shard_ids.append(shard.shard_id)
        if shard.station_id not in seen_stations:
            seen_stations.add(shard.station_id)
            station_ids.append(shard.station_id)
        if shard.job_id and shard.job_id != release_job:
            version_issues.append({
                'code': 'version_mismatch', 'shard_id': shard.shard_id,
                'station_id': shard.station_id,
                'expected_job_id': release_job, 'actual_job_id': shard.job_id})
        if shard.version and shard.version != release_version:
            version_issues.append({
                'code': 'version_mismatch', 'shard_id': shard.shard_id,
                'station_id': shard.station_id,
                'expected_version': release_version, 'actual_version': shard.version})
        for record in shard.records:
            record_count += 1
            sample_ids_seen.add(record.sample_id)
            for change in record.changes:
                change_count += 1
                if change.input not in index_of:
                    unresolved.append({
                        'code': 'unresolved_revision', 'shard_id': shard.shard_id,
                        'sample_id': record.sample_id, 'input': change.input})
                    continue
                pos = index_of[change.input]
                old_value = prepared.bundle.point[pos]
                if change.delta is not None:
                    d = change.delta
                    new_value = old_value + d
                else:
                    new_value = change.value
                    d = new_value - old_value
                key = (record.sample_id, change.input)
                if key in resolved:
                    prev_new, prev_d, provenance = resolved[key]
                    if abs(prev_new - new_value) > 1e-12 * max(1.0, abs(prev_new), abs(new_value)):
                        conflicts.append({
                            'code': 'revision_conflict', 'sample_id': record.sample_id,
                            'input': change.input,
                            'values': [prev_new, new_value],
                            'sources': [provenance, shard.shard_id]})
                        continue
                    # Identical (or numerically equal) revision: idempotent merge.
                    continue
                resolved[key] = (new_value, d, shard.shard_id)
                delta[pos] += d

    if expected_station_set:
        for station in sorted(expected_station_set - seen_stations):
            missing.append({'code': 'missing_materials', 'kind': 'station',
                            'identifier': station})
    if expected_shard_set:
        for shard_id in sorted(expected_shard_set - seen_shards):
            missing.append({'code': 'missing_materials', 'kind': 'shard',
                            'identifier': shard_id})

    # Revisions must not quietly move a free parameter coordinate: revisions are
    # readings/lock data, while free coordinates are the solve variables.
    free_set = set(prepared.free_positions)
    changed_inputs = tuple(names[pos] for pos in range(n)
                           if delta[pos] != 0.0 and pos not in free_set)
    for pos in prepared.free_positions:
        if delta[pos] != 0.0:
            warnings.append(
                f'revision direction touches free parameter {names[pos]!r}; '
                'that component is excluded from the data perturbation')
            delta[pos] = 0.0

    sample_ids = tuple(sorted(sample_ids_seen))
    return AggregationResult(
        delta=tuple(delta),
        changed_inputs=changed_inputs,
        sample_ids=sample_ids,
        shard_ids=tuple(shard_ids),
        station_ids=tuple(station_ids),
        record_count=record_count,
        change_count=change_count,
        version_issues=tuple(version_issues),
        missing=tuple(missing),
        conflicts=tuple(conflicts),
        unresolved=tuple(unresolved),
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Held-out station payload
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class HeldoutSample:
    sample_id: str | None
    inputs: dict[str, float] = field(default_factory=dict)
    point: tuple[float, ...] | None = None
    padded: bool = False
    valid: bool | None = None

    @property
    def is_valid(self):
        if self.valid is not None:
            return bool(self.valid)
        return not self.padded and self.sample_id is not None

    @classmethod
    def coerce(cls, data, index=0):
        if isinstance(data, HeldoutSample):
            return data
        if not isinstance(data, dict):
            raise ModelError(f'held-out sample {index} must be an object')
        sample_id = data.get('sample_id', data.get('id', data.get('identity')))
        if sample_id is not None:
            sample_id = str(sample_id)
        raw_inputs = data.get('inputs', data.get('features', data.get('raw', {})))
        if raw_inputs is None:
            raw_inputs = {}
        if not isinstance(raw_inputs, dict):
            raise ModelError(f'held-out sample {index} inputs must be an object')
        inputs = {str(k): _num(v, f'sample {sample_id} input {k}')
                  for k, v in raw_inputs.items()}
        point = data.get('point')
        if point is not None:
            point = tuple(_num(v, f'sample {sample_id} point') for v in point)
        padded = bool(data.get('padded', data.get('padding', False)))
        valid = data.get('valid')
        if valid is not None:
            valid = bool(valid)
        return cls(sample_id=sample_id, inputs=inputs, point=point,
                   padded=padded, valid=valid)


@dataclass(frozen=True, slots=True)
class HeldoutBatch:
    batch_id: str
    station_id: str
    samples: tuple[HeldoutSample, ...]
    job_id: str | None = None
    version: str | None = None
    mask: tuple[bool, ...] | None = None
    pad_value: float | None = None
    pad_size: int | None = None
    prediction_outputs: tuple[str, ...] | None = None

    @classmethod
    def coerce(cls, data, index=0):
        if isinstance(data, HeldoutBatch):
            return data
        if not isinstance(data, dict):
            raise ModelError(f'held-out batch {index} must be an object')
        batch_id = _str(data.get('batch_id', data.get('id', f'batch-{index}')),
                        'batch_id', required=True)
        station_id = _str(data.get('station_id', data.get('station', data.get('source'))),
                          'station_id', required=True)
        raw_samples = data.get('samples', data.get('items', data.get('rows', ())))
        samples = tuple(HeldoutSample.coerce(item, i) for i, item in enumerate(raw_samples))
        mask = data.get('mask', data.get('valid_mask', data.get('padding_mask')))
        if mask is not None:
            mask = tuple(bool(v) for v in mask)
            if len(mask) != len(samples):
                raise ModelError('batch mask length must match samples length')
        pad_value = data.get('pad_value', data.get('padding_value'))
        if pad_value is not None:
            pad_value = _num(pad_value, 'pad_value')
        pad_size = data.get('pad_size', data.get('padding_size'))
        if pad_size is not None:
            pad_size = int(pad_size)
        return cls(
            batch_id=batch_id, station_id=station_id, samples=samples,
            job_id=data.get('job_id', data.get('job')),
            version=data.get('version', data.get('release_version', data.get('edition'))),
            mask=mask, pad_value=pad_value, pad_size=pad_size,
            prediction_outputs=_names(data.get('prediction_outputs', data.get('predictions')),
                                      'prediction_outputs'),
        )

    def effective_mask(self):
        if self.mask is not None:
            return self.mask
        return tuple(sample.is_valid for sample in self.samples)


@dataclass(frozen=True, slots=True)
class PublishedModel:
    """The same-version published predictor a station is allowed to hold."""

    job_id: str | None
    version: str | None
    graph: object
    point: tuple[float, ...]
    variables: tuple[str, ...]
    prediction_outputs: tuple[str, ...] | None = None
    fingerprint: str | None = None

    @classmethod
    def from_release(cls, release):
        bundle = release if isinstance(release, ReleaseBundle) else ReleaseBundle.from_dict(release)
        fit_graph = bundle.graph_obj()
        fit_names = input_names(fit_graph)
        fit_position = {name: i for i, name in enumerate(fit_names)}
        if bundle.predict_graph is not None:
            graph = bundle.predict_graph
            pg = graph_from_spec(graph)
            predict_names = input_names(pg)
            variables = (bundle.prediction_variables
                         if bundle.prediction_variables is not None
                         else bundle.variables)
            outputs = bundle.prediction_outputs
            # Build the predictor base point in the predictor's own input order:
            # published parameter/lock coordinates come from the release point
            # by name; per-sample raw fields are placeholders overridden locally.
            point = tuple(
                bundle.point[fit_position[name]] if name in fit_position else 0.0
                for name in predict_names
            )
        else:
            graph = bundle.graph
            variables = bundle.variables
            outputs = bundle.prediction_outputs
            point = bundle.point
        return cls(bundle.job_id, bundle.version, graph, tuple(point),
                   tuple(variables or ()), outputs,
                   bundle.fingerprint)

    @classmethod
    def from_dict(cls, data):
        if 'graph' in data and ('point' in data or 'parameters' in data):
            graph = data['graph']
            graph_obj = graph_from_spec(graph)
            names = input_names(graph_obj)
            point = data.get('point')
            if point is None:
                params = data.get('parameters', {})
                point = tuple(float(params.get(name, 0.0)) for name in names)
            else:
                point = tuple(_num(v, 'published point') for v in point)
            variables = _names(data.get('variables', data.get('parameter_names')),
                               'variables') or tuple(
                n.name for n in graph_obj.nodes if n.op == 'input'
                and n.name in set(data.get('parameters', {})))
            outputs = _names(data.get('prediction_outputs', data.get('outputs')),
                             'prediction_outputs')
            return cls(data.get('job_id'), data.get('version'), graph, point,
                       tuple(variables or ()), outputs,
                       data.get('fingerprint'))
        return cls.from_release(data)


# ---------------------------------------------------------------------------
# Immutable version archive (duty-side retained materials)
# ---------------------------------------------------------------------------

class ReleaseArchive:
    """Versioned, append-only store of approved release snapshots.

    A failed later order never mutates or removes an already published
    version.  With ``store_dir`` set, releases are persisted as JSON files
    (atomic replace) and the order log is appended as JSONL.
    """

    def __init__(self, store_dir=None):
        self._releases: dict[tuple[str, str], ReleaseBundle] = {}
        self._orders: list[dict] = []
        self.store_dir = Path(store_dir) if store_dir else None
        if self.store_dir is not None:
            self.store_dir.mkdir(parents=True, exist_ok=True)
            self._load()

    def _release_path(self, job_id, version):
        safe_job = ''.join(c if c.isalnum() or c in '._-' else '_' for c in job_id)
        safe_version = ''.join(c if c.isalnum() or c in '._-' else '_' for c in version)
        directory = self.store_dir / 'releases' / safe_job
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f'{safe_version}.json'

    def _load(self):
        root = self.store_dir / 'releases'
        if not root.exists():
            return
        for path in sorted(root.glob('*/*.json')):
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                bundle = ReleaseBundle.from_dict(data)
            except (ModelError, ValueError, OSError):
                continue
            self._releases[(bundle.job_id, bundle.version)] = bundle

    def publish(self, release, *, order_id=None):
        bundle = release if isinstance(release, ReleaseBundle) else ReleaseBundle.from_dict(release)
        key = (bundle.job_id, bundle.version)
        digest = bundle.fingerprint or fingerprint(bundle.content_dict())
        existing = self._releases.get(key)
        if existing is not None:
            existing_digest = existing.fingerprint or fingerprint(existing.content_dict())
            if existing_digest != digest:
                raise VersionConflictError(
                    f'version {bundle.version!r} of job {bundle.job_id!r} already '
                    'exists with different content; versions are immutable')
            self.record_order(order_id or f'publish:{bundle.version}', 'ok',
                              action='publish_idempotent', job_id=bundle.job_id,
                              version=bundle.version)
            return existing
        object.__setattr__(bundle, 'fingerprint', digest)
        # Only compilable, self-consistent release material may be retained.
        prepare_release(bundle)
        self._releases[key] = bundle
        self.record_order(order_id or f'publish:{bundle.version}', 'ok',
                          action='publish', job_id=bundle.job_id,
                          version=bundle.version, fingerprint=digest)
        if self.store_dir is not None:
            path = self._release_path(bundle.job_id, bundle.version)
            tmp = path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(bundle.to_dict(), ensure_ascii=False,
                                      allow_nan=False, indent=2), encoding='utf-8')
            os.replace(tmp, path)
        return bundle

    def get(self, job_id, version):
        key = (job_id, version)
        if key not in self._releases:
            raise ModelError(f'no retained release for job {job_id!r} version {version!r}')
        return self._releases[key]

    def versions(self, job_id):
        return tuple(sorted(v for (j, v) in self._releases if j == job_id))

    def record_order(self, order_id, status, *, action='order', **details):
        record = {'order_id': order_id, 'status': status, 'action': action,
                  **details}
        self._orders.append(record)
        if self.store_dir is not None:
            log = self.store_dir / 'orders.jsonl'
            with log.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(record, ensure_ascii=False,
                                        allow_nan=False) + '\n')
        return record

    @property
    def orders(self):
        return tuple(self._orders)
