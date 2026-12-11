"""Duty-terminal review and held-out-station prediction services.

Privacy boundary
----------------
:func:`review_duty` runs on the duty terminal and may see the retained
release material plus every revision shard.  :func:`run_heldout_station`
runs inside a held-out observation station and accepts *only* the
same-version published model, the duty review result and the station's own
batch of raw samples.  It never receives revision shards or the duty archive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .differentiate import linearize
from .errors import ModelError
from .plan import compile_graph
from .review_errors import (
    OK,
    RESPONSE_AVAILABLE,
    RESPONSE_NOT_DELIVERED,
    RESPONSE_PENDING,
    RESPONSE_VERSION_MISMATCH,
    ReviewError,
)
from .review_math import analyze_objective, parameter_response, prediction_response
from .review_protocol import (
    PROTOCOL,
    AggregationResult,
    HeldoutBatch,
    PublishedModel,
    ReleaseArchive,
    ReleaseBundle,
    aggregate_revisions,
    graph_from_spec,
    prepare_release,
)


def _fsum_squares(values):
    return math.fsum(v * v for v in values)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class DutyReport:
    job_id: str
    version: str
    verdict: str
    verdict_label_cn: str
    parameter_names: tuple[str, ...]
    gradient: tuple[float, ...]
    gradient_norm: float
    eigenvalues: tuple[float, ...]
    min_eigenvalue: float
    curvature_scale: float
    rank: int
    parameter_count: int
    review_status: str
    parameter_response_status: str
    parameter_response: tuple[float, ...] | None
    zero_response: bool
    revision_summary: dict
    missing: tuple[dict, ...] = ()
    version_issues: tuple[dict, ...] = ()
    conflicts: tuple[dict, ...] = ()
    unresolved: tuple[dict, ...] = ()
    warnings: tuple[str, ...] = ()
    fingerprint: str | None = None
    recorded_loss: float | None = None
    recorded_stop_status: str | None = None
    published_parameters: dict = field(default_factory=dict)
    error_code: str | None = None
    error: str | None = None
    protocol: str = PROTOCOL
    kind: str = 'duty_review'
    ok: bool = True

    def to_dict(self):
        return {
            'protocol': self.protocol,
            'kind': self.kind,
            'ok': self.ok,
            'job_id': self.job_id,
            'version': self.version,
            'fingerprint': self.fingerprint,
            'review_status': self.review_status,
            'verdict': self.verdict,
            'verdict_label_cn': self.verdict_label_cn,
            'stationary': self.gradient_norm <= 1e-8 and self.verdict != 'non_stationary',
            'parameter_names': list(self.parameter_names),
            'gradient': [float(v) for v in self.gradient],
            'gradient_norm': self.gradient_norm,
            'eigenvalues': [float(v) for v in self.eigenvalues],
            'min_eigenvalue': self.min_eigenvalue if math.isfinite(self.min_eigenvalue) else None,
            'curvature_scale': self.curvature_scale,
            'rank': self.rank,
            'parameter_count': self.parameter_count,
            'parameter_response_status': self.parameter_response_status,
            'parameter_response': (None if self.parameter_response is None
                                  else [float(v) for v in self.parameter_response]),
            'zero_response': self.zero_response,
            'response_coefficient': 'lambda',
            'revision_summary': self.revision_summary,
            'missing': list(self.missing),
            'version_issues': list(self.version_issues),
            'conflicts': list(self.conflicts),
            'unresolved': list(self.unresolved),
            'warnings': list(self.warnings),
            'recorded_loss': self.recorded_loss,
            'recorded_stop_status': self.recorded_stop_status,
            'published_parameters': {name: float(value)
                                     for name, value in self.published_parameters.items()},
            'error_code': self.error_code,
            'error': self.error,
        }

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, DutyReport):
            return data
        return cls(
            job_id=data['job_id'], version=data['version'],
            verdict=data['verdict'], verdict_label_cn=data.get('verdict_label_cn', ''),
            parameter_names=tuple(data.get('parameter_names', ())),
            gradient=tuple(data.get('gradient', ())),
            gradient_norm=data.get('gradient_norm', 0.0),
            eigenvalues=tuple(data.get('eigenvalues', ())),
            min_eigenvalue=(float(data['min_eigenvalue'])
                            if data.get('min_eigenvalue') is not None else float('inf')),
            curvature_scale=data.get('curvature_scale', 1.0),
            rank=data.get('rank', 0), parameter_count=data.get('parameter_count', 0),
            review_status=data.get('review_status', OK),
            parameter_response_status=data.get('parameter_response_status', ''),
            parameter_response=(None if data.get('parameter_response') is None
                               else tuple(data['parameter_response'])),
            zero_response=bool(data.get('zero_response', False)),
            revision_summary=data.get('revision_summary', {}),
            missing=tuple(data.get('missing', ())),
            version_issues=tuple(data.get('version_issues', ())),
            conflicts=tuple(data.get('conflicts', ())),
            unresolved=tuple(data.get('unresolved', ())),
            warnings=tuple(data.get('warnings', ())),
            fingerprint=data.get('fingerprint'),
            recorded_loss=data.get('recorded_loss'),
            recorded_stop_status=data.get('recorded_stop_status'),
            published_parameters=dict(data.get('published_parameters') or {}),
            error_code=data.get('error_code'), error=data.get('error'),
            ok=bool(data.get('ok', True)),
        )


@dataclass(frozen=True, slots=True)
class StationReport:
    job_id: str | None
    version: str | None
    station_id: str
    batch_id: str
    items: tuple[dict, ...]
    mask: tuple[bool, ...]
    sample_ids: tuple[str | None, ...]
    prediction_outputs: tuple[str, ...]
    prediction_status: str
    prediction_response_status: str
    valid_count: int
    padded_count: int
    model_fingerprint: str | None = None
    review_version: str | None = None
    compatibility: str = OK
    version_issues: tuple[dict, ...] = ()
    warnings: tuple[str, ...] = ()
    error_code: str | None = None
    error: str | None = None
    protocol: str = PROTOCOL
    kind: str = 'station_prediction'
    ok: bool = True

    def to_dict(self):
        return {
            'protocol': self.protocol,
            'kind': self.kind,
            'ok': self.ok,
            'job_id': self.job_id,
            'version': self.version,
            'station_id': self.station_id,
            'batch_id': self.batch_id,
            'model_fingerprint': self.model_fingerprint,
            'review_version': self.review_version,
            'compatibility': self.compatibility,
            'prediction_outputs': list(self.prediction_outputs),
            'mask': [bool(v) for v in self.mask],
            'sample_ids': list(self.sample_ids),
            'items': list(self.items),
            'prediction_status': self.prediction_status,
            'prediction_response_status': self.prediction_response_status,
            'valid_count': self.valid_count,
            'padded_count': self.padded_count,
            'version_issues': list(self.version_issues),
            'warnings': list(self.warnings),
            'error_code': self.error_code,
            'error': self.error,
        }

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, StationReport):
            return data
        return cls(
            job_id=data.get('job_id'), version=data.get('version'),
            station_id=data['station_id'], batch_id=data['batch_id'],
            items=tuple(data.get('items', ())), mask=tuple(data.get('mask', ())),
            sample_ids=tuple(data.get('sample_ids', ())),
            prediction_outputs=tuple(data.get('prediction_outputs', ())),
            prediction_status=data.get('prediction_status', OK),
            prediction_response_status=data.get('prediction_response_status', ''),
            valid_count=data.get('valid_count', 0), padded_count=data.get('padded_count', 0),
            model_fingerprint=data.get('model_fingerprint'),
            review_version=data.get('review_version'),
            compatibility=data.get('compatibility', OK),
            version_issues=tuple(data.get('version_issues', ())),
            warnings=tuple(data.get('warnings', ())),
            error_code=data.get('error_code'), error=data.get('error'),
            ok=bool(data.get('ok', True)),
        )


# ---------------------------------------------------------------------------
# Duty terminal
# ---------------------------------------------------------------------------

def _verdict_label(verdict):
    from .review_errors import VERDICT_LABELS_CN
    return VERDICT_LABELS_CN[verdict]


def review_duty(release, revision_shards=(), *, expected_stations=None,
                expected_shard_ids=None, gradient_tol=1e-8,
                curvature_rel_tol=1e-10, compute_response=True):
    """Classify the release point and (when PD and complete) the parameter response.

    ``release`` is a :class:`ReleaseBundle` or its canonical dict.
    ``revision_shards`` is an iterable of :class:`RevisionShard` or dicts.
    """
    bundle = release if isinstance(release, ReleaseBundle) else ReleaseBundle.from_dict(release)
    prepared = prepare_release(bundle)
    aggregation = aggregate_revisions(
        prepared, revision_shards,
        expected_stations=expected_stations,
        expected_shard_ids=expected_shard_ids)

    analysis = analyze_objective(
        prepared.plan, bundle.point, prepared.weights, aggregation.delta,
        gradient_tol=gradient_tol, curvature_rel_tol=curvature_rel_tol)

    # Overall material status of the duty review (classification always runs
    # from the retained release alone).
    if aggregation.version_issues:
        review_status = 'version_mismatch'
    elif aggregation.conflicts:
        review_status = 'revision_conflict'
    elif aggregation.unresolved:
        review_status = 'unresolved_revision'
    elif aggregation.missing:
        review_status = 'missing_materials'
    else:
        review_status = OK

    response = None
    response_status = RESPONSE_NOT_DELIVERED
    zero_response = False
    if analysis.verdict != 'positive_definite':
        response_status = 'not_delivered'
    elif aggregation.version_issues:
        response_status = RESPONSE_VERSION_MISMATCH
    elif aggregation.missing:
        response_status = 'missing_materials'
    elif aggregation.conflicts or aggregation.unresolved:
        response_status = 'revision_material_error'
    elif compute_response:
        response = parameter_response(analysis)
        response_status = RESPONSE_AVAILABLE
        scale = max(1.0, max(abs(v) for v in analysis.grad_lambda)) if analysis.grad_lambda else 1.0
        zero_tol = 1e-11 * scale
        zero_response = max(abs(v) for v in response) <= zero_tol

    delta_norm = math.sqrt(_fsum_squares(aggregation.delta))
    revision_summary = {
        'shard_count': len(aggregation.shard_ids),
        'station_count': len(aggregation.station_ids),
        'station_ids': list(aggregation.station_ids),
        'shard_ids': list(aggregation.shard_ids),
        'record_count': aggregation.record_count,
        'change_count': aggregation.change_count,
        'sample_ids': list(aggregation.sample_ids),
        'changed_inputs': list(aggregation.changed_inputs),
        'delta_norm': delta_norm,
        'expected_stations': sorted(expected_stations or ()),
        'expected_shard_ids': list(expected_shard_ids or ()),
    }

    return DutyReport(
        job_id=bundle.job_id,
        version=bundle.version,
        verdict=analysis.verdict,
        verdict_label_cn=_verdict_label(analysis.verdict),
        parameter_names=prepared.plan.layout.columns,
        gradient=analysis.gradient,
        gradient_norm=analysis.gradient_norm,
        eigenvalues=analysis.eigenvalues,
        min_eigenvalue=analysis.min_eigenvalue,
        curvature_scale=analysis.curvature_scale,
        rank=analysis.rank,
        parameter_count=len(prepared.plan.layout.columns),
        review_status=review_status,
        parameter_response_status=response_status,
        parameter_response=response,
        zero_response=zero_response,
        revision_summary=revision_summary,
        missing=aggregation.missing,
        version_issues=aggregation.version_issues,
        conflicts=aggregation.conflicts,
        unresolved=aggregation.unresolved,
        warnings=aggregation.warnings,
        fingerprint=prepared.fingerprint,
        recorded_loss=bundle.loss,
        recorded_stop_status=bundle.stop_status,
        published_parameters={
            name: bundle.point[position]
            for name, position in zip(prepared.plan.layout.columns,
                                      prepared.free_positions, strict=True)},
    )


# Convenience aliases with the vocabulary of the task statement.
duty_review = review_duty
review_release = review_duty


def classify_release(release, *, gradient_tol=1e-8, curvature_rel_tol=1e-10):
    """Return just the four-way verdict token for a retained release."""
    bundle = release if isinstance(release, ReleaseBundle) else ReleaseBundle.from_dict(release)
    prepared = prepare_release(bundle)
    analysis = analyze_objective(prepared.plan, bundle.point, prepared.weights,
                                 (0.0,) * len(bundle.point),
                                 gradient_tol=gradient_tol,
                                 curvature_rel_tol=curvature_rel_tol)
    return analysis.verdict


def compute_parameter_response(release, revision_shards=(), **kwargs):
    """Full duty review plus the response; raises unless PD and complete."""
    report = review_duty(release, revision_shards, **kwargs)
    if report.parameter_response_status != RESPONSE_AVAILABLE:
        raise ReviewError(
            f'parameter response unavailable: {report.parameter_response_status} '
            f'(verdict={report.verdict}, review_status={report.review_status})')
    return report.parameter_response


# ---------------------------------------------------------------------------
# Held-out station
# ---------------------------------------------------------------------------

def _coerce_published(published):
    if isinstance(published, PublishedModel):
        return published
    if isinstance(published, ReleaseBundle):
        return PublishedModel.from_release(published)
    if isinstance(published, dict):
        return PublishedModel.from_dict(published)
    raise ModelError('published model must be a dict, ReleaseBundle or PublishedModel')


def run_heldout_station(published, review, batch):
    """Produce per-sample raw predictions and chained prediction responses.

    Only the published same-version model, the duty review result and the
    station-local batch are used.  Sample order, identity and the padding
    mask are preserved exactly.
    """
    model = _coerce_published(published)
    duty = DutyReport.from_dict(review)
    held = HeldoutBatch.coerce(batch)

    mask = held.effective_mask()
    review_version = duty.version
    compatibility = OK
    version_issues = []
    warnings = list(duty.warnings)

    graph = graph_from_spec(model.graph)
    predict_plan = compile_graph(graph, rows=model.prediction_outputs,
                                 variables=model.variables or None)
    input_names = predict_plan.layout.inputs
    base_point = tuple(float(v) for v in model.point)
    if len(base_point) != len(input_names):
        # Rebuild the base point by name from a release-aligned coordinate vector
        # when the published model was constructed from a full release point.
        raise ModelError(
            f'published point has {len(base_point)} coordinates but predictor '
            f'graph declares {len(input_names)} inputs {input_names!r}')

    if model.version and review_version and model.version != review_version:
        compatibility = 'version_mismatch'
        version_issues.append({
            'code': 'version_mismatch', 'scope': 'review',
            'expected_version': model.version, 'actual_version': review_version})
    if held.version and model.version and held.version != model.version:
        compatibility = 'version_mismatch'
        version_issues.append({
            'code': 'version_mismatch', 'scope': 'batch',
            'expected_version': model.version, 'actual_version': held.version})

    review_response = duty.parameter_response
    review_names = duty.parameter_names
    response_ready = (duty.parameter_response_status == RESPONSE_AVAILABLE
                      and review_response is not None)
    if compatibility == 'version_mismatch':
        response_status = RESPONSE_VERSION_MISMATCH
        response_ready = False
    elif not response_ready:
        response_status = duty.parameter_response_status or RESPONSE_PENDING
    else:
        # The chained prediction response is only defined when every predictor
        # parameter column has a corresponding duty response component.
        review_name_set = set(review_names)
        missing_names = tuple(name for name in predict_plan.layout.columns
                              if name not in review_name_set)
        if missing_names:
            response_ready = False
            response_status = 'parameter_alignment_error'
            version_issues.append({
                'code': 'parameter_alignment_error', 'scope': 'parameters',
                'missing_parameter_names': list(missing_names),
                'review_parameter_names': list(review_names)})
        else:
            response_status = RESPONSE_AVAILABLE

    items = []
    sample_ids = []
    valid_count = 0
    padded_count = 0
    output_names = predict_plan.layout.rows

    for index, sample in enumerate(held.samples):
        sid = sample.sample_id
        sample_ids.append(sid)
        valid = bool(mask[index]) if index < len(mask) else sample.is_valid
        if not valid:
            padded_count += 1
            items.append({
                'index': index,
                'sample_id': sid,
                'valid': False,
                'padded': True,
                'prediction': None,
                'predictions': None,
                'response': None,
                'responses': None,
                'response_status': 'padding',
            })
            continue
        valid_count += 1
        point = list(base_point)
        if sample.point is not None:
            if len(sample.point) != len(input_names):
                raise ModelError(
                    f'sample {sid!r} point has {len(sample.point)} coordinates, '
                    f'expected {len(input_names)}')
            point = list(sample.point)
        else:
            for name, value in sample.inputs.items():
                if name not in input_names:
                    raise ModelError(
                        f'sample {sid!r} raw input {name!r} is not a predictor '
                        f'coordinate; known inputs are {input_names!r}')
                point[input_names.index(name)] = value
        linearization = linearize(predict_plan, tuple(point))
        predictions = tuple(linearization.residuals)

        responses = None
        item_response_status = response_status
        if response_ready:
            responses = []
            for row in range(len(output_names)):
                row_entries = tuple(linearization.jacobian.entries(row))
                responses.append(prediction_response(
                    row_entries, review_names, review_response,
                    predict_plan.layout.columns))
            responses = tuple(responses)
            if len(responses) == 1:
                item_response_value = responses[0]
            else:
                item_response_value = list(responses)
        else:
            item_response_value = None

        items.append({
            'index': index,
            'sample_id': sid,
            'valid': True,
            'padded': False,
            'prediction': predictions[0] if len(predictions) == 1 else None,
            'predictions': [float(v) for v in predictions],
            'response': (item_response_value
                         if isinstance(item_response_value, float)
                         else (list(item_response_value) if item_response_value is not None else None)),
            'responses': ([float(v) for v in responses] if responses is not None else None),
            'response_status': item_response_status,
        })

    top_response_status = RESPONSE_AVAILABLE if response_ready else response_status
    return StationReport(
        job_id=model.job_id or duty.job_id,
        version=model.version or duty.version,
        station_id=held.station_id,
        batch_id=held.batch_id,
        items=tuple(items),
        mask=tuple(mask),
        sample_ids=tuple(sample_ids),
        prediction_outputs=output_names,
        prediction_status=OK,
        prediction_response_status=top_response_status,
        valid_count=valid_count,
        padded_count=padded_count,
        model_fingerprint=model.fingerprint,
        review_version=review_version,
        compatibility=compatibility,
        version_issues=tuple(version_issues),
        warnings=tuple(warnings),
    )


# Natural alias for the station-side entry point.
predict_heldout = run_heldout_station
station_predict = run_heldout_station


# ---------------------------------------------------------------------------
# One-shot job orchestration (duty + stations)
# ---------------------------------------------------------------------------

def run_job(request):
    """Execute a complete review job from a plain JSON-compatible request.

    Request shape::

        {
          "job_id": ..., "version": ...,
          "release": <ReleaseBundle dict>,
          "revision_shards": [<shard dict>, ...],
          "heldout_batches": [<batch dict>, ...],
          "prediction_model": <PublishedModel dict>  # optional shared model
        }

    Returns a JSON-serializable report dict.  Domain-level material problems
    are carried in the report; only malformed requests produce ``ok=False``.
    """
    if not isinstance(request, dict):
        raise ModelError('job request must be a JSON object')
    release_data = request.get('release')
    if release_data is None:
        raise ModelError('job request requires a "release" object')
    shards = request.get('revision_shards', ()) or ()
    batches = request.get('heldout_batches', ()) or ()
    expected_stations = request.get('expected_stations')
    expected_shard_ids = request.get('expected_shard_ids')
    gradient_tol = float(request.get('gradient_tol', 1e-8))
    curvature_rel_tol = float(request.get('curvature_rel_tol', 1e-10))

    duty = review_duty(
        release_data, shards,
        expected_stations=expected_stations,
        expected_shard_ids=expected_shard_ids,
        gradient_tol=gradient_tol,
        curvature_rel_tol=curvature_rel_tol,
    )

    shared_model = request.get('prediction_model')
    station_reports = []
    for raw_batch in batches:
        if not isinstance(raw_batch, dict):
            raise ModelError('each held-out batch must be an object')
        model = raw_batch.get('published') or raw_batch.get('model') or shared_model
        if model is None:
            # The release may carry a predict_graph; otherwise fall back to the
            # release graph itself (callers then supply complete sample points).
            model = release_data
        station_reports.append(run_heldout_station(model, duty, raw_batch).to_dict())

    return {
        'protocol': PROTOCOL,
        'kind': 'job_report',
        'ok': True,
        'job_id': duty.job_id,
        'version': duty.version,
        'duty': duty.to_dict(),
        'stations': station_reports,
    }


def run_job_safe(request):
    """Like :func:`run_job` but turn protocol/input errors into an envelope."""
    try:
        return run_job(request)
    except ReviewError as exc:
        return {
            'protocol': PROTOCOL, 'kind': 'job_report', 'ok': False,
            'error_code': getattr(exc, 'code', 'review_error'),
            'error': str(exc),
        }
    except ModelError as exc:
        return {
            'protocol': PROTOCOL, 'kind': 'job_report', 'ok': False,
            'error_code': 'invalid_request', 'error': str(exc),
        }


# Vocabulary aliases used by callers that name the one-shot entry differently.
review_job = run_job
run_review_job = run_job
review_job_safe = run_job_safe


# ---------------------------------------------------------------------------
# Archive-backed service for operational use
# ---------------------------------------------------------------------------

class ReviewService:
    """Duty-side service over an immutable :class:`ReleaseArchive`."""

    def __init__(self, archive=None, store_dir=None):
        self.archive = archive if archive is not None else ReleaseArchive(store_dir)

    def publish_release(self, release, *, order_id=None):
        return self.archive.publish(release, order_id=order_id)

    def review(self, job_id, version, revision_shards=(), **kwargs):
        bundle = self.archive.get(job_id, version)
        return review_duty(bundle, revision_shards, **kwargs)

    def station_predict(self, review, batch, published=None):
        if published is None:
            published = self.archive.get(review.job_id, review.version) \
                if isinstance(review, DutyReport) else None
        if published is None:
            raise ModelError('station prediction requires the same-version published model')
        return run_heldout_station(published, review, batch)

    def process_order(self, order):
        """Process one operational order and log its outcome.

        A failed order is recorded but never alters retained versions, so the
        previous release remains fully reviewable.
        """
        if not isinstance(order, dict):
            raise ModelError('order must be an object')
        order_id = order.get('order_id') or f"order-{len(self.archive.orders) + 1}"
        kind = order.get('kind', 'review')
        try:
            if kind == 'publish':
                bundle = self.publish_release(order['release'], order_id=order_id)
                result = {'order_id': order_id, 'status': 'ok', 'kind': kind,
                          'version': bundle.version}
            elif kind == 'review':
                report = self.review(order['job_id'], order['version'],
                                     order.get('revision_shards', ()))
                result = {'order_id': order_id, 'status': 'ok', 'kind': kind,
                          'verdict': report.verdict,
                          'response_status': report.parameter_response_status}
            elif kind == 'station':
                report = run_heldout_station(order['published'], order['review'],
                                             order['batch'])
                result = {'order_id': order_id, 'status': 'ok', 'kind': kind,
                          'batch_id': report.batch_id}
            else:
                raise ModelError(f'unknown order kind {kind!r}')
            self.archive.record_order(order_id, 'ok', action=kind, **{
                k: v for k, v in result.items() if k not in ('order_id', 'status', 'kind')})
            return result
        except Exception as exc:  # a failed order must not poison the archive
            code = getattr(exc, 'code', type(exc).__name__)
            self.archive.record_order(order_id, 'failed', action=kind,
                                      error_code=code, error=str(exc))
            return {'order_id': order_id, 'status': 'failed', 'kind': kind,
                    'error_code': code, 'error': str(exc)}
