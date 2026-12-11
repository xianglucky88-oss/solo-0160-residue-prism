"""Training reports and holdout batch answers (JSON-serializable)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .assembly import LogicalBatch, resolved_query_vector
from .engine import Calibration
from .model import (STATUS_INCOMPLETE, STATUS_NON_UNIQUE, STATUS_OK,
                    HoldoutBatch, QueryItem)


STATUS_LABELS_ZH = {
    STATUS_OK: '唯一数值',
    STATUS_NON_UNIQUE: '无唯一值',
    STATUS_INCOMPLETE: '资料未齐',
}


@dataclass(frozen=True, slots=True)
class QueryAnswer:
    query_id: str
    station: str
    status: str
    prediction_old: float | None
    prediction_updated: float | None
    first_order_update: float | None
    unique: bool
    sensitivity: float | None
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            'query_id': self.query_id,
            'station': self.station,
            'status': self.status,
            'status_label_zh': STATUS_LABELS_ZH.get(self.status, self.status),
            'prediction_old': self.prediction_old,
            'prediction_updated': self.prediction_updated,
            'first_order_update': self.first_order_update,
            'unique': self.unique,
            'null_space_sensitivity': self.sensitivity,
            'reasons': list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class BatchAnswer:
    batch_id: str
    round_id: str
    requested_release: str
    release_id: str | None
    published: bool
    block_reasons: tuple[str, ...]
    items: tuple[QueryAnswer, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            'batch_id': self.batch_id,
            'round_id': self.round_id,
            'requested_release': self.requested_release,
            'release_id': self.release_id,
            'release_published': self.published,
            'block_reasons': list(self.block_reasons),
            'items': [item.to_dict() for item in self.items],
        }


def build_training_report(batch: LogicalBatch, calibration: Calibration) -> dict[str, Any]:
    """Full auditable training report for one published release."""
    gate = batch.gate
    return {
        'round_id': batch.round_id,
        'release_fingerprint': batch.fingerprint,
        'coordinate_order': list(batch.coords),
        'alias_snapshot': dict(batch.registry_snapshot.aliases),
        'coordinates': [
            {
                'id': cu.cid,
                'kind': cu.kind,
                'station': cu.station,
                'old_value': cu.old_value,
                'locked': cu.locked,
                'update': cu.delta,
                'updated_value': cu.updated,
                'update_unique': cu.unique,
                'null_space_sensitivity': cu.sensitivity,
            }
            for cu in calibration.coordinate_updates
        ],
        'observations': [row.audit_dict() for row in batch.rows],
        'gate': gate.to_dict(),
        'duplicates': [{'kind': note.kind, 'key': note.key, 'kept': note.kept,
                        'copies': note.copies} for note in gate.duplicate_observations],
        'loss': {
            'at_old_parameters': calibration.loss_old,
            'optimal': calibration.loss_optimal,
            'absolute_reduction': calibration.loss_old - calibration.loss_optimal,
        },
        'linear_system': {
            'rows': len(batch.rows),
            'coordinates_total': len(batch.coords),
            'free_coordinates': calibration.n_free,
            'rank': calibration.rank,
            'nullity': calibration.nullity,
        },
        'queried_combinations': [
            {
                'name': combo.name,
                'coefficients': combo.coefficients,
                'old_value': combo.old_value,
                'updated_value': combo.updated_value,
                'unique': combo.unique,
                'null_space_sensitivity': combo.sensitivity,
            }
            for combo in calibration.combos
        ],
    }


def evaluate_query_item(calibration: Calibration, item: QueryItem) -> QueryAnswer:
    batch = calibration.batch
    try:
        full_vector, resolved = resolved_query_vector(
            item.coefficients, item.station, batch.registry_snapshot, batch.coords)
    except Exception as exc:  # unresolvable material -> incomplete
        return QueryAnswer(
            query_id=item.query_id, station=item.station, status=STATUS_INCOMPLETE,
            prediction_old=item.prediction_old, prediction_updated=None,
            first_order_update=None, unique=False, sensitivity=None,
            reasons=(f'query material incomplete: {exc}',))
    g_free = calibration.free_vector(full_vector)
    if calibration.qr is None:
        # Every coordinate is locked: the prediction cannot move.
        return QueryAnswer(
            query_id=item.query_id, station=item.station, status=STATUS_OK,
            prediction_old=item.prediction_old,
            prediction_updated=item.prediction_old,
            first_order_update=0.0, unique=True, sensitivity=0.0,
            reasons=())
    fv = calibration.qr.functional(g_free)
    if fv.unique:
        updated = item.prediction_old + fv.value
        return QueryAnswer(
            query_id=item.query_id, station=item.station, status=STATUS_OK,
            prediction_old=item.prediction_old, prediction_updated=updated,
            first_order_update=fv.value, unique=True, sensitivity=fv.sensitivity)
    return QueryAnswer(
        query_id=item.query_id, station=item.station, status=STATUS_NON_UNIQUE,
        prediction_old=item.prediction_old, prediction_updated=None,
        first_order_update=None, unique=False, sensitivity=fv.sensitivity,
        reasons=(
            f'prediction functional has a null-space component (leakage {fv.sensitivity:.3e}); '
            'different legal optimal updates give different first-order predictions',))


def answer_against_release(batch: HoldoutBatch, requested_ref: str,
                           release_id: str, calibration: Calibration) -> BatchAnswer:
    items = tuple(evaluate_query_item(calibration, item) for item in batch.items)
    return BatchAnswer(
        batch_id=batch.batch_id, round_id=batch.round_id,
        requested_release=requested_ref, release_id=release_id,
        published=True, block_reasons=(), items=items)


def incomplete_batch_answer(batch: HoldoutBatch, requested_ref: str,
                            reasons: tuple[str, ...]) -> BatchAnswer:
    items = tuple(
        QueryAnswer(query_id=item.query_id, station=item.station,
                    status=STATUS_INCOMPLETE, prediction_old=item.prediction_old,
                    prediction_updated=None, first_order_update=None,
                    unique=False, sensitivity=None, reasons=reasons)
        for item in batch.items)
    return BatchAnswer(
        batch_id=batch.batch_id, round_id=batch.round_id,
        requested_release=requested_ref, release_id=None,
        published=False, block_reasons=tuple(reasons), items=items)
