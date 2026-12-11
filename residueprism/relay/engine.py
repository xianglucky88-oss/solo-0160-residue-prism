"""Calibration engine: turn a :class:`LogicalBatch` into optimal-update analysis."""

from __future__ import annotations

from dataclasses import dataclass

from ..numbers import stable_sum
from .assembly import LogicalBatch
from .linalg import QRSystem, rank_revealing_qr
from .model import ComboRequest


@dataclass(frozen=True, slots=True)
class CoordinateUpdate:
    cid: str
    kind: str
    station: str | None
    old_value: float
    locked: bool
    delta: float
    updated: float
    unique: bool
    sensitivity: float


@dataclass(frozen=True, slots=True)
class ComboResult:
    name: str
    coefficients: dict[str, float]
    old_value: float
    updated_value: float | None
    unique: bool
    sensitivity: float


@dataclass(frozen=True, slots=True)
class Calibration:
    batch: LogicalBatch
    free_coords: tuple[str, ...]
    free_index: dict[str, int]
    qr: QRSystem | None
    delta_by_cid: dict[str, float]
    rank: int
    n_free: int
    nullity: int
    loss_old: float
    loss_optimal: float
    coordinate_updates: tuple[CoordinateUpdate, ...]
    combos: tuple[ComboResult, ...]

    def free_vector(self, full_vector: tuple[float, ...]) -> tuple[float, ...]:
        """Project a vector aligned to ``batch.coords`` onto free coordinates."""
        full_position = {cid: i for i, cid in enumerate(self.batch.coords)}
        return tuple(full_vector[full_position[cid]] for cid in self.free_coords)


def _build_weighted_system(batch: LogicalBatch, free_coords: tuple[str, ...]):
    positions = {cid: i for i, cid in enumerate(free_coords)}
    matrix: list[list[float]] = []
    target: list[float] = []
    weighted_residual_terms = 0.0
    for row in batch.rows:
        a_free = [0.0] * len(free_coords)
        for cid, value in row.resolved:
            if cid in positions:
                a_free[positions[cid]] = value
        w = row.obs.weight
        r = row.obs.residual
        sw = w ** 0.5
        matrix.append([sw * a for a in a_free])
        target.append(-sw * r)
        weighted_residual_terms += w * r * r
    return matrix, target, 0.5 * weighted_residual_terms


def calibrate(batch: LogicalBatch, combos: tuple[ComboRequest, ...] | None = None) -> Calibration:
    locked = set(batch.locked)
    free_coords = tuple(cid for cid in batch.coords if cid not in locked)
    free_index = {cid: i for i, cid in enumerate(free_coords)}
    combo_requests = combos if combos is not None else tuple(
        ComboRequest(name=name, coefficients=coeffs) for name, coeffs in batch.combo_refs)

    matrix, target, loss_old = _build_weighted_system(batch, free_coords)
    qr: QRSystem | None = None
    delta_free = [0.0] * len(free_coords)
    rank = 0
    if free_coords:
        qr = rank_revealing_qr(matrix, target, n=len(free_coords))  # type: ignore[call-arg]
        rank = qr.rank
        delta_free_tuple = qr.solve_representative()
        delta_free = list(delta_free_tuple)
        # Optimal loss evaluated at the representative minimizer.
        loss_terms = []
        for row in batch.rows:
            updated_residual = row.obs.residual
            for cid, value in row.resolved:
                if cid in free_index:
                    updated_residual += value * delta_free[free_index[cid]]
            loss_terms.append(0.5 * row.obs.weight * updated_residual * updated_residual)
        loss_optimal = stable_sum(loss_terms, 'optimal loss')
    else:
        loss_optimal = loss_old

    delta_by_cid = {cid: 0.0 for cid in batch.coords if cid in locked}
    for cid, value in zip(free_coords, delta_free, strict=True):
        delta_by_cid[cid] = value

    spec_by_id = {c.cid: c for c in batch.registry_snapshot.coordinates.values()}
    coordinate_updates: list[CoordinateUpdate] = []
    for cid in batch.coords:
        spec = spec_by_id.get(cid)
        kind = spec.kind if spec is not None else ('bias' if cid.startswith('bias:') else 'common')
        station = spec.station if spec is not None else (cid[5:] if cid.startswith('bias:') else None)
        old = batch.old_values[cid]
        is_locked = cid in locked
        delta = 0.0 if is_locked else delta_by_cid[cid]
        unique = True
        sensitivity = 0.0
        if not is_locked and qr is not None:
            unit = [0.0] * len(free_coords)
            unit[free_index[cid]] = 1.0
            fv = qr.functional(tuple(unit))
            unique = fv.unique
            sensitivity = fv.sensitivity
        coordinate_updates.append(CoordinateUpdate(
            cid=cid, kind=kind, station=station, old_value=old, locked=is_locked,
            delta=delta, updated=old + delta, unique=unique, sensitivity=sensitivity))

    combo_results: list[ComboResult] = []
    registry = batch.registry_snapshot
    coord_index = {cid: i for i, cid in enumerate(batch.coords)}
    for request in combo_requests:
        resolved: dict[str, float] = {}
        for ref, coef in request.coefficients.items():
            cid = registry.resolve(ref, None)
            if cid not in coord_index:
                raise ValueError(f'combination {request.name}: coordinate {cid!r} absent')
            resolved[cid] = coef
        old_value = stable_sum((coef * batch.old_values[cid]
                                for cid, coef in resolved.items()), 'combo old value')
        g_full = [0.0] * len(batch.coords)
        for cid, coef in resolved.items():
            g_full[coord_index[cid]] = coef
        g_free = tuple(g_full[coord_index[cid]] for cid in free_coords)
        if qr is None or not free_coords:
            unique = all(cid in locked for cid in resolved)
            fv_value = 0.0
            sensitivity = 0.0 if unique else float('inf')
            fv_unique = unique
        else:
            fv = qr.functional(g_free)
            fv_value = fv.value
            fv_unique = fv.unique
            sensitivity = fv.sensitivity
        updated_value = old_value + fv_value if fv_unique else None
        combo_results.append(ComboResult(
            name=request.name, coefficients=dict(sorted(resolved.items())),
            old_value=old_value, updated_value=updated_value,
            unique=fv_unique, sensitivity=sensitivity))

    return Calibration(
        batch=batch,
        free_coords=free_coords,
        free_index=free_index,
        qr=qr,
        delta_by_cid=delta_by_cid,
        rank=rank,
        n_free=len(free_coords),
        nullity=len(free_coords) - rank,
        loss_old=loss_old,
        loss_optimal=loss_optimal,
        coordinate_updates=tuple(coordinate_updates),
        combos=tuple(combo_results),
    )
