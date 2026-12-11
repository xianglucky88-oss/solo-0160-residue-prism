"""Linear algebra for the one-step weighted linearized calibration.

The training problem at the old parameter point is

    minimize_delta  1/2 sum_i w_i (r_i + a_i^T delta)^2,   delta_locked = 0.

With B = W^{1/2} A and c = W^{1/2} r this is ``min ||B delta + c||``.
A column-pivoted Householder QR exposes the rank and the affine set of all
optimal updates ``delta = delta_rep + N t``.  A queried functional ``g^T delta``
has the same value on every optimal update iff ``g`` lies in the row space of
B; the QR factors give a direct leakage norm for that test.

A second, independent path (normal equations + Gauss-Jordan RREF) lives in
:func:`centralized_reference` and is used by the acceptance drill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..numbers import stable_sum

RANK_REL_TOL = 1e-10
UNIQUE_REL_TOL = 1e-9


def _norm(values) -> float:
    return math.sqrt(stable_sum((v * v for v in values), 'vector norm'))


@dataclass(frozen=True, slots=True)
class QRSystem:
    """Column-pivoted Householder QR of a weighted design matrix."""

    m: int
    n: int
    rank: int
    perm: tuple[int, ...]
    # R has min(m, n) rows and n columns; entries below the diagonal are zero.
    r_rows: tuple[tuple[float, ...], ...]
    d: tuple[float, ...]          # Q^T times the RHS target, length min(m, n)
    diag: tuple[float, ...]
    rank_tol: float

    def solve_representative(self) -> tuple[float, ...]:
        """Return one optimal update in *original* coordinate order.

        The representative sets all free pivoted tail variables to zero.  It is
        a valid least-squares minimizer; every functional in the row space has
        the same value on it as on any other optimal update.
        """
        rho = self.rank
        x_piv = [0.0] * self.n
        # Solve R_head x_head = d_head (upper triangular, forward in reverse).
        for k in range(rho - 1, -1, -1):
            value = self.d[k]
            row = self.r_rows[k]
            for j in range(k + 1, rho):
                value -= row[j] * x_piv[j]
            diag = row[k]
            if diag == 0.0:
                raise ZeroDivisionError('singular QR diagonal')
            x_piv[k] = value / diag
        delta = [0.0] * self.n
        for piv_pos, orig_col in enumerate(self.perm):
            delta[orig_col] = x_piv[piv_pos]
        return tuple(delta)

    def functional(self, g: tuple[float, ...]) -> 'FunctionalValue':
        """Evaluate ``g^T delta`` uniqueness over all optimal updates."""
        n = self.n
        if len(g) != n:
            raise ValueError('functional length does not match coordinate count')
        rho = self.rank
        gp = [g[self.perm[k]] for k in range(n)]
        delta_rep = self.solve_representative()
        value = stable_sum((a * b for a, b in zip(g, delta_rep, strict=True)),
                           'functional value')
        if rho == n:
            return FunctionalValue(value=value, unique=True, sensitivity=0.0)
        if rho == 0:
            # No data direction at all: every coordinate update is free.
            sens = _norm(gp)
            scale = max(1.0, _norm(g))
            return FunctionalValue(value=value,
                                   unique=sens <= UNIQUE_REL_TOL * scale,
                                   sensitivity=sens)
        # u = R_head^{-T} gp_head  (solve R_head^T u = gp_head, lower tri).
        u = [0.0] * rho
        for k in range(0, rho):
            value_u = gp[k]
            for i in range(0, k):
                value_u -= self.r_rows[i][k] * u[i]
            diag = self.r_rows[k][k]
            u[k] = value_u / diag
        eta = [gp[rho + j]
               - stable_sum((self.r_rows[k][rho + j] * u[k] for k in range(rho)),
                            'null leakage')
               for j in range(n - rho)]
        sens = _norm(eta)
        scale = max(1.0, _norm(g))
        return FunctionalValue(value=value,
                               unique=sens <= UNIQUE_REL_TOL * scale,
                               sensitivity=sens)


@dataclass(frozen=True, slots=True)
class FunctionalValue:
    value: float
    unique: bool
    sensitivity: float


def rank_revealing_qr(matrix, target, rank_tol: float = RANK_REL_TOL,
                       n: int | None = None) -> QRSystem:
    """QR with column pivoting.

    ``matrix`` is an m-by-n row-major weighted design ``B``; ``target`` is the
    weighted RHS ``b = -W^{1/2} r`` so that the least-squares problem is
    ``min ||B delta - target||``.  ``n`` is only needed when there are no rows.
    """
    m = len(matrix)
    if m == 0:
        n = n if n is not None else (len(matrix[0]) if matrix else 0)
        return QRSystem(0, n, 0, tuple(range(n)), (), (), (), rank_tol)
    if n is None:
        n = len(matrix[0])
    if any(len(row) != n for row in matrix):
        raise ValueError('ragged QR matrix')
    work = [list(row) for row in matrix]
    rhs = [float(v) for v in target]
    if len(rhs) != m:
        raise ValueError('QR target length mismatch')
    perm = list(range(n))
    limit = min(m, n)

    for k in range(limit):
        # Column pivoting: largest trailing column norm in rows k:.
        best_col = k
        best_norm2 = -1.0
        for col in range(k, n):
            norm2 = 0.0
            for i in range(k, m):
                v = work[i][col]
                norm2 += v * v
            if norm2 > best_norm2:
                best_norm2 = norm2
                best_col = col
        if best_norm2 <= 0.0 or not math.isfinite(best_norm2):
            break
        if best_col != k:
            for i in range(m):
                work[i][k], work[i][best_col] = work[i][best_col], work[i][k]
            perm[k], perm[best_col] = perm[best_col], perm[k]
        x = [work[i][k] for i in range(k, m)]
        xnorm = math.sqrt(stable_sum((v * v for v in x), 'householder norm'))
        if xnorm == 0.0:
            continue
        alpha = -math.copysign(xnorm, x[0])
        v = x[:]
        v[0] -= alpha
        vnorm = math.sqrt(stable_sum((vi * vi for vi in v), 'householder vector'))
        if vnorm == 0.0:
            continue
        v = [vi / vnorm for vi in v]
        tail = m - k
        # Apply H = I - 2 v v^T to the trailing block.
        for col in range(k, n):
            dot = stable_sum((v[i] * work[k + i][col] for i in range(tail)),
                             'householder apply')
            factor = 2.0 * dot
            for i in range(tail):
                work[k + i][col] -= factor * v[i]
        # Apply the same reflector to the RHS.
        dot = stable_sum((v[i] * rhs[k + i] for i in range(tail)), 'householder rhs')
        factor = 2.0 * dot
        for i in range(tail):
            rhs[k + i] -= factor * v[i]

    r_rows = tuple(tuple(work[k][j] for j in range(n)) for k in range(limit))
    diag = tuple(r_rows[k][k] for k in range(limit))
    scale = abs(diag[0]) if diag else 0.0
    threshold = rank_tol * scale if scale > 0.0 else 0.0
    rank = 0
    for k, value in enumerate(diag):
        if abs(value) > threshold:
            rank = k + 1
        else:
            break
    d = tuple(rhs[:limit])
    return QRSystem(m=m, n=n, rank=rank, perm=tuple(perm), r_rows=r_rows, d=d,
                    diag=diag, rank_tol=rank_tol)


@dataclass(frozen=True, slots=True)
class ReferenceFit:
    """Independent centralized weighted least-squares result (RREF path)."""

    delta_free: tuple[float, ...]      # representative particular solution
    rank: int
    null_basis: tuple[tuple[float, ...], ...]
    loss: float

    def functional(self, g_free: tuple[float, ...], scale: float = 1.0) -> FunctionalValue:
        sensitivity = 0.0
        for basis in self.null_basis:
            sensitivity = max(sensitivity, abs(stable_sum(
                (a * b for a, b in zip(g_free, basis, strict=True)), 'null pairing')))
        unique = sensitivity <= UNIQUE_REL_TOL * max(1.0, scale, _norm(g_free))
        value = stable_sum((a * b for a, b in zip(g_free, self.delta_free, strict=True)),
                           'reference functional')
        return FunctionalValue(value=value, unique=unique, sensitivity=sensitivity)


def centralized_reference(rows, n_free: int) -> ReferenceFit:
    """Solve the centralized weighted LS via normal equations + Gauss-Jordan.

    ``rows`` are ``(weight, residual, coeff_free_tuple)`` over the free
    coordinates.  Locked coordinates are simply absent (their update is zero).
    This is intentionally a separate code path from the QR engine.
    """
    m = len(rows)
    if n_free == 0:
        loss = 0.5 * stable_sum((w * r * r for w, r, _ in rows), 'reference loss')
        return ReferenceFit((), 0, (), loss)
    matrix_n = [[0.0] * n_free for _ in range(n_free)]
    rhs = [0.0] * n_free
    loss_old_terms = 0.0
    for w, r, a in rows:
        sw = math.sqrt(w)
        loss_old_terms += w * r * r
        wa = [w * ai for ai in a]
        for i in range(n_free):
            rhs[i] += wa[i] * r
            ai = a[i]
            row_i = matrix_n[i]
            for j in range(n_free):
                row_i[j] += wa[i] * a[j]
    # Solve N delta = -A^T W r with Gauss-Jordan elimination and rank reveal.
    aug = [matrix_n[i][:] + [-rhs[i]] for i in range(n_free)]
    norm_scale = max((abs(aug[i][j]) for i in range(n_free) for j in range(n_free)),
                     default=0.0)
    tol = RANK_REL_TOL * max(1.0, norm_scale)
    pivot_cols: list[int] = []
    row = 0
    for col in range(n_free):
        pivot = max(range(row, n_free), key=lambda i: abs(aug[i][col]), default=None)
        if pivot is None or abs(aug[pivot][col]) <= tol:
            continue
        aug[row], aug[pivot] = aug[pivot], aug[row]
        piv = aug[row][col]
        aug[row] = [v / piv for v in aug[row]]
        for i in range(n_free):
            if i == row:
                continue
            factor = aug[i][col]
            if factor != 0.0:
                aug[i] = [aug[i][j] - factor * aug[row][j] for j in range(n_free + 1)]
        pivot_cols.append(col)
        row += 1
        if row == n_free:
            break
    rank = len(pivot_cols)
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n_free) if c not in pivot_set]
    delta = [0.0] * n_free
    for r_idx, col in enumerate(pivot_cols):
        delta[col] = aug[r_idx][n_free]
    null_basis = []
    # Map pivot column -> RREF row index (pivot rows are the first `rank` rows
    # in elimination order because pivots advance row one per accepted col).
    pivot_row_of_col = {col: i for i, col in enumerate(pivot_cols)}
    for free_col in free_cols:
        basis = [0.0] * n_free
        basis[free_col] = 1.0
        for col in pivot_cols:
            basis[col] = -aug[pivot_row_of_col[col]][free_col]
        null_basis.append(tuple(basis))
    loss = 0.0
    for w, r, a in rows:
        updated_residual = r + stable_sum(
            (ai * d for ai, d in zip(a, delta, strict=True)), 'reference residual')
        loss += 0.5 * w * updated_residual * updated_residual
    return ReferenceFit(tuple(delta), rank, tuple(null_basis), loss)
