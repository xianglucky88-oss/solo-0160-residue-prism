"""Exact local calculus for the revision review.

At the released point ``p0`` the review must decide the curvature class of
the *actual* weighted fitting objective in the free-parameter directions and,
for a positive-definite stationary release, compute the first-order parameter
response to a common coefficient ``lambda`` multiplying every revision.

The objective is

    Phi(theta, lambda) = 1/2 sum_s w_s r_s(theta, p_lambda)^2 + lock terms
    p_lambda = p0 + lambda * delta

where ``delta`` is the aggregated revision direction over graph input
coordinates (zero on free parameter coordinates).  Implicit differentiation
of the stationarity equation ``grad_theta Phi = 0`` gives

    H theta' + g_lambda = 0,
    H   = sum_s w_s (J_s^T J_s + r_s R_s),
    g_lambda = sum_s w_s (J_s^T q_s + r_s K_s),

with ``R_s = d^2 r_s / d theta^2``, ``q_s = d r_s / d lambda`` and
``K_s = d/d theta (d r_s / d lambda)``.

All derivatives are produced by a forward second-order jet over the compiled
residual program.  The jet carries, for every slot, the primal value, the
gradient and Hessian wrt the ordered free parameters, the directional
derivative along the revision direction, and its mixed theta/lambda
derivative.  For affine and quadratic residuals the result is exact up to
floating-point rounding; the same engine also covers the library's other
smooth operations.  Everything here uses the Python standard library.
"""

from dataclasses import dataclass
from math import cos, exp, fsum, sin, sqrt

from .numbers import finite
from .review_errors import (
    DEGENERATE,
    NEGATIVE_CURVATURE,
    NON_STATIONARY,
    POSITIVE_DEFINITE,
)
from .rules import evaluate as rule_evaluate


# ---------------------------------------------------------------------------
# Dense linear algebra (standard library only)
# ---------------------------------------------------------------------------

def _symmetrize(matrix):
    n = len(matrix)
    out = [list(map(float, row)) for row in matrix]
    for i in range(n):
        for j in range(i + 1, n):
            value = 0.5 * (out[i][j] + out[j][i])
            out[i][j] = out[j][i] = value
    return out


def jacobi_eigenvalues(matrix, *, max_sweeps=240, off_diag_tol=1e-14):
    """Eigenvalues of a symmetric matrix via cyclic Jacobi rotations.

    Returns eigenvalues sorted ascending.  The input is not modified.
    """
    a = _symmetrize(matrix)
    n = len(a)
    if n == 0:
        return ()
    scale = max(1.0, max(abs(a[i][j]) for i in range(n) for j in range(n)))
    for _ in range(max_sweeps):
        off = sqrt(fsum(a[i][j] * a[i][j]
                        for i in range(n) for j in range(i + 1, n)))
        if off <= off_diag_tol * scale:
            break
        for i in range(n):
            for j in range(i + 1, n):
                aij = a[i][j]
                if aij == 0.0:
                    continue
                app, aqq = a[i][i], a[j][j]
                tau = (aqq - app) / (2.0 * aij)
                if tau == 0.0:
                    t = 1.0
                else:
                    t = (1.0 / (abs(tau) + sqrt(1.0 + tau * tau)))
                    if tau < 0.0:
                        t = -t
                c = 1.0 / sqrt(1.0 + t * t)
                s = t * c
                for k in range(n):
                    aik, ajk = a[i][k], a[j][k]
                    a[i][k] = c * aik - s * ajk
                    a[j][k] = s * aik + c * ajk
                for k in range(n):
                    aki, akj = a[k][i], a[k][j]
                    a[k][i] = c * aki - s * akj
                    a[k][j] = s * aki + c * akj
    return tuple(sorted(a[i][i] for i in range(n)))


class NotPositiveDefinite(ValueError):
    """Raised when a Cholesky pivot is non-positive."""


def cholesky_solve(matrix, rhs):
    """Solve A x = b for a symmetric positive-definite A."""
    a = _symmetrize(matrix)
    n = len(a)
    b = tuple(map(float, rhs))
    if len(b) != n:
        raise ValueError('rhs length does not match matrix')
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            if j == i:
                diag = a[i][i] - fsum(lower[i][k] * lower[i][k]
                                      for k in range(i))
                if not (diag > 0.0):
                    raise NotPositiveDefinite(
                        f'matrix is not positive definite at pivot {i}: {diag!r}')
                lower[i][i] = sqrt(diag)
            else:
                numerator = a[i][j] - fsum(lower[i][k] * lower[j][k]
                                           for k in range(j))
                lower[i][j] = numerator / lower[j][j]
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - fsum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = ((y[i] - fsum(lower[k][i] * x[k] for k in range(i + 1, n)))
                / lower[i][i])
    # One iterative-refinement step in float64 to tighten the solve.
    residual = [b[i] - fsum(a[i][j] * x[j] for j in range(n)) for i in range(n)]
    if any(residual):
        dy = [0.0] * n
        for i in range(n):
            dy[i] = (residual[i] - fsum(lower[i][k] * dy[k] for k in range(i))) / lower[i][i]
        dx = [0.0] * n
        for i in range(n - 1, -1, -1):
            dx[i] = ((dy[i] - fsum(lower[k][i] * dx[k] for k in range(i + 1, n)))
                     / lower[i][i])
        x = [x[i] + dx[i] for i in range(n)]
    return tuple(finite(v, 'parameter response component') for v in x)


def gaussian_solve(matrix, rhs):
    """Dense Gaussian elimination with partial pivoting (fallback)."""
    n = len(matrix)
    a = [list(map(float, matrix[i])) + [float(rhs[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) == 0.0:
            raise NotPositiveDefinite('singular matrix')
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        pivot_value = a[col][col]
        for row in range(col + 1, n):
            factor = a[row][col] / pivot_value
            if factor:
                for j in range(col, n + 1):
                    a[row][j] -= factor * a[col][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (a[i][n] - fsum(a[i][j] * x[j] for j in range(i + 1, n))) / a[i][i]
    return tuple(finite(v, 'linear solve component') for v in x)


# ---------------------------------------------------------------------------
# Second-order jet over a compiled residueprism program
# ---------------------------------------------------------------------------

def _second_partials(op, values, scale):
    """Return (first partials, second-partial matrix) for one scalar op."""
    if op == 'constant':
        return (), ()
    if op == 'add':
        return (1.0, 1.0), ((0.0, 0.0), (0.0, 0.0))
    if op == 'affine':
        return (float(scale),), ((0.0,),)
    if op == 'square':
        value = values[0]
        return (2.0 * value,), ((2.0,),)
    if op == 'mul':
        a, b = values[0], values[1]
        return (b, a), ((0.0, 1.0), (1.0, 0.0))
    if op == 'tanh':
        argument = values[0]
        tail = exp(-2.0 * abs(argument))
        first = 4.0 * tail / ((1.0 + tail) ** 2)
        sign = 1.0 if argument >= 0.0 else -1.0
        tanh_value = sign * (1.0 - tail) / (1.0 + tail)
        second = -2.0 * tanh_value * first
        return (first,), ((second,),)
    if op == 'sin':
        argument = values[0]
        return (cos(argument),), ((-sin(argument),),)
    raise ValueError(f'unsupported jet operation {op!r}')  # pragma: no cover


@dataclass(frozen=True, slots=True)
class RowJet:
    """Jet of one residual output at the release point."""

    value: float
    gradient: tuple[float, ...]          # d r / d theta  (length p)
    hessian: tuple[tuple[float, ...], ...]  # d2 r / d theta^2 (p x p)
    lambda_derivative: float             # d r / d lambda along delta
    mixed: tuple[float, ...]             # d/d theta (d r / d lambda)


def propagate_jets(plan, point, delta):
    """Run the second-order jet; return one :class:`RowJet` per selected row.

    ``point`` is the full graph input vector in ``layout.inputs`` order at
    the release.  ``delta`` is the revision direction in the same coordinate
    order (zeros where no revision applies).
    """
    layout = plan.layout
    n_inputs = len(layout.inputs)
    p = len(layout.columns)
    point = tuple(float(v) for v in point)
    if len(point) != n_inputs:
        raise ValueError('point length does not match plan inputs')
    delta = tuple(float(v) for v in (delta if delta is not None else (0.0,) * n_inputs))
    if len(delta) != n_inputs:
        raise ValueError('delta length does not match plan inputs')
    free_index = {position: k for k, position in enumerate(layout.movable)}

    # Each slot stores (value, grad[p], hess[p][p], d_lambda, mixed[p]).
    jets = []
    primal_values = []
    for instruction in plan.program.instructions:
        if instruction.input_index is not None:
            j = instruction.input_index
            value = finite(point[j], 'release coordinate')
            grad = [0.0] * p
            if j in free_index:
                grad[free_index[j]] = 1.0
            hess = [[0.0] * p for _ in range(p)]
            d_lambda = delta[j]
            mixed = [0.0] * p
            jets.append((value, tuple(grad), tuple(map(tuple, hess)),
                         d_lambda, tuple(mixed)))
            primal_values.append(value)
            continue

        operand_values = [primal_values[parent] for parent in instruction.operands]
        firsts, second = _second_partials(instruction.op, operand_values,
                                         instruction.scale)
        operand_jets = [jets[parent] for parent in instruction.operands]

        value = finite(rule_evaluate(instruction, primal_values),
                       f'jet slot {len(jets)}')

        grad = [0.0] * p
        for a, oj in enumerate(operand_jets):
            fa = firsts[a]
            og = oj[1]
            for k in range(p):
                grad[k] += fa * og[k]

        hess = [[0.0] * p for _ in range(p)]
        for k in range(p):
            for ell in range(p):
                total = 0.0
                for a, oj in enumerate(operand_jets):
                    total += firsts[a] * oj[2][k][ell]
                    for b, ok in enumerate(operand_jets):
                        total += second[a][b] * oj[1][k] * ok[1][ell]
                hess[k][ell] = total

        d_lambda = fsum(firsts[a] * oj[3] for a, oj in enumerate(operand_jets))

        mixed = [0.0] * p
        for k in range(p):
            total = 0.0
            for a, oj in enumerate(operand_jets):
                total += firsts[a] * oj[4][k]
                for b, ok in enumerate(operand_jets):
                    total += second[a][b] * ok[1][k] * oj[3]
            mixed[k] = total

        jets.append((value, tuple(grad), tuple(map(tuple, hess)),
                     d_lambda, tuple(mixed)))
        primal_values.append(value)

    return tuple(RowJet(*jets[slot]) for slot in plan.program.output_slots)


# ---------------------------------------------------------------------------
# Objective-level derivatives and verdict
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ObjectiveAnalysis:
    residuals: tuple[float, ...]
    jacobian: tuple[tuple[float, ...], ...]
    gradient: tuple[float, ...]
    hessian: tuple[tuple[float, ...], ...]
    grad_lambda: tuple[float, ...]
    lambda_derivatives: tuple[float, ...]
    mixed_derivatives: tuple[tuple[float, ...], ...]
    gradient_norm: float
    eigenvalues: tuple[float, ...]
    min_eigenvalue: float
    curvature_scale: float
    rank: int
    verdict: str
    tolerances: tuple[float, float]


def analyze_objective(plan, point, weights, delta=None, *,
                      gradient_tol=1e-8, curvature_rel_tol=1e-10):
    """Compute gradient, exact Hessian, lambda cross derivative and verdict."""
    weights = tuple(float(w) for w in weights)
    rows = len(plan.layout.rows)
    if len(weights) != rows:
        raise ValueError('weights must cover every selected residual row')
    if any(w <= 0.0 for w in weights):
        raise ValueError('row weights must be strictly positive')
    p = len(plan.layout.columns)
    row_jets = propagate_jets(plan, point, delta)

    residuals = tuple(rj.value for rj in row_jets)
    jacobian = tuple(rj.gradient for rj in row_jets)
    lambda_derivatives = tuple(rj.lambda_derivative for rj in row_jets)
    mixed = tuple(rj.mixed for rj in row_jets)

    gradient = [0.0] * p
    grad_lambda = [0.0] * p
    hessian = [[0.0] * p for _ in range(p)]

    for s, rj in enumerate(row_jets):
        w = weights[s]
        r = rj.value
        wr = w * r
        j = rj.gradient
        for k in range(p):
            gradient[k] += wr * j[k]
            grad_lambda[k] += w * (j[k] * rj.lambda_derivative + r * rj.mixed[k])
            for ell in range(p):
                hessian[k][ell] += w * (j[k] * j[ell] + r * rj.hessian[k][ell])

    gradient = tuple(gradient)
    grad_lambda = tuple(grad_lambda)
    hessian_t = tuple(tuple(row) for row in hessian)
    gradient_norm = sqrt(fsum(g * g for g in gradient)) if p else 0.0

    eigenvalues = jacobi_eigenvalues(hessian_t) if p else ()
    curvature_scale = max(1.0, max((abs(v) for row in hessian_t for v in row),
                                   default=1.0))
    if p:
        min_eigenvalue = eigenvalues[0]
        zero_bound = curvature_rel_tol * curvature_scale
        rank = sum(1 for value in eigenvalues if value > zero_bound)
        if gradient_norm > gradient_tol:
            verdict = NON_STATIONARY
        elif min_eigenvalue < -zero_bound:
            verdict = NEGATIVE_CURVATURE
        elif min_eigenvalue <= zero_bound:
            verdict = DEGENERATE
        else:
            verdict = POSITIVE_DEFINITE
    else:
        # The curvature form on the zero-dimensional free space is vacuously
        # positive definite; there is no direction in which curvature can fail.
        min_eigenvalue = float('inf')
        rank = 0
        verdict = POSITIVE_DEFINITE if gradient_norm <= gradient_tol else NON_STATIONARY

    return ObjectiveAnalysis(
        residuals=residuals,
        jacobian=jacobian,
        gradient=gradient,
        hessian=hessian_t,
        grad_lambda=grad_lambda,
        lambda_derivatives=lambda_derivatives,
        mixed_derivatives=mixed,
        gradient_norm=gradient_norm,
        eigenvalues=eigenvalues,
        min_eigenvalue=min_eigenvalue,
        curvature_scale=curvature_scale,
        rank=rank,
        verdict=verdict,
        tolerances=(gradient_tol, curvature_rel_tol),
    )


def parameter_response(analysis):
    """Return theta'(0) = -H^{-1} g_lambda for a PD analysis."""
    if analysis.verdict != POSITIVE_DEFINITE:
        raise NotPositiveDefinite(
            f'parameter response requires {POSITIVE_DEFINITE}, got {analysis.verdict}')
    return cholesky_solve(analysis.hessian,
                           tuple(-v for v in analysis.grad_lambda))


def prediction_response(jacobian_row, parameter_names, response, column_names):
    """Chain-rule prediction response ``J_predict * theta'`` for one output.

    ``jacobian_row`` is the CSR-style mapping column-position -> value for the
    prediction output, ``column_names`` are the plan's free column names and
    ``parameter_names`` the order in which ``response`` is expressed.
    """
    if response is None:
        return None
    response_by_name = {name: float(value)
                        for name, value in zip(parameter_names, response, strict=True)}
    total = 0.0
    for col, value in jacobian_row:
        name = column_names[col]
        total += value * response_by_name.get(name, 0.0)
    return finite(total, 'prediction response')
