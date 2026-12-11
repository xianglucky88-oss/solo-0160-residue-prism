"""Per-segment residual and sparse derivative evaluation.

A segment is a contiguous-name subset of the plan's selected rows.  To keep
results bit-for-bit comparable with the batch caliber, the full point is
linearized once through the shared primal/tangent machinery and the chosen
rows are then sliced out.  Every stored derivative keeps its logical row and
column names, including structural slots whose numeric value is zero.
"""

from dataclasses import dataclass

from .differentiate import linearize
from .errors import NumericalError


@dataclass(frozen=True, slots=True)
class DerivativeEntry:
    row: str
    column: str
    value: float


@dataclass(frozen=True, slots=True)
class SegmentResult:
    sample: str
    segment: str
    residuals: tuple[float, ...]
    derivatives: tuple[DerivativeEntry, ...]
    charged_units: int
    reading_basis: frozenset
    reading_generation: int
    parameter_generation: int
    published_version: int = 0


def compute_segment(registry, sample, segment_name):
    """Evaluate one sample/segment pair through the shared plan."""
    plan = registry.plan
    row_positions = registry.segment_rows[segment_name]
    point = registry.point(sample)
    try:
        full = linearize(plan, point)
    except NumericalError as exc:
        raise NumericalError(f'{sample.name}.{segment_name}: {exc}') from exc
    row_names = plan.layout.rows
    column_names = plan.layout.columns
    residuals = tuple(full.residuals[row] for row in row_positions)
    derivatives = []
    for row in row_positions:
        for column, value in full.jacobian.entries(row):
            derivatives.append(DerivativeEntry(row_names[row], column_names[column], value))
    return SegmentResult(
        sample.name, segment_name, residuals, tuple(derivatives),
        registry.segment_charge(segment_name),
        registry.reading_basis(sample, segment_name),
        sample.generation, registry.parameter_generation,
    )
