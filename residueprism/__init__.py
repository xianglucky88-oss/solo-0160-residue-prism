"""Sparse Jacobian construction for nonlinear residual programs."""

from .batch import linearize_batch
from .budget import Limits
from .certificate import StructureCertificate, certify_structure
from .checking import DerivativeCheck, check_derivatives
from .csr import CSR
from .differentiate import Linearization, linearize, residuals
from .errors import BudgetError, ModelError, NumericalError, PrismError
from .fit_options import FitOptions
from .fit_result import FitResult, FitStep
from .graph import ResidualGraph
from .matrix_ops import matvec, rmatvec
from .nodes import Node
from .plan import Plan, compile_graph
from .review import (
    DEGENERATE,
    NEGATIVE_CURVATURE,
    NON_STATIONARY,
    POSITIVE_DEFINITE,
    ReviewService,
    classify_release,
    review_duty,
    run_heldout_station,
    run_job,
    run_job_safe,
)
from .solver import fit

__all__ = [
    'BudgetError', 'CSR', 'DerivativeCheck', 'FitOptions', 'FitResult', 'FitStep',
    'Limits', 'Linearization', 'ModelError', 'Node', 'NumericalError', 'Plan',
    'PrismError', 'ResidualGraph', 'StructureCertificate', 'certify_structure',
    'check_derivatives', 'compile_graph', 'fit', 'linearize', 'linearize_batch',
    'matvec', 'residuals', 'rmatvec',
    # calibration revision review
    'review_duty', 'classify_release', 'run_heldout_station', 'run_job',
    'run_job_safe', 'ReviewService', 'NON_STATIONARY', 'NEGATIVE_CURVATURE',
    'DEGENERATE', 'POSITIVE_DEFINITE',
]
