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
from .monitor import Monitor, SegmentReport
from .nodes import Node
from .plan import Plan, compile_graph
from .publication import Change, PublicationStore, SegmentKey, Version
from .segments import DerivativeEntry, SegmentResult, compute_segment
from .solver import fit
from .subscription import AlarmBus, Delivery, Subscription

__all__ = [
    'AlarmBus', 'BudgetError', 'CSR', 'Change', 'Delivery', 'DerivativeCheck',
    'DerivativeEntry', 'FitOptions', 'FitResult', 'FitStep', 'Limits',
    'Linearization', 'ModelError', 'Monitor', 'Node', 'NumericalError', 'Plan',
    'PrismError', 'PublicationStore', 'ResidualGraph', 'SegmentKey',
    'SegmentReport', 'SegmentResult', 'StructureCertificate', 'Subscription',
    'Version', 'certify_structure', 'check_derivatives', 'compute_segment',
    'compile_graph', 'fit', 'linearize', 'linearize_batch', 'matvec',
    'residuals', 'rmatvec',
]
