"""Sparse Jacobian construction for nonlinear residual programs."""

from .batch import linearize_batch
from .budget import Limits
from .certificate import StructureCertificate, certify_structure
from .checking import DerivativeCheck, check_derivatives
from .csr import CSR
from .differentiate import Linearization, linearize, residuals
from .errors import BudgetError, ModelError, NumericalError, PrismError
from .exact import Polynomial, touches_limit, within_limit
from .fit_options import FitOptions
from .fit_result import FitResult, FitStep
from .graph import ResidualGraph
from .matrix_ops import matvec, rmatvec
from .nodes import Node
from .plan import Plan, compile_graph
from .solver import fit
from .stepping import (CandidateStep, CandidateVerdict, Confirmation, GuardChannel,
                       Observation, PartialEvidence, StepDecision, StepGuard, StepSession)

__all__ = [
    'BudgetError', 'CSR', 'CandidateStep', 'CandidateVerdict', 'Confirmation',
    'DerivativeCheck', 'FitOptions', 'FitResult', 'FitStep', 'GuardChannel', 'Limits',
    'Linearization', 'ModelError', 'Node', 'NumericalError', 'Observation',
    'PartialEvidence', 'Plan', 'Polynomial', 'PrismError', 'ResidualGraph',
    'StepDecision', 'StepGuard', 'StepSession', 'StructureCertificate',
    'certify_structure', 'check_derivatives', 'compile_graph', 'fit', 'linearize',
    'linearize_batch', 'matvec', 'residuals', 'rmatvec', 'touches_limit', 'within_limit',
]
