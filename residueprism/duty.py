"""Duty-terminal entry points for the calibration revision review.

The implementation lives in :mod:`residueprism.review_service`; this module is
a stable, domain-named facade for duty-side callers.
"""

from .review_errors import (
    DEGENERATE,
    NEGATIVE_CURVATURE,
    NON_STATIONARY,
    POSITIVE_DEFINITE,
    VERDICT_LABELS_CN,
    VERDICT_TOKENS,
)
from .review_protocol import ReleaseArchive, ReleaseBundle, RevisionShard
from .review_service import (
    DutyReport,
    ReviewService,
    classify_release,
    compute_parameter_response,
    duty_review,
    review_duty,
    review_release,
    run_job,
    run_job_safe,
    review_job,
    run_review_job,
)

__all__ = [
    'review_duty', 'duty_review', 'review_release', 'classify_release',
    'compute_parameter_response', 'run_job', 'run_job_safe', 'review_job',
    'run_review_job', 'ReviewService', 'ReleaseArchive', 'ReleaseBundle',
    'RevisionShard', 'DutyReport', 'NON_STATIONARY', 'NEGATIVE_CURVATURE',
    'DEGENERATE', 'POSITIVE_DEFINITE', 'VERDICT_TOKENS', 'VERDICT_LABELS_CN',
]
