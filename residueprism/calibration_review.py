"""Calibration revision review facade (alias module).

The canonical implementation and contract live in :mod:`residueprism.review`
and :mod:`residueprism.review_service` / :mod:`residueprism.review_protocol`.
"""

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
from .review_protocol import (
    ReleaseArchive,
    ReleaseBundle,
    RevisionShard,
)

__all__ = [
    'review_duty', 'classify_release', 'run_heldout_station', 'run_job',
    'run_job_safe', 'ReviewService', 'ReleaseArchive', 'ReleaseBundle',
    'RevisionShard', 'NON_STATIONARY', 'NEGATIVE_CURVATURE', 'DEGENERATE',
    'POSITIVE_DEFINITE',
]
