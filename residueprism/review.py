"""Residue Prism calibration revision review (public facade).

The module turns retained same-version calibration release material and
per-station revision shards into:

* a four-way curvature verdict of the published point
  (``non_stationary`` / ``negative_curvature`` / ``degenerate`` /
  ``positive_definite``), judged from the release-time weighted objective and
  its locked coordinates;
* the first-order parameter response to a common coefficient scaling all
  revisions, but only for a positive-definite stationary release with complete
  revision material;
* independent held-out-station per-sample raw predictions and chained
  first-order prediction responses, preserving sample identity and padding
  masks.

Entry points
------------
``run_job(request)`` / ``run_job_safe(request)``
    One-shot JSON-compatible job in, report dict out (used by the CLI).
``review_duty(release, shards, ...)``
    Duty-terminal classification and parameter response.
``run_heldout_station(published, review, batch)``
    Station-local prediction + prediction response.
``ReviewService`` / ``ReleaseArchive``
    Versioned retention with failure isolation between orders.

The command line is available as
``python -B -m residueprism.review_cli run request.json report.json`` and the
self-verifying demo as ``python -B -m residueprism review``.
"""

from .review_errors import (
    DEGENERATE,
    MISSING_MATERIALS,
    NEGATIVE_CURVATURE,
    NON_STATIONARY,
    OK,
    POSITIVE_DEFINITE,
    RESPONSE_AVAILABLE,
    RESPONSE_MISSING_MATERIALS,
    RESPONSE_NOT_DELIVERED,
    RESPONSE_PENDING,
    RESPONSE_VERSION_MISMATCH,
    VERDICT_LABELS_CN,
    VERDICT_TOKENS,
    MissingMaterialsError,
    RevisionConflictError,
    ReviewError,
    ReleaseMaterialError,
    StationMaterialError,
    UnresolvedRevisionError,
    VersionConflictError,
    VersionMixError,
)
from .review_math import (
    NotPositiveDefinite,
    ObjectiveAnalysis,
    RowJet,
    analyze_objective,
    cholesky_solve,
    gaussian_solve,
    jacobi_eigenvalues,
    parameter_response as math_parameter_response,
    propagate_jets,
)
from .review_protocol import (
    PROTOCOL,
    AggregationResult,
    Change,
    HeldoutBatch,
    HeldoutSample,
    PublishedModel,
    ReleaseArchive,
    ReleaseBundle,
    RevisionRecord,
    RevisionShard,
    aggregate_revisions,
    canonical_json,
    fingerprint,
    graph_from_spec,
    prepare_release,
)
from .review_service import (
    DutyReport,
    ReviewService,
    StationReport,
    classify_release,
    compute_parameter_response,
    duty_review,
    predict_heldout,
    review_duty,
    review_job,
    review_release,
    run_heldout_station,
    run_job,
    run_job_safe,
    run_review_job,
    station_predict,
)

__all__ = [
    # protocol
    'PROTOCOL', 'canonical_json', 'fingerprint', 'graph_from_spec',
    'ReleaseBundle', 'prepare_release',
    'RevisionShard', 'RevisionRecord', 'Change', 'HeldoutBatch', 'HeldoutSample',
    'PublishedModel', 'ReleaseArchive', 'AggregationResult',
    # service entry points
    'review_duty', 'duty_review', 'review_release', 'classify_release',
    'compute_parameter_response', 'run_heldout_station', 'predict_heldout',
    'station_predict', 'run_job', 'run_job_safe', 'review_job', 'run_review_job',
    'ReviewService', 'DutyReport', 'StationReport',
    # math
    'analyze_objective', 'math_parameter_response', 'jacobi_eigenvalues',
    'cholesky_solve', 'gaussian_solve', 'propagate_jets', 'ObjectiveAnalysis',
    'RowJet', 'NotPositiveDefinite',
    # verdict / status vocabulary
    'NON_STATIONARY', 'NEGATIVE_CURVATURE', 'DEGENERATE', 'POSITIVE_DEFINITE',
    'VERDICT_TOKENS', 'VERDICT_LABELS_CN', 'OK',
    'RESPONSE_AVAILABLE', 'RESPONSE_NOT_DELIVERED',
    'RESPONSE_MISSING_MATERIALS', 'RESPONSE_VERSION_MISMATCH', 'RESPONSE_PENDING',
    # errors
    'ReviewError', 'ReleaseMaterialError', 'MissingMaterialsError',
    'VersionMixError', 'RevisionConflictError', 'UnresolvedRevisionError',
    'StationMaterialError', 'VersionConflictError',
]
