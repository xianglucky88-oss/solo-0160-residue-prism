"""Failure categories for the calibration revision review protocol.

The review flow separates *domain outcomes* (missing material, mixed
versions, conflicting revisions) from malformed requests.  Domain outcomes
are reported inside :class:`~residueprism.review_service.DutyReport` /
:class:`~residueprism.review_service.StationReport` with stable
``error_code`` strings; the exception types here are used by the strict
programming API and by the CLI envelope.
"""

from .errors import PrismError


class ReviewError(PrismError):
    """Base class for review protocol failures."""

    code = 'review_error'


class ReleaseMaterialError(ReviewError):
    """The retained same-version release material cannot be compiled."""

    code = 'release_material_error'


class MissingMaterialsError(ReviewError):
    """One or more required revision shards or records are absent."""

    code = 'missing_materials'


class VersionMixError(ReviewError):
    """A revision shard or station payload targets another release version."""

    code = 'version_mismatch'


class RevisionConflictError(ReviewError):
    """Merged revision shards disagree about the same sample coordinate."""

    code = 'revision_conflict'


class UnresolvedRevisionError(ReviewError):
    """A revision change does not name a coordinate of the release model."""

    code = 'unresolved_revision'


class StationMaterialError(ReviewError):
    """A held-out station cannot build its predictions from the payload."""

    code = 'station_material_error'


class VersionConflictError(ReviewError):
    """An immutable release version is republished with different content."""

    code = 'version_conflict'


# Stable machine-readable outcome codes used in JSON reports.
OK = 'ok'
MISSING_MATERIALS = 'missing_materials'
VERSION_MISMATCH = 'version_mismatch'
REVISION_CONFLICT = 'revision_conflict'
UNRESOLVED_REVISION = 'unresolved_revision'
RELEASE_MATERIAL_ERROR = 'release_material_error'
STATION_MATERIAL_ERROR = 'station_material_error'
INVALID_REQUEST = 'invalid_request'

# Verdict tokens.  These are the canonical English codes mirrored by the
# Chinese labels in the task statement.
NON_STATIONARY = 'non_stationary'
NEGATIVE_CURVATURE = 'negative_curvature'
DEGENERATE = 'degenerate'
POSITIVE_DEFINITE = 'positive_definite'

VERDICT_TOKENS = (
    NON_STATIONARY,
    NEGATIVE_CURVATURE,
    DEGENERATE,
    POSITIVE_DEFINITE,
)

VERDICT_LABELS_CN = {
    NON_STATIONARY: '非驻点',
    NEGATIVE_CURVATURE: '存在负曲率的驻点',
    DEGENERATE: '无负曲率但退化的驻点',
    POSITIVE_DEFINITE: '自由参数方向曲率正定的驻点',
}

# Parameter-response delivery states.
RESPONSE_AVAILABLE = 'available'
RESPONSE_NOT_DELIVERED = 'not_delivered'
RESPONSE_MISSING_MATERIALS = 'missing_materials'
RESPONSE_VERSION_MISMATCH = 'version_mismatch'
RESPONSE_REVISION_ERROR = 'revision_material_error'
RESPONSE_PENDING = 'pending_parameter_response'
RESPONSE_UNSUPPORTED = 'response_unavailable'
