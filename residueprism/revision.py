"""Revision shard records and canonical cross-shard aggregation."""

from .review_errors import (
    MissingMaterialsError,
    RevisionConflictError,
    UnresolvedRevisionError,
    VersionMixError,
)
from .review_protocol import (
    AggregationResult,
    Change,
    ReleaseBundle,
    RevisionRecord,
    RevisionShard,
    aggregate_revisions,
    prepare_release,
)


def aggregate_shards(release, shards, *, expected_stations=None,
                     expected_shard_ids=None):
    """Compile the retained release and merge every revision shard."""
    bundle = release if isinstance(release, ReleaseBundle) else ReleaseBundle.from_dict(release)
    prepared = prepare_release(bundle)
    return aggregate_revisions(
        prepared, shards,
        expected_stations=expected_stations,
        expected_shard_ids=expected_shard_ids)


__all__ = [
    'RevisionShard', 'RevisionRecord', 'Change', 'AggregationResult',
    'aggregate_revisions', 'aggregate_shards', 'prepare_release',
    'MissingMaterialsError', 'VersionMixError', 'RevisionConflictError',
    'UnresolvedRevisionError',
]
