"""Revision-focused facade: shard aggregation plus duty review."""

from .revision import (
    AggregationResult,
    Change,
    RevisionRecord,
    RevisionShard,
    aggregate_shards,
    aggregate_revisions,
)
from .review_service import compute_parameter_response, review_duty

__all__ = [
    'RevisionShard', 'RevisionRecord', 'Change', 'AggregationResult',
    'aggregate_revisions', 'aggregate_shards', 'review_duty',
    'compute_parameter_response',
]
