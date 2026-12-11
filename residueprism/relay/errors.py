"""Distributed weighted-linearized calibration release coordination.

This subpackage implements the complete observation-version publication
protocol described in the task:

* collection stations submit shards of one observation round;
* identical re-transmissions are counted once;
* missing shards and same-number/same-version conflicts block publication;
* common parameters share canonical identities through registered aliases,
  while every station owns its own bias coordinate (shared by its shards);
* locked coordinates keep their old values;
* every published release is immutable and keeps its own coordinate/alias
  snapshot and training report;
* holdout batches are answered against a named release with the old-point
  prediction and the one-update first-order prediction;
* a numeric prediction is returned only when *every* optimal weighted least
  squares update gives the same value; otherwise the item is marked
  ``non_unique`` (无唯一值) or ``incomplete`` (资料未齐);
* revoke/correct a station produces a new release while old releases stay
  queryable;
* assembly is a pure function of the final material state, so shard packing,
  holdout packing and operation arrival order cannot change attribution or
  status.

The numerical core is a rank-revealing weighted QR; an independent
normal-equation/RREF reference lives in :mod:`residueprism.relay.reference`
and is used by the acceptance drill to enforce the 1e-9 agreement bound.
"""

from ..errors import ModelError, PrismError


class RelayError(PrismError):
    """Base class for the release coordination layer."""


class SubmissionError(RelayError):
    """A submitted shard or observation fails structural validation."""


class PublicationBlocked(RelayError):
    """A publication was refused because the observation version is incomplete.

    The coordinator normally returns a :class:`~residueprism.relay.model.PublishOutcome`
    with ``ok=False`` instead of raising; this exception is available for
    strict callers.
    """

    def __init__(self, reasons):
        self.reasons = tuple(reasons)
        super().__init__('publication blocked: ' + '; '.join(self.reasons))


class UnknownRelease(RelayError):
    """The requested release reference does not identify a published version."""
