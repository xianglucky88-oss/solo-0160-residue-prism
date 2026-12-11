"""Held-out-station entry points.

A station may only use the same-version published model, the duty review
result and its own local batch of raw samples.  It delivers per-sample raw
predictions and (when the parameter response is available) first-order
prediction responses, preserving sample identity and the padding mask.
"""

from .review_protocol import HeldoutBatch, PublishedModel
from .review_service import StationReport, predict_heldout, run_heldout_station, station_predict

__all__ = [
    'run_heldout_station', 'predict_heldout', 'station_predict',
    'HeldoutBatch', 'PublishedModel', 'StationReport',
]
