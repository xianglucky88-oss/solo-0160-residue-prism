"""Online monitor: on-demand residual/sensitivity queries with published versions.

The monitor removes the batch gate that waits for every reading of a batch.
A sample/segment pair is served as soon as its own related readings are
present, subject to an independent logical quota charged in the same unit the
batch path uses.  Every served result is committed to an atomic visible
version, so the query side and alarm subscriptions always reference the same
published results and never a half-applied correction.
"""

from dataclasses import dataclass

from .budget import require_limit
from .errors import BudgetError, ModelError
from .publication import PublicationStore, SegmentKey
from .registry import MonitorRegistry
from .segments import compute_segment
from .subscription import AlarmBus


@dataclass(frozen=True, slots=True)
class SegmentReport:
    sample: str
    segment: str
    status: str                    # 'available' | 'missing_readings' | 'over_quota'
    version: int
    result_id: str | None
    result: object | None
    missing_readings: tuple[str, ...]
    charged_units: int


class Monitor:
    def __init__(self, plan, segments, *, parameter_inputs=(), query_limit=None):
        self.registry = MonitorRegistry(plan, segments, parameter_inputs=parameter_inputs)
        self.store = PublicationStore()
        self.alarms = AlarmBus(self.store)
        # Independent query quota, expressed in batch-cell units.
        self.query_limit = (plan.limits.max_batch_cells if query_limit is None
                            else query_limit)
        if type(self.query_limit) is not int or self.query_limit < 0:
            raise ModelError('query_limit must be a non-negative integer')

    # -- delegation of the registered scope and state ----------------------

    def register_sample(self, name, *, fill_inputs=()):
        return self.registry.register_sample(name, fill_inputs=fill_inputs)

    def submit_reading(self, sample, input_name, value):
        return self.registry.submit_reading(sample, input_name, value)

    def invalidate_reading(self, sample, input_name):
        return self.registry.invalidate_reading(sample, input_name)

    def set_parameters(self, values):
        return self.registry.set_parameters(values)

    def subscribe(self, name, *, segments=None):
        if segments is not None:
            allowed = set(self.registry.segment_order)
            for segment in segments:
                if segment not in allowed:
                    raise ModelError(f'unknown segment {segment!r}')
        return self.alarms.subscribe(name, segments=segments)

    # -- query --------------------------------------------------------------

    def query(self, sample_name, segments=None):
        """Serve the requested segments for one registered sample on demand.

        Available pairs are computed and committed in a single atomic
        version; pairs that lack readings or exceed the independent quota are
        reported with their status and never block the rest of the request.
        """
        registry = self.registry
        sample = registry._sample(sample_name)
        requested = registry.require_segments(segments)
        reports = []
        replacements = {}
        for segment_name in requested:
            key = SegmentKey(sample.name, segment_name)
            charge = registry.segment_charge(segment_name)
            # Independent quota is checked first in the batch unit caliber.
            try:
                require_limit('monitor query cells', charge, self.query_limit)
            except BudgetError:
                reports.append(SegmentReport(sample.name, segment_name, 'over_quota',
                                             self.store.current_version, None, None, (), charge))
                continue
            missing = registry.missing_readings(sample, segment_name)
            if missing:
                reports.append(SegmentReport(sample.name, segment_name, 'missing_readings',
                                             self.store.current_version, None, None,
                                             tuple(missing), charge))
                continue
            basis = registry.reading_basis(sample, segment_name)
            existing_id = self.store.visible_result_id(key)
            if existing_id is not None and self._still_current(existing_id, basis):
                reports.append(self._available_report(key, existing_id, charge))
                continue
            replacements[key] = compute_segment(registry, sample, segment_name)
        version = self.store.commit(replacements)
        for key in replacements:
            result_id = version.results[key]
            reports.append(self._available_report(key, result_id,
                                                  registry.segment_charge(key.segment)))
        order = {name: index for index, name in enumerate(requested)}
        reports.sort(key=lambda report: order[report.segment])
        return tuple(reports)

    def _still_current(self, result_id, reading_basis):
        result = self.store.result(result_id)
        if result.parameter_generation != self.registry.parameter_generation:
            return False
        return result.reading_basis == reading_basis

    def _available_report(self, key, result_id, charge):
        result = self.store.result(result_id)
        return SegmentReport(key.sample, key.segment, 'available',
                             result.published_version, result_id, result, (), charge)

    # -- explicit correction publication ------------------------------------

    def publish_corrections(self, sample_name, segments=None):
        """Re-evaluate already published pairs whose inputs changed.

        Pairs that remain current are left untouched; pairs whose shared
        readings were corrected switch to a new result inside one version, and
        pairs that can no longer be evaluated are withdrawn.  Unpublished
        pairs stay invisible rather than being force-published.
        """
        registry = self.registry
        sample = registry._sample(sample_name)
        requested = registry.require_segments(segments)
        replacements = {}
        for segment_name in requested:
            key = SegmentKey(sample.name, segment_name)
            existing_id = self.store.visible_result_id(key)
            # Only currently visible results can be corrected or withdrawn.
            if existing_id is None:
                continue
            basis = registry.reading_basis(sample, segment_name)
            if self._still_current(existing_id, basis):
                continue
            if registry.missing_readings(sample, segment_name):
                replacements[key] = None
            else:
                replacements[key] = compute_segment(registry, sample, segment_name)
        return self.store.commit(replacements)

    # -- alarm passthrough --------------------------------------------------

    def pull(self, subscription, *, max_items=None):
        name = subscription if isinstance(subscription, str) else subscription.name
        return self.alarms.pull(name, max_items=max_items)

    def confirm(self, subscription, delivery_id):
        name = subscription if isinstance(subscription, str) else subscription.name
        return self.alarms.confirm(name, delivery_id)
