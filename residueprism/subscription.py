"""Independent alarm consumption progress over published changes.

Each subscription owns its own cursor into the shared, append-only change
journal.  Pulling never mutates the cursor; an explicit confirm advances it.
Re-pulling the same cursor therefore returns the same delivery ids, letting a
consumer de-duplicate on :attr:`Change.delivery_id`.
"""

from dataclasses import dataclass, field

from .errors import ModelError
from .nodes import identifier


@dataclass(frozen=True, slots=True)
class Delivery:
    delivery_id: int
    sample: str
    segment: str
    version: int
    kind: str                      # 'replaced' or 'withdrawn'
    supersedes: str | None
    result_id: str | None
    result: object | None


@dataclass(slots=True)
class Subscription:
    name: str
    segments: frozenset[str]
    cursor: int = 0
    delivered: dict[int, int] = field(default_factory=dict)

    def in_scope(self, change):
        return change.segment in self.segments


class AlarmBus:
    def __init__(self, store):
        self.store = store
        self._subscriptions = {}

    def subscribe(self, name, *, segments=None):
        name = identifier(name)
        if name in self._subscriptions:
            raise ModelError(f'subscription {name!r} already exists')
        if segments is None:
            scope = frozenset()
        else:
            chosen = tuple(identifier(value) for value in segments)
            if len(set(chosen)) != len(chosen):
                raise ModelError('subscription segments must be distinct')
            scope = frozenset(chosen)
        subscription = Subscription(name, scope)
        self._subscriptions[name] = subscription
        return subscription

    def pull(self, name, *, max_items=None):
        subscription = self._get(name)
        if max_items is not None and (type(max_items) is not int or max_items <= 0):
            raise ModelError('max_items must be a positive integer')
        deliveries = []
        for change in self.store.changes_after(subscription.cursor):
            if subscription.segments and not subscription.in_scope(change):
                continue
            result = self.store.result(change.result_id) if change.result_id else None
            kind = 'replaced' if change.result_id is not None else 'withdrawn'
            deliveries.append(Delivery(change.delivery_id, change.sample, change.segment,
                                       change.version, kind, change.supersedes,
                                       change.result_id, result))
            if max_items is not None and len(deliveries) >= max_items:
                break
        return tuple(deliveries)

    def confirm(self, name, delivery_id):
        subscription = self._get(name)
        if type(delivery_id) is not int or delivery_id < 0:
            raise ModelError('delivery id must be a non-negative integer')
        # The cursor is a high-water mark; confirming an old id is idempotent.
        subscription.cursor = max(subscription.cursor, delivery_id)
        return subscription.cursor

    def progress(self, name):
        return self._get(name).cursor

    def _get(self, name):
        try:
            return self._subscriptions[name]
        except KeyError:
            raise ModelError(f'unknown subscription {name!r}') from None
