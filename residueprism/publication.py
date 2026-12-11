"""Atomic published result versions and an ordered change journal.

All readers (the query side and every alarm subscription) resolve against the
same committed versions.  A commit either installs a complete new snapshot and
its journal changes together, or it installs nothing, so no reader can ever
observe a half-applied correction.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class SegmentKey:
    sample: str
    segment: str


@dataclass(frozen=True, slots=True)
class Change:
    """One published result transition within a version."""

    delivery_id: int
    sample: str
    segment: str
    version: int
    supersedes: str | None
    result_id: str | None


@dataclass(frozen=True, slots=True)
class Version:
    number: int
    results: dict[SegmentKey, str]
    changes: tuple[Change, ...]


@dataclass(slots=True)
class PublicationStore:
    results: dict[str, object] = field(default_factory=dict)
    _visible: dict[SegmentKey, str] = field(default_factory=dict)
    _versions: list[Version] = field(default_factory=list)
    _next_result: int = 0
    _next_delivery: int = 0

    def __post_init__(self):
        if not self._versions:
            self._versions.append(Version(0, {}, ()))

    # -- introspection ------------------------------------------------------

    @property
    def current_version(self):
        return self._versions[-1].number

    def visible_result_id(self, key):
        return self._visible.get(key)

    def result(self, result_id):
        return self.results[result_id]

    def snapshot(self):
        """Immutable copy of the currently visible (key -> result id) map."""
        return dict(self._visible)

    # -- atomic commit ------------------------------------------------------

    def commit(self, replacements):
        """Apply computed replacements atomically.

        ``replacements`` maps a :class:`SegmentKey` to either a new result
        object or ``None`` (the previously published result is withdrawn).
        Only keys whose visible result actually changes produce journal
        entries; the whole switch installs as one immutable snapshot.
        """
        if not replacements:
            return self._versions[-1]
        new_visible = dict(self._visible)
        changes = []
        staged = []
        next_version = self._versions[-1].number + 1
        for key, result in replacements.items():
            previous = self._visible.get(key)
            if result is None:
                if previous is None:
                    continue
                result_id = None
            else:
                self._next_result += 1
                result_id = f'result-{self._next_result}'
                staged.append((result_id, result))
            if result_id == previous:
                continue
            self._next_delivery += 1
            changes.append(Change(self._next_delivery, key.sample, key.segment,
                                  next_version, previous, result_id))
            if result_id is None:
                new_visible.pop(key, None)
            else:
                new_visible[key] = result_id
        if not changes:
            return self._versions[-1]
        for result_id, result in staged:
            object.__setattr__(result, 'published_version', next_version)
            self.results[result_id] = result
        version = Version(next_version, new_visible, tuple(changes))
        self._visible = new_visible
        self._versions.append(version)
        return version

    def changes_after(self, delivery_cursor):
        """All journal changes with delivery id strictly after the cursor."""
        out = []
        for version in self._versions[1:]:
            for change in version.changes:
                if change.delivery_id > delivery_cursor:
                    out.append(change)
        return out
