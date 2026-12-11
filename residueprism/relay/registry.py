"""Registered parameter identities and alias resolution.

Common parameters denote one physical quantity under possibly different
station spellings; aliases map every spelling to one canonical coordinate id.
A station bias is the canonical coordinate ``bias:<station_id>`` and is shared
by every shard / observation attributed to that station.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import ModelError
from .model import BIAS_REF, CoordinateSpec


def bias_cid(station: str) -> str:
    return f'bias:{station}'


@dataclass
class ParameterRegistry:
    """Mutable identity registry; releases snapshot the resolution table."""

    coordinates: dict[str, CoordinateSpec] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)

    def declare(self, cid: str, kind: str = 'common', station: str | None = None) -> CoordinateSpec:
        spec = CoordinateSpec(cid=cid, kind=kind, station=station)
        existing = self.coordinates.get(cid)
        if existing is not None and existing != spec:
            raise ModelError(f'coordinate {cid!r} already declared differently')
        self.coordinates[cid] = spec
        return spec

    def declare_station_bias(self, station: str) -> CoordinateSpec:
        return self.declare(bias_cid(station), kind='bias', station=station)

    def add_alias(self, alias: str, cid: str) -> None:
        if not isinstance(alias, str) or not alias:
            raise ModelError('alias must be a non-empty string')
        if alias == cid:
            return
        target = self.aliases.get(alias)
        if target is not None and target != cid:
            raise ModelError(f'alias {alias!r} already maps to {target!r}; cannot remap to {cid!r}')
        self.aliases[alias] = cid

    def resolve(self, ref: str, station: str | None = None) -> str:
        """Resolve one coefficient key to a canonical coordinate id."""
        if not isinstance(ref, str) or not ref:
            raise ModelError('parameter reference must be a non-empty string')
        if ref == BIAS_REF:
            if station is None:
                raise ModelError('the bias token requires an owning station')
            return bias_cid(station)
        if ref in self.aliases:
            return self.aliases[ref]
        if ref in self.coordinates:
            return ref
        if ref.startswith('bias:'):
            return ref
        # Unknown common spelling: do not silently create identity; callers may
        # choose to auto-declare derived bias coordinates only.
        raise ModelError(f'unregistered parameter reference {ref!r}')

    def snapshot(self) -> 'ParameterRegistry':
        return ParameterRegistry(
            coordinates={k: CoordinateSpec(v.cid, v.kind, v.station)
                         for k, v in self.coordinates.items()},
            aliases=dict(self.aliases))

    def sorted_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.coordinates))

    def to_dict(self) -> dict:
        return {'coordinates': [c.to_dict() for c in sorted(self.coordinates.values(),
                                                             key=lambda c: c.cid)],
                'aliases': dict(sorted(self.aliases.items()))}

    @classmethod
    def from_dict(cls, data: dict) -> 'ParameterRegistry':
        reg = cls()
        for item in data.get('coordinates', ()) or ():
            reg.declare(str(item['id']), kind=str(item.get('kind', 'common')),
                        station=item.get('station'))
        for alias, cid in (data.get('aliases') or {}).items():
            reg.add_alias(str(alias), str(cid))
        return reg
