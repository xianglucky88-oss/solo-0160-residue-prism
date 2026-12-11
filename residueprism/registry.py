"""Registered samples, segments and parameters for online monitoring.

A monitor binds one compiled :class:`~residueprism.plan.Plan`.  Its inputs are
split into *readings* (per-sample observations) and *parameters* (one shared
calibration vector).  Every request stays inside the registered sample,
segment and parameter scope; nothing can be asked for an unregistered
coordinate.
"""

from dataclasses import dataclass, field

from .errors import ModelError
from .nodes import identifier
from .numbers import scalar


def _distinct(names, label):
    names = tuple(identifier(name) for name in names)
    if not names or len(set(names)) != len(names):
        raise ModelError(f'{label} must be distinct and nonempty')
    return names


@dataclass(slots=True)
class Sample:
    """One logical sample with its readings and per-slot generations."""

    name: str
    fill_slots: frozenset[int]
    readings: dict[int, float] = field(default_factory=dict)
    slot_generation: dict[int, int] = field(default_factory=dict)
    generation: int = 0

    def is_fill(self, slot):
        return slot in self.fill_slots


class MonitorRegistry:
    """Own the registered scope and the mutable reading/parameter state."""

    def __init__(self, plan, segments, *, parameter_inputs=()):
        self.plan = plan
        inputs = plan.layout.inputs
        parameter_inputs = tuple(parameter_inputs)
        if len(set(parameter_inputs)) != len(parameter_inputs):
            raise ModelError('parameter inputs must be distinct')
        for name in parameter_inputs:
            if name not in inputs:
                raise ModelError(f'unknown parameter input {name!r}')
        self.parameter_slots = tuple(inputs.index(name) for name in parameter_inputs)
        parameter_set = frozenset(self.parameter_slots)
        self.reading_slots = tuple(index for index in range(len(inputs))
                                   if index not in parameter_set)
        # Segments are an ordered partition of the plan's selected rows.
        row_positions = {name: index for index, name in enumerate(plan.layout.rows)}
        segment_rows = {}
        covered = set()
        for name, rows in segments.items():
            identifier(name)
            chosen = _distinct(rows, f'segment {name!r} rows')
            positions = []
            for row in chosen:
                if row not in row_positions:
                    raise ModelError(f'segment {name!r} references unknown row {row!r}')
                position = row_positions[row]
                if position in covered:
                    raise ModelError(f'row {row!r} belongs to more than one segment')
                covered.add(position)
                positions.append(position)
            segment_rows[name] = tuple(positions)
        if not segment_rows:
            raise ModelError('monitor needs at least one segment')
        if covered != set(range(len(plan.layout.rows))):
            raise ModelError('segments must cover every selected residual row')
        self.segment_order = tuple(segments)
        self.segment_rows = segment_rows
        self._closure = {name: self._compute_closure(rows)
                         for name, rows in segment_rows.items()}
        self.samples = {}
        self.parameters = [0.0] * len(self.parameter_slots)
        self.parameter_generation = 0

    # -- registration -------------------------------------------------------

    def register_sample(self, name, *, fill_inputs=()):
        name = identifier(name)
        if name in self.samples:
            raise ModelError(f'sample {name!r} already registered')
        slots = set()
        for input_name in tuple(identifier(value) for value in fill_inputs):
            if input_name not in self.plan.layout.inputs:
                raise ModelError(f'unknown fill input {input_name!r}')
            slot = self.plan.layout.inputs.index(input_name)
            if slot in self.parameter_slots:
                raise ModelError(f'parameter input {input_name!r} cannot be a fill slot')
            slots.add(slot)
        self.samples[name] = Sample(name, frozenset(slots))
        return name

    # -- state updates ------------------------------------------------------

    def submit_reading(self, sample_name, input_name, value):
        sample = self._sample(sample_name)
        if input_name not in self.plan.layout.inputs:
            raise ModelError(f'unknown reading input {input_name!r}')
        slot = self.plan.layout.inputs.index(input_name)
        if slot in self.parameter_slots:
            raise ModelError(f'{input_name!r} is a parameter, not a reading')
        if sample.is_fill(slot):
            raise ModelError(f'{input_name!r} is a registered fill slot and stays invalid')
        sample.readings[slot] = scalar(value, f'{sample_name}.{input_name}')
        sample.generation += 1
        sample.slot_generation[slot] = sample.generation
        return sample.generation

    def set_parameters(self, values):
        if len(values) != len(self.parameter_slots):
            raise ModelError(f'expected {len(self.parameter_slots)} parameter values')
        self.parameters = [scalar(value, f'parameter {index}')
                           for index, value in enumerate(values)]
        self.parameter_generation += 1
        return self.parameter_generation

    def invalidate_reading(self, sample_name, input_name):
        """Withdraw a reading so dependent segments miss it until resupplied."""
        sample = self._sample(sample_name)
        if input_name not in self.plan.layout.inputs:
            raise ModelError(f'unknown reading input {input_name!r}')
        slot = self.plan.layout.inputs.index(input_name)
        if slot in self.parameter_slots:
            raise ModelError(f'{input_name!r} is a parameter, not a reading')
        if slot not in sample.readings:
            raise ModelError(f'{sample_name!r} has no reading for {input_name!r}')
        del sample.readings[slot]
        sample.slot_generation[slot] = sample.slot_generation.get(slot, 0) + 1
        sample.generation += 1
        return sample.generation

    # -- access -------------------------------------------------------------

    def _sample(self, name):
        try:
            return self.samples[name]
        except KeyError:
            raise ModelError(f'unknown sample {name!r}') from None

    def require_segments(self, names):
        if names is None:
            return self.segment_order
        requested = tuple(identifier(name) for name in names)
        if len(set(requested)) != len(requested):
            raise ModelError('segment request must be distinct')
        for name in requested:
            if name not in self.segment_rows:
                raise ModelError(f'unknown segment {name!r}')
        return requested

    def closure_inputs(self, segment_name):
        """All plan input slots reachable from the segment's residual rows."""
        return self._closure[segment_name]

    def segment_reading_inputs(self, segment_name):
        parameter_set = frozenset(self.parameter_slots)
        return tuple(slot for slot in self._closure[segment_name] if slot not in parameter_set)

    def _compute_closure(self, rows):
        output_slots = {self.plan.program.output_slots[row] for row in rows}
        pending = list(output_slots)
        seen = set()
        inputs = set()
        while pending:
            slot = pending.pop()
            if slot in seen:
                continue
            seen.add(slot)
            instruction = self.plan.program.instructions[slot]
            if instruction.input_index is not None:
                inputs.add(instruction.input_index)
            else:
                pending.extend(instruction.operands)
        return tuple(sorted(inputs))

    def missing_readings(self, sample, segment_name):
        """Reading slots the segment needs but that are absent or fill padding."""
        missing = []
        for slot in self.segment_reading_inputs(segment_name):
            if sample.is_fill(slot) or slot not in sample.readings:
                missing.append(self.plan.layout.inputs[slot])
        return tuple(missing)

    def reading_basis(self, sample, segment_name):
        """Generation fingerprint of the readings this segment depends on."""
        return frozenset((slot, sample.slot_generation.get(slot, 0))
                         for slot in self.segment_reading_inputs(segment_name))

    def segment_charge(self, segment_name):
        """Logical units for one sample/segment pair, batch caliber."""
        rows = self.segment_rows[segment_name]
        structural = sum(len(self.plan.pattern[row]) for row in rows)
        return max(1, len(self._closure[segment_name]) + len(rows) + structural)

    def point(self, sample):
        """Assemble the full plan input vector for one sample."""
        point = [0.0] * len(self.plan.layout.inputs)
        for slot, value in sample.readings.items():
            point[slot] = value
        for slot, value in zip(self.parameter_slots, self.parameters, strict=True):
            point[slot] = value
        return tuple(point)
