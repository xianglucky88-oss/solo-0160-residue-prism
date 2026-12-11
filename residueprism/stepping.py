"""Priority-ordered trial steps with exact loss and safety verdicts.

Along one fixed update direction every observation residual is a rational
polynomial of the trial step length, of degree at most four.  A candidate
step is *qualifying* when

* the full-batch weighted endpoint loss is strictly below the loss at the
  current point, and
* on the whole closed interval from zero to the candidate step every safety
  channel keeps ``abs(residual) <= limit``; touching the limit is allowed.

Verdicts are computed with exact rational arithmetic and certified interval
tests, so sharding the observation batch and delivering the shards in any
order reproduces the centralized verdicts bit for bit.

The same module tracks one logical job for exactly-once confirmation: a
retransmitted confirmation, a reply from an already superseded round, or a
resumed session cannot apply an update twice.
"""

from dataclasses import dataclass
from fractions import Fraction

from .budget import Limits, require_limit
from .errors import ModelError
from .exact import MAX_DEGREE, Polynomial, rational, rational_vector, touches_limit, within_limit
from .nodes import identifier

_ZERO = Fraction(0)
_HALF = Fraction(1, 2)


def _positive(value, label):
    result = rational(value, label)
    if result <= 0:
        raise ModelError(f'{label} must be positive')
    return result


@dataclass(frozen=True, slots=True)
class Observation:
    """One observation residual along the fixed direction, in step length."""

    name: str
    channel: str
    polynomial: Polynomial
    weight: Fraction = Fraction(1)

    def __post_init__(self):
        identifier(self.name)
        identifier(self.channel)
        if not isinstance(self.polynomial, Polynomial):
            raise ModelError('observation polynomial must be a Polynomial')
        if self.polynomial.degree > MAX_DEGREE:
            raise ModelError(f'observation {self.name!r} exceeds degree {MAX_DEGREE}')
        weight = _positive(self.weight, 'observation weight')
        object.__setattr__(self, 'weight', weight)


@dataclass(frozen=True, slots=True)
class GuardChannel:
    """A safety channel and its absolute residual limit."""

    name: str
    limit: Fraction

    def __post_init__(self):
        identifier(self.name)
        limit = rational(self.limit, 'channel limit')
        if limit < 0:
            raise ModelError('channel limit must be non-negative')
        object.__setattr__(self, 'limit', limit)


@dataclass(frozen=True, slots=True)
class CandidateStep:
    """One candidate step length; lower ``priority`` values come first."""

    identity: str
    step: Fraction
    priority: int

    def __post_init__(self):
        identifier(self.identity)
        step = rational(self.step, 'candidate step')
        if step <= 0:
            raise ModelError('candidate steps must be positive')
        if type(self.priority) is not int or self.priority < 0:
            raise ModelError('candidate priority must be a non-negative integer')
        object.__setattr__(self, 'step', step)


@dataclass(frozen=True, slots=True)
class ObservationEvidence:
    """One observation's exact contribution to a candidate's verdict."""

    observation: str
    baseline: Fraction
    endpoint: Fraction
    violations: tuple[str, ...] = ()
    touched: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PartialEvidence:
    """Evidence for a disjoint subset of the observation batch."""

    identity: str
    entries: tuple[ObservationEvidence, ...]

    def __post_init__(self):
        identifier(self.identity)
        entries = tuple(self.entries)
        if not entries or not all(isinstance(entry, ObservationEvidence) for entry in entries):
            raise ModelError('partial evidence requires observation entries')
        names = tuple(entry.observation for entry in entries)
        if len(set(names)) != len(names):
            raise ModelError('partial evidence repeats an observation')
        object.__setattr__(self, 'entries', entries)


@dataclass(frozen=True, slots=True)
class CandidateVerdict:
    """Both required decisions for one candidate, plus their exact inputs."""

    identity: str
    step: Fraction
    priority: int
    baseline: Fraction
    endpoint: Fraction
    decreasing: bool
    safe: bool
    qualifies: bool
    violations: tuple[tuple[str, str], ...] = ()
    touched: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StepDecision:
    """The priority-rule outcome over the candidates that have evidence."""

    status: str
    identity: str | None = None
    verdict: CandidateVerdict | None = None


@dataclass(frozen=True, slots=True)
class Confirmation:
    """A confirmed candidate step and the point it produces when applied."""

    job: str
    round: str
    identity: str
    step: Fraction
    point: tuple[Fraction, ...]
    coordinates: tuple[str, ...] = ()

    def __post_init__(self):
        identifier(self.job)
        identifier(self.round)
        identifier(self.identity)
        step = _positive(self.step, 'confirmed step')
        try:
            point = tuple(self.point)
        except TypeError as exc:
            raise ModelError('confirmed point must be an iterable') from exc
        object.__setattr__(self, 'step', step)
        object.__setattr__(self, 'point', tuple(rational(value, 'confirmed point')
                                                for value in point))
        names = tuple(identifier(name) for name in self.coordinates)
        if names and len(names) != len(point):
            raise ModelError('confirmed coordinate names must cover the point')
        if len(set(names)) != len(names):
            raise ModelError('confirmed coordinate names must be distinct')
        object.__setattr__(self, 'coordinates', names)


class StepGuard:
    """Exact per-candidate screening over a whole observation batch."""

    def __init__(self, observations, channels=(), candidates=(), limits=None):
        observations = tuple(observations)
        channels = tuple(channels)
        candidates = tuple(candidates)
        if not observations or not all(isinstance(item, Observation) for item in observations):
            raise ModelError('a step guard requires observation declarations')
        if not all(isinstance(item, GuardChannel) for item in channels):
            raise ModelError('safety channels must be GuardChannel declarations')
        if not all(isinstance(item, CandidateStep) for item in candidates):
            raise ModelError('candidates must be CandidateStep declarations')
        names = tuple(item.name for item in observations)
        if len(set(names)) != len(names):
            raise ModelError('observation names must be distinct')
        channel_names = tuple(item.name for item in channels)
        if len(set(channel_names)) != len(channel_names):
            raise ModelError('safety channel names must be distinct')
        identities = tuple(item.identity for item in candidates)
        if len(set(identities)) != len(identities):
            raise ModelError('candidate identities must be distinct')
        priorities = tuple(item.priority for item in candidates)
        if len(set(priorities)) != len(priorities):
            raise ModelError('candidate priorities must be distinct')
        self._limits = Limits() if limits is None else limits
        if not isinstance(self._limits, Limits):
            raise ModelError('step guard limits must be Limits')
        require_limit('step screening cells',
                      len(observations) * len(candidates),
                      self._limits.max_step_cells)
        self._observations = observations
        self._channels = channels
        self._candidates = tuple(sorted(candidates, key=lambda item: item.priority))
        self._index = {item.name: item for item in observations}
        self._channel_limits = {item.name: item.limit for item in channels}
        self._by_identity = {item.identity: item for item in self._candidates}

    @property
    def limits(self):
        return self._limits

    @property
    def observations(self):
        return self._observations

    @property
    def channels(self):
        return self._channels

    @property
    def candidates(self):
        return self._candidates

    @property
    def observation_names(self):
        return tuple(item.name for item in self._observations)

    def candidate(self, identity):
        try:
            return self._by_identity[identity]
        except (KeyError, TypeError) as exc:
            raise ModelError(f'unknown candidate {identity!r}') from exc

    def _observation(self, name):
        try:
            return self._index[name]
        except (KeyError, TypeError) as exc:
            raise ModelError(f'unknown observation {name!r}') from exc

    def _contribution(self, candidate, observation):
        value = observation.polynomial
        baseline = _HALF * observation.weight * value(_ZERO) ** 2
        endpoint = _HALF * observation.weight * value(candidate.step) ** 2
        violations = ()
        touched = ()
        limit = self._channel_limits.get(observation.channel)
        if limit is not None:
            if not within_limit(value, limit, _ZERO, candidate.step):
                violations = (observation.channel,)
            elif touches_limit(value, limit, _ZERO, candidate.step):
                touched = (observation.channel,)
        return ObservationEvidence(observation.name, baseline, endpoint, violations, touched)

    def contribution(self, identity, observation):
        """The exact evidence a shard would report for one observation."""
        candidate = self.candidate(identity)
        return self._contribution(candidate, self._observation(observation))

    def partial(self, identity, observations):
        """Build one shard's evidence for a subset of the observation batch."""
        candidate = self.candidate(identity)
        try:
            names = tuple(observations)
        except TypeError as exc:
            raise ModelError('observation subset must be iterable') from exc
        if not names:
            raise ModelError('a shard must cover at least one observation')
        if len(set(names)) != len(names):
            raise ModelError('a shard must not repeat an observation')
        return PartialEvidence(identity, tuple(self._contribution(candidate, self._observation(name))
                                               for name in names))

    def merge(self, identity, partials):
        """Combine shards that partition the batch and decide the candidate."""
        candidate = self.candidate(identity)
        collected = {}
        for part in partials:
            if not isinstance(part, PartialEvidence):
                raise ModelError('evidence must be PartialEvidence records')
            if part.identity != identity:
                raise ModelError('evidence belongs to a different candidate')
            for entry in part.entries:
                if entry.observation in collected:
                    raise ModelError(f'observation {entry.observation!r} has duplicate evidence')
                expected = self._contribution(candidate, self._observation(entry.observation))
                if entry != expected:
                    raise ModelError(f'evidence for {entry.observation!r} does not match the batch')
                collected[entry.observation] = entry
        missing = tuple(name for name in self.observation_names if name not in collected)
        if missing:
            raise ModelError(f'evidence is missing observations {missing!r}')
        return self._verdict(candidate, tuple(collected[name] for name in self.observation_names))

    def _verdict(self, candidate, entries):
        baseline = sum((entry.baseline for entry in entries), _ZERO)
        endpoint = sum((entry.endpoint for entry in entries), _ZERO)
        violations = tuple(sorted((entry.observation, channel)
                                  for entry in entries for channel in entry.violations))
        touched = tuple(sorted({channel for entry in entries for channel in entry.touched}))
        safe = not violations
        decreasing = endpoint < baseline
        return CandidateVerdict(candidate.identity, candidate.step, candidate.priority,
                                baseline, endpoint, decreasing, safe,
                                decreasing and safe, violations, touched)

    def verdict(self, identity):
        """The centralized exact verdict for one candidate."""
        return self.merge(identity, (self.partial(identity, self.observation_names),))

    def verdicts(self):
        """Centralized verdicts for every candidate, highest priority first."""
        return tuple(self.verdict(item.identity) for item in self._candidates)

    def decide(self, verdicts):
        """Apply the priority rule.

        ``verdicts`` maps candidate identities to complete verdicts.  A
        higher-priority candidate without a verdict keeps the decision
        pending instead of falling through to a lower-priority candidate.
        """
        if not isinstance(verdicts, dict):
            verdicts = dict(verdicts)
        for identity in verdicts:
            if identity not in self._by_identity:
                raise ModelError(f'unknown candidate {identity!r} in verdicts')
        for candidate in self._candidates:
            verdict = verdicts.get(candidate.identity)
            if verdict is None:
                return StepDecision('pending', candidate.identity)
            if not isinstance(verdict, CandidateVerdict) or verdict.identity != candidate.identity:
                raise ModelError('verdict does not match its candidate')
            if verdict.qualifies:
                return StepDecision('confirmed', candidate.identity, verdict)
        return StepDecision('retained')


class StepSession:
    """One logical calibration job with exactly-once confirmation."""

    def __init__(self, job):
        self._job = identifier(job)
        self._round = None
        self._point = ()
        self._direction = ()
        self._coordinates = ()
        self._guard = None
        self._contributions = {}
        self._confirmation = None
        self._applied = False
        self._retained = False

    @property
    def job(self):
        return self._job

    @property
    def round(self):
        return self._round

    @property
    def point(self):
        return self._point

    @property
    def confirmation(self):
        return self._confirmation

    @property
    def applied(self):
        return self._applied

    def open_round(self, round_id, point, direction, guard, coordinates=None):
        """Start a new round; evidence and confirmations for older rounds die.

        ``coordinates`` names the entries of ``point`` so a confirmation
        carries an unambiguous parameter identity across endpoints.
        """
        round_id = identifier(round_id)
        if not isinstance(guard, StepGuard):
            raise ModelError('a round requires a StepGuard')
        if self._round is not None and round_id == self._round:
            raise ModelError('round identifiers must change between rounds')
        try:
            point_names = tuple(point)
            direction_names = tuple(direction)
        except TypeError as exc:
            raise ModelError('round point and direction must be iterables') from exc
        point = rational_vector(point_names, len(point_names), 'start point')
        direction = rational_vector(direction_names, len(point), 'update direction')
        names = () if coordinates is None else tuple(coordinates)
        names = tuple(identifier(name) for name in names)
        if names and len(names) != len(point):
            raise ModelError('coordinate names must cover the start point')
        if len(set(names)) != len(names):
            raise ModelError('coordinate names must be distinct')
        self._round = round_id
        self._point = point
        self._direction = direction
        self._coordinates = names
        self._guard = guard
        self._contributions = {}
        self._confirmation = None
        self._applied = False
        self._retained = False

    def _verdicts(self):
        verdicts = {}
        names = self._guard.observation_names
        for identity, entries in self._contributions.items():
            if len(entries) == len(names) and all(name in entries for name in names):
                verdicts[identity] = self._guard.merge(
                    identity, (PartialEvidence(identity, tuple(entries[name] for name in names)),))
        return verdicts

    def record(self, identity, evidence, *, round_id=None):
        """Ingest one shard's evidence and return the resulting round status.

        Statuses are ``stale`` (reply from another round), ``duplicate``
        (evidence for the already confirmed candidate), ``settled`` (the
        round has a confirmation for another candidate), ``retained`` (every
        candidate was judged and none qualifies), ``pending``, or
        ``confirmed``.  Confirming records the update; :meth:`apply` performs
        it exactly once.
        """
        if self._round is None:
            raise ModelError('no round is open')
        if not isinstance(evidence, PartialEvidence):
            raise ModelError('evidence must be a PartialEvidence record')
        routed = self._round if round_id is None else identifier(round_id)
        if routed != self._round:
            return 'stale'
        if evidence.identity != identity:
            raise ModelError('evidence belongs to a different candidate')
        self._guard.candidate(identity)
        if self._confirmation is not None:
            return 'duplicate' if self._confirmation.identity == identity else 'settled'
        if self._retained:
            return 'retained'
        store = self._contributions.setdefault(identity, {})
        for entry in evidence.entries:
            expected = self._guard.contribution(identity, entry.observation)
            if entry != expected:
                raise ModelError(f'evidence for {entry.observation!r} does not match the batch')
            previous = store.get(entry.observation)
            if previous is None:
                store[entry.observation] = entry
            elif previous != entry:
                raise ModelError('conflicting evidence for one observation')
            # else: retransmitted shard, already accounted for
        decision = self._guard.decide(self._verdicts())
        if decision.status == 'confirmed':
            candidate = self._guard.candidate(decision.identity)
            target = tuple(value + candidate.step * delta
                           for value, delta in zip(self._point, self._direction, strict=True))
            self._confirmation = Confirmation(self._job, self._round, candidate.identity,
                                              candidate.step, target, self._coordinates)
            return 'confirmed'
        if decision.status == 'retained':
            self._retained = True
            return 'retained'
        return 'pending'

    def apply(self, confirmation):
        """Apply a confirmation at most once; stale rounds and replays do nothing."""
        if not isinstance(confirmation, Confirmation):
            raise ModelError('apply requires a Confirmation record')
        if confirmation.job != self._job:
            raise ModelError('confirmation belongs to a different job')
        if self._round is None or confirmation.round != self._round:
            return False
        if self._confirmation is None or confirmation.identity != self._confirmation.identity:
            raise ModelError('no matching confirmation was issued for this round')
        if (confirmation.step, confirmation.point, confirmation.coordinates) != (
                self._confirmation.step, self._confirmation.point, self._confirmation.coordinates):
            raise ModelError('confirmation does not match the issued update')
        if self._coordinates and confirmation.coordinates != self._coordinates:
            raise ModelError('confirmation coordinate identity differs from this endpoint')
        if self._applied:
            return False
        self._point = self._confirmation.point
        self._applied = True
        return True

    def snapshot(self):
        """A JSON-friendly image that a different endpoint can resume from."""
        return {
            'job': self._job,
            'round': self._round,
            'point': [str(value) for value in self._point],
            'direction': [str(value) for value in self._direction],
            'applied': self._applied,
            'retained': self._retained,
            'confirmation': None if self._confirmation is None else {
                'job': self._confirmation.job,
                'round': self._confirmation.round,
                'identity': self._confirmation.identity,
                'step': str(self._confirmation.step),
                'point': [str(value) for value in self._confirmation.point],
                'coordinates': list(self._confirmation.coordinates),
            },
            'coordinates': list(self._coordinates),
            'guard': self._guard_to_data() if self._guard is not None else None,
            'evidence': {
                identity: {
                    name: {
                        'baseline': str(entry.baseline),
                        'endpoint': str(entry.endpoint),
                        'violations': list(entry.violations),
                        'touched': list(entry.touched),
                    }
                    for name, entry in entries.items()
                }
                for identity, entries in self._contributions.items()
            },
        }

    def _guard_to_data(self):
        return {
            'observations': [
                {'name': item.name, 'channel': item.channel, 'weight': str(item.weight),
                 'coefficients': [str(value) for value in item.polynomial.coefficients]}
                for item in self._guard.observations
            ],
            'channels': [{'name': item.name, 'limit': str(item.limit)}
                         for item in self._guard.channels],
            'candidates': [{'identity': item.identity, 'step': str(item.step),
                            'priority': item.priority}
                           for item in self._guard.candidates],
        }

    @classmethod
    def resume(cls, snapshot, guard=None):
        """Rebuild a session image; replays remain exactly-once after resuming.

        ``snapshot`` is the mapping produced by :meth:`snapshot` (for example
        after a JSON round trip).  The guard declaration may be supplied by
        the resuming endpoint instead of travelling inside the snapshot.
        A confirmation that the issuing endpoint already applied is mirrored
        locally, so a retransmission of the original reply cannot apply the
        update a second time.
        """
        if not isinstance(snapshot, dict):
            raise ModelError('resume requires a snapshot mapping')
        session = cls(snapshot.get('job'))
        round_id = snapshot.get('round')
        guard_data = snapshot.get('guard')
        if round_id is not None:
            if guard is None:
                if not isinstance(guard_data, dict):
                    raise ModelError('snapshot is missing its guard')
                guard = cls._guard_from_data(guard_data)
            elif not isinstance(guard, StepGuard):
                raise ModelError('resume guard must be a StepGuard')
            try:
                direction = tuple(snapshot.get('direction', ()))
                point = tuple(snapshot.get('point', ()))
            except TypeError as exc:
                raise ModelError('snapshot point and direction must be iterables') from exc
            session.open_round(round_id, point, direction, guard,
                               snapshot.get('coordinates') or None)
            session._contributions = {}
            for identity, entries in snapshot.get('evidence', {}).items():
                if identity not in {item.identity for item in guard.candidates}:
                    raise ModelError(f'snapshot names unknown candidate {identity!r}')
                store = {}
                for name, data in entries.items():
                    entry = ObservationEvidence(
                        name,
                        rational(data['baseline'], 'baseline'),
                        rational(data['endpoint'], 'endpoint'),
                        tuple(data.get('violations', ())),
                        tuple(data.get('touched', ())),
                    )
                    expected = guard.contribution(identity, entry.observation)
                    if entry != expected:
                        raise ModelError(f'snapshot evidence for {name!r} does not match the batch')
                    store[name] = entry
                session._contributions[identity] = store
            raw = snapshot.get('confirmation')
            if raw is not None:
                session._confirmation = Confirmation(
                    raw['job'], raw['round'], raw['identity'],
                    rational(raw['step'], 'confirmed step'),
                    rational_vector(raw['point'], len(point), 'confirmed point'),
                    tuple(raw.get('coordinates', ())))
            session._applied = bool(snapshot.get('applied', False))
            if session._applied and session._confirmation is not None:
                session._point = session._confirmation.point
            session._retained = bool(snapshot.get('retained', False))
        return session

    @staticmethod
    def _guard_from_data(data):
        observations = tuple(
            Observation(item['name'], item['channel'],
                        Polynomial(tuple(rational(value, 'coefficient')
                                         for value in item['coefficients'])),
                        rational(item.get('weight', 1), 'observation weight'))
            for item in data.get('observations', ()))
        channels = tuple(GuardChannel(item['name'], rational(item['limit'], 'channel limit'))
                         for item in data.get('channels', ()))
        candidates = tuple(CandidateStep(item['identity'], rational(item['step'], 'candidate step'),
                                         item['priority'])
                           for item in data.get('candidates', ()))
        return StepGuard(observations, channels, candidates)
