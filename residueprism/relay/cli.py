"""Command line interface for the relay calibration release coordinator.

Examples (all JSON on stdin/files, stdlib only)::

    python3 -B -m residueprism.relay.cli selftest
    python3 -B -m residueprism.relay.cli register-registry --state ./state --file registry.json
    python3 -B -m residueprism.relay.cli register-round    --state ./state --file round.json
    python3 -B -m residueprism.relay.cli register-batch     --state ./state --file batch.json
    python3 -B -m residueprism.relay.cli receive           --state ./state --file shard.json
    python3 -B -m residueprism.relay.cli publish            --state ./state --round R1
    python3 -B -m residueprism.relay.cli query            --state ./state --batch H1 --release R1#v1
    python3 -B -m residueprism.relay.cli revoke            --state ./state --round R1 --station A
    python3 -B -m residueprism.relay.cli correct           --state ./state --file correction.json
    python3 -B -m residueprism.relay.cli versions           --state ./state --round R1
    python3 -B -m residueprism.relay.cli demo

The ``selftest`` command runs the full invariant and 1e-9 cross-check drill.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ..errors import ModelError
from .acceptance import run_acceptance
from .coordinator import Coordinator
from .model import (ComboRequest, HoldoutBatch, RoundSpec, Shard)
from .registry import ParameterRegistry
from .errors import RelayError


def _load_json(path: str) -> Any:
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def _emit(payload: Any, stream=None) -> None:
    json.dump(payload, stream or sys.stdout, ensure_ascii=False, allow_nan=False, indent=2)
    (stream or sys.stdout).write('\n')


def _coordinator(args: argparse.Namespace) -> Coordinator:
    return Coordinator(store_dir=args.state)


def _load_shards(data: Any) -> list[Shard]:
    if isinstance(data, dict) and 'observations' in data and 'shard_id' in data:
        return [Shard.from_dict(data)]
    if isinstance(data, dict) and 'shards' in data:
        return [Shard.from_dict(item) for item in data['shards']]
    if isinstance(data, list):
        return [Shard.from_dict(item) for item in data]
    raise ModelError('expected a shard object, a {"shards": [...]} bundle, or a list of shards')


def _cmd_selftest(_args: argparse.Namespace) -> int:
    summary = run_acceptance(verbose=False)
    _emit({'command': 'selftest', **summary})
    return 0 if summary['ok'] else 1


def _cmd_demo(_args: argparse.Namespace) -> int:
    from .acceptance import (ROUND, build_coordinator, build_logical_world)
    world = build_logical_world()
    coord = build_coordinator(world, 'station', seed=11)
    out_v1 = coord.publish_round(ROUND)
    assert out_v1.ok
    ans_v1 = coord.answer_batch('H1', 'R1#v1')
    coord.revoke_station(ROUND, 'A')
    out_v2 = coord.publish_round(ROUND)
    assert out_v2.ok
    ans_latest = coord.answer_batch('H1', 'latest')
    ans_v1_after = coord.answer_batch('H1', 'R1#v1')
    payload = {
        'command': 'demo',
        'round_id': ROUND,
        'publish_v1': out_v1.to_dict(),
        'training_report_v1': out_v1.release.report,
        'holdout_answers_v1': ans_v1.to_dict(),
        'revocation': {'round_id': ROUND, 'station': 'A'},
        'publish_v2_after_revoke_A': out_v2.to_dict(),
        'holdout_answers_latest_v2': ans_latest.to_dict(),
        'holdout_answers_v1_still_queryable': ans_v1_after.to_dict(),
        'versions': coord.list_versions(ROUND),
    }
    _emit(payload)
    return 0


def _cmd_register_registry(args: argparse.Namespace) -> int:
    data = _load_json(args.file)
    coord = _coordinator(args)
    coord.merge_registry(ParameterRegistry.from_dict(data))
    _emit({'ok': True, 'command': 'register-registry', 'registry': coord.registry.to_dict()})
    return 0


def _cmd_register_round(args: argparse.Namespace) -> int:
    spec = RoundSpec.from_dict(_load_json(args.file))
    coord = _coordinator(args)
    coord.register_round(spec)
    _emit({'ok': True, 'command': 'register-round', 'round': spec.to_dict()})
    return 0


def _cmd_register_batch(args: argparse.Namespace) -> int:
    batch = HoldoutBatch.from_dict(_load_json(args.file))
    coord = _coordinator(args)
    coord.register_batch(batch)
    _emit({'ok': True, 'command': 'register-batch', 'batch': batch.to_dict()})
    return 0


def _cmd_receive(args: argparse.Namespace) -> int:
    shards = _load_shards(_load_json(args.file))
    coord = _coordinator(args)
    receipts = [coord.receive(shard).seq for shard in shards]
    _emit({'ok': True, 'command': 'receive', 'received': len(shards), 'intake_seqs': receipts})
    return 0


def _cmd_publish(args: argparse.Namespace) -> int:
    combos = None
    if args.combos:
        data = _load_json(args.combos)
        if isinstance(data, dict) and 'combos' in data:
            data = data['combos']
        combos = tuple(ComboRequest.from_dict(item) for item in data)
    coord = _coordinator(args)
    outcome = coord.publish_round(args.round, combos=combos)
    _emit({'command': 'publish', **outcome.to_dict()})
    return 0 if outcome.ok else 3


def _cmd_query(args: argparse.Namespace) -> int:
    coord = _coordinator(args)
    answer = coord.answer_batch(args.batch, args.release)
    payload = {'command': 'query', **answer.to_dict()}
    if args.out:
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                                             indent=2) + '\n', encoding='utf-8')
    _emit(payload)
    # Incomplete answers are a valid protocol result (exit 0); only unknown
    # batches raise and are handled by main.
    return 0


def _cmd_versions(args: argparse.Namespace) -> int:
    coord = _coordinator(args)
    _emit({'command': 'versions', 'round_id': args.round,
           'versions': coord.list_versions(args.round)})
    return 0


def _cmd_revoke(args: argparse.Namespace) -> int:
    coord = _coordinator(args)
    control = coord.revoke_station(args.round, args.station)
    _emit({'ok': True, 'command': 'revoke', 'round_id': args.round,
           'station': args.station, 'control': control.action, 'seq': control.seq})
    return 0


def _cmd_correct(args: argparse.Namespace) -> int:
    data = _load_json(args.file)
    if isinstance(data, dict) and ('round_id' in data and 'station' in data
                                    and 'shards' in data):
        round_id = str(data['round_id'])
        station = str(data['station'])
        shards = _load_shards(data)
    elif isinstance(data, dict) and 'shard_id' in data:
        shard = Shard.from_dict(data)
        round_id, station, shards = shard.round_id, shard.station, [shard]
    else:
        raise ModelError('correction file must be {"round_id","station","shards":[...]} '
                         'or a single Shard object')
    coord = _coordinator(args)
    control = coord.correct_station(round_id, station, shards)
    _emit({'ok': True, 'command': 'correct', 'round_id': round_id, 'station': station,
           'intake_ids': list(control.intake_ids), 'seq': control.seq})
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    coord = _coordinator(args)
    _emit({
        'command': 'status',
        'state_dir': args.state,
        'rounds': list(coord.rounds),
        'batches': {bid: b.round_id for bid, b in coord.batches.items()},
        'intakes': len(coord.intakes),
        'controls': [{'round_id': r, 'station': s, 'action': c.action}
                     for (r, s), c in sorted(coord.controls.items())],
        'releases': [r.id for r in coord.releases],
    })
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python3 -B -m residueprism.relay.cli',
        description='Weighted linearized calibration release coordinator')
    parser.add_argument('--state', default=None, help='JSON state directory')
    sub = parser.add_subparsers(dest='command', required=True)

    sub.add_parser('selftest', help='run the invariant and 1e-9 cross-check drill')
    sub.add_parser('demo', help='run a built-in end-to-end demonstration')

    p_reg = sub.add_parser('register-registry', help='register parameter aliases/coordinates')
    p_reg.add_argument('--state', required=True)
    p_reg.add_argument('--file', required=True)
    p_reg.set_defaults(func=_cmd_register_registry)

    p_round = sub.add_parser('register-round', help='register an observation version manifest')
    p_round.add_argument('--state', required=True)
    p_round.add_argument('--file', required=True)
    p_round.set_defaults(func=_cmd_register_round)

    p_batch = sub.add_parser('register-batch', help='pre-register a holdout batch')
    p_batch.add_argument('--state', required=True)
    p_batch.add_argument('--file', required=True)
    p_batch.set_defaults(func=_cmd_register_batch)

    p_recv = sub.add_parser('receive', help='receive one shard or a shard bundle')
    p_recv.add_argument('--state', required=True)
    p_recv.add_argument('--file', required=True)
    p_recv.set_defaults(func=_cmd_receive)

    p_pub = sub.add_parser('publish', help='assemble and publish the round')
    p_pub.add_argument('--state', required=True)
    p_pub.add_argument('--round', required=True)
    p_pub.add_argument('--combos', default=None, help='JSON list of ComboRequest')
    p_pub.set_defaults(func=_cmd_publish)

    p_query = sub.add_parser('query', help='answer a holdout batch against a release')
    p_query.add_argument('--state', required=True)
    p_query.add_argument('--batch', required=True)
    p_query.add_argument('--release', default='latest')
    p_query.add_argument('--out', default=None)
    p_query.set_defaults(func=_cmd_query)

    p_ver = sub.add_parser('versions', help='list published versions of a round')
    p_ver.add_argument('--state', required=True)
    p_ver.add_argument('--round', required=True)
    p_ver.set_defaults(func=_cmd_versions)

    p_rev = sub.add_parser('revoke', help='revoke one station material')
    p_rev.add_argument('--state', required=True)
    p_rev.add_argument('--round', required=True)
    p_rev.add_argument('--station', required=True)
    p_rev.set_defaults(func=_cmd_revoke)

    p_corr = sub.add_parser('correct', help='replace one station material with a correction')
    p_corr.add_argument('--state', required=True)
    p_corr.add_argument('--file', required=True)
    p_corr.set_defaults(func=_cmd_correct)

    p_status = sub.add_parser('status', help='show coordinator state')
    p_status.add_argument('--state', required=True)
    p_status.set_defaults(func=_cmd_status)

    # Commands without --state on the top-level parser.
    for name in ('selftest', 'demo'):
        sp = sub.choices[name]
        sp.set_defaults(func=getattr(sys.modules[__name__], f'_cmd_{name}'))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (RelayError, ModelError, json.JSONDecodeError, KeyError, ValueError) as exc:
        _emit({'ok': False, 'error_type': type(exc).__name__, 'error': str(exc)},
              stream=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
