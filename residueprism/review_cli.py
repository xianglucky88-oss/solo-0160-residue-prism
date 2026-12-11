"""Command line entry point for the revision review protocol.

Examples
--------
    python -B -m residueprism review_cli demo
    python -B -m residueprism review_cli run job.json report.json
    python -B -m residueprism review_cli duty duty-request.json duty-report.json
    python -B -m residueprism review_cli station station-request.json station-report.json

Request/response documents are JSON with the schema documented in
``REVIEW_PROTOCOL.md``.  ``-`` as an input path reads standard input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .review_demo import demo_report
from .review_service import run_heldout_station, run_job_safe, review_duty


def _load_json(path):
    if path == '-':
        return json.load(sys.stdin)
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _emit(report, out_path):
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if out_path:
        Path(out_path).write_text(text + '\n', encoding='utf-8')
    else:
        sys.stdout.write(text + '\n')
    return report


def _duty_from_document(data):
    if isinstance(data, dict) and 'release' in data:
        return review_duty(
            data['release'],
            data.get('revision_shards', ()) or (),
            expected_stations=data.get('expected_stations'),
            expected_shard_ids=data.get('expected_shard_ids'),
            gradient_tol=float(data.get('gradient_tol', 1e-8)),
            curvature_rel_tol=float(data.get('curvature_rel_tol', 1e-10)),
        ).to_dict()
    # The document itself is a release bundle; shards may sit beside it under
    # known keys but the release fields are top level.
    shards = data.pop('revision_shards', ()) if isinstance(data, dict) else ()
    return review_duty(data, shards).to_dict()


def build_parser():
    parser = argparse.ArgumentParser(
        prog='python -B -m residueprism.review_cli',
        description='Calibration revision review (duty terminal and held-out station).')
    sub = parser.add_subparsers(dest='command', required=True)

    demo = sub.add_parser('demo', help='run the self-verifying deterministic demo')
    demo.add_argument('--out', default=None, help='write the JSON report to this file')

    run = sub.add_parser('run', help='run a full job request (duty + stations)')
    run.add_argument('request', help='job request JSON path (- for stdin)')
    run.add_argument('report', nargs='?', default=None, help='optional output JSON path')

    duty = sub.add_parser('duty', help='duty-terminal classification and response')
    duty.add_argument('request', help='duty request JSON path (- for stdin)')
    duty.add_argument('report', nargs='?', default=None, help='optional output JSON path')

    station = sub.add_parser('station', help='held-out-station predictions')
    station.add_argument('request', help='station request JSON path (- for stdin)')
    station.add_argument('report', nargs='?', default=None, help='optional output JSON path')

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == 'demo':
        report = demo_report()
        _emit(report, args.out)
        return 0 if report.get('checks_failed', 0) == 0 else 1

    if args.command == 'run':
        request = _load_json(args.request)
        report = run_job_safe(request)
        _emit(report, args.report)
        return 0 if report.get('ok', False) else 2

    if args.command == 'duty':
        data = _load_json(args.request)
        report = _duty_from_document(data)
        _emit(report, args.report)
        return 0

    if args.command == 'station':
        data = _load_json(args.request)
        published = data.get('published') or data.get('model')
        review = data.get('review')
        batch = data.get('batch')
        if published is None or review is None or batch is None:
            raise SystemExit('station request requires "published", "review" and "batch"')
        report = run_heldout_station(published, review, batch).to_dict()
        _emit(report, args.report)
        return 0

    parser.error(f'unknown command {args.command!r}')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
