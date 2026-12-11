"""Run the public examples bundled with the library."""

from argparse import ArgumentParser
import json
import sys

from .examples import WORKFLOWS


def _run_review_namespace(argv):
    """Dispatch ``python -m residueprism review [...]``.

    With no further arguments it runs the self-verifying demo and prints one
    JSON document.  Otherwise the remaining arguments are forwarded to the
    review protocol CLI (``demo|run|duty|station``).
    """
    if not argv:
        from .review_demo import demo_report
        print(json.dumps(demo_report(), allow_nan=False))
        return 0
    from .review_cli import main as review_main
    return review_main(argv)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'review':
        raise SystemExit(_run_review_namespace(sys.argv[2:]))

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('example', nargs='?', default='all',
                        choices=('all', *WORKFLOWS))
    name = parser.parse_args().example
    selected = WORKFLOWS if name == 'all' else {name: WORKFLOWS[name]}
    for name, run in selected.items():
        print(json.dumps({'example': name, **run()}, allow_nan=False))


if __name__ == '__main__':
    main()
