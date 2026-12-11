"""Run the public examples bundled with the library."""

from argparse import ArgumentParser
import json

from .examples import WORKFLOWS

# Task-oriented aliases for the distributed calibration release workflow.
ALIASES = {
    'release': 'release_calibration',
    'calibration_release': 'release_calibration',
    'relay': 'release_calibration',
    'relay_calibration': 'release_calibration',
}


def main():
    parser = ArgumentParser(description=__doc__)
    choices = ('all', *WORKFLOWS, *ALIASES)
    parser.add_argument('example', nargs='?', default='all', choices=choices)
    name = parser.parse_args().example
    name = ALIASES.get(name, name)
    selected = WORKFLOWS if name == 'all' else {name: WORKFLOWS[name]}
    for name, run in selected.items():
        print(json.dumps({'example': name, **run()}, allow_nan=False))


if __name__ == '__main__':
    main()
