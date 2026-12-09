"""Run the public examples bundled with the library."""

from argparse import ArgumentParser
import json

from .examples import WORKFLOWS


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('example', nargs='?', default='all', choices=('all', *WORKFLOWS))
    name = parser.parse_args().example
    selected = WORKFLOWS if name == 'all' else {name: WORKFLOWS[name]}
    for name, run in selected.items():
        print(json.dumps({'example': name, **run()}, allow_nan=False))


if __name__ == '__main__':
    main()
