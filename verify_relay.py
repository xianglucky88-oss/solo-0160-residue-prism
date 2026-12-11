#!/usr/bin/env python3
"""Single verification entry for the relay calibration release deliverable.

Runs (1) the deterministic acceptance drill against an independent centralized
weighted least squares reference and (2) the stdlib unittest suite under
``tests/``.  Exit code is non-zero if anything fails.

Usage:  python3 -B verify_relay.py
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from residueprism.relay.acceptance import run_acceptance  # noqa: E402


def main() -> int:
    print('== relay acceptance drill ==', flush=True)
    summary = run_acceptance(verbose=True)
    if not summary['ok'] or summary['max_abs_error'] > 1e-9:
        print('ACCEPTANCE DRILL FAILED', file=sys.stderr)
        return 1

    print('\n== unittest suite ==', flush=True)
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=os.path.join(HERE, 'tests'),
                           pattern='test_*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
