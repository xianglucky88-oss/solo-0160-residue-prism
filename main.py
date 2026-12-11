#!/usr/bin/env python3.11
"""Conventional root entry point for the Residue Prism review protocol.

Delegates to :mod:`residueprism.review_cli`; see ``REVIEW_PROTOCOL.md``.

Examples:
    python3.11 main.py demo
    python3.11 main.py run job.json report.json
"""

import sys

from residueprism.review_cli import main

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
