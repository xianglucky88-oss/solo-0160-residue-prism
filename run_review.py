#!/usr/bin/env python3.11
"""Convenience file-driven entry point for the Residue Prism review protocol.

Usage:
    python3.11 run_review.py demo [--out report.json]
    python3.11 run_review.py run job.json [report.json]
    python3.11 run_review.py duty duty-request.json [duty-report.json]
    python3.11 run_review.py station station-request.json [station-report.json]
"""

import sys

from residueprism.review_cli import main

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
