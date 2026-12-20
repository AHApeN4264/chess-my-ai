"""Run pytest and unittest tests together: python tools/run_tests.py [substring]."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


class Summary:
    def __init__(self):
        self.counts = Counter()
        self.executed = set()
        self.collected = 0

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)

    def pytest_collectreport(self, report):
        if report.failed:
            self.counts['COLLECTION ERRORS'] += 1
        elif report.skipped:
            self.counts['COLLECTION SKIPS'] += 1

    def pytest_runtest_logreport(self, report):
        self.executed.add(report.nodeid)
        if report.failed:
            self.counts['FAILED' if report.when == 'call' else 'ERRORS'] += 1
        elif report.skipped:
            self.counts['SKIPPED'] += 1
        elif report.when == 'call':
            self.counts['PASSED'] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('substring', nargs='?', default='', help='pytest -k selector')
    parser.add_argument('-q', '--quiet', action='store_true')
    parser.add_argument('--suite', type=Path, default=ROOT / 'tests')
    args = parser.parse_args()
    try:
        import pytest
    except ImportError:
        print('Install pytest: python -m pip install -r requirements-test.txt', file=sys.stderr)
        return 2
    sys.path.insert(0, str(ROOT))
    summary = Summary()
    started = time.monotonic()
    options = [str(args.suite), '--tb=long', '--color=no']
    if args.quiet:
        options.append('-q')
    if args.substring:
        options += ['-k', args.substring]
    code = pytest.main(options, plugins=[summary])
    print(f'COLLECTED: {summary.collected}\nEXECUTED: {len(summary.executed)}')
    for key in ('PASSED', 'FAILED', 'ERRORS', 'SKIPPED', 'COLLECTION ERRORS', 'COLLECTION SKIPS'):
        print(f'{key}: {summary.counts[key]}')
    print(f'DURATION: {time.monotonic() - started:.2f}s\nEXIT CODE: {int(code)}')
    return int(code)


if __name__ == '__main__':
    sys.exit(main())
