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
        self.outcomes = {}
        self.subtests = Counter()
        self.collected = 0

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)

    def pytest_collectreport(self, report):
        if report.failed:
            self.counts['COLLECTION ERRORS'] += 1
        elif report.skipped:
            self.counts['COLLECTION SKIPS'] += 1

    def pytest_runtest_logreport(self, report):
        # pytest 9 and pytest-subtests use SubtestReport with the parent nodeid.
        if type(report).__name__ == 'SubtestReport':
            self.subtests[report.outcome] += 1
            # A skipped subtest does not skip a parent that otherwise ran.
            if not report.failed:
                return
        if report.when not in {'setup', 'call', 'teardown'}:
            return
        outcome = None
        if report.failed:
            outcome = 'FAILED' if report.when == 'call' else 'ERRORS'
        elif report.skipped:
            outcome = 'SKIPPED'
        elif report.when == 'call':
            outcome = 'PASSED'
        previous = self.outcomes.setdefault(report.nodeid, None)
        priority = {None: 0, 'PASSED': 1, 'SKIPPED': 2, 'FAILED': 3, 'ERRORS': 4}
        if priority[outcome] > priority[previous]:
            self.outcomes[report.nodeid] = outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('substring', nargs='?', default='', help='pytest -k selector')
    parser.add_argument('-q', '--quiet', action='store_true')
    parser.add_argument('--continue-on-collection-errors', action='store_true')
    parser.add_argument('--junitxml', type=Path)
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
    if args.continue_on_collection_errors:
        options.append('--continue-on-collection-errors')
    if args.junitxml is not None:
        options += ['--junitxml', str(args.junitxml)]
    code = pytest.main(options, plugins=[summary])
    summary.counts.update(outcome for outcome in summary.outcomes.values() if outcome)
    print(f'COLLECTED: {summary.collected}\nEXECUTED: {len(summary.outcomes)}')
    summary.counts['INCOMPLETE'] = sum(outcome is None for outcome in summary.outcomes.values())
    for key in ('PASSED', 'FAILED', 'ERRORS', 'SKIPPED', 'INCOMPLETE', 'COLLECTION ERRORS', 'COLLECTION SKIPS'):
        print(f'{key}: {summary.counts[key]}')
    for outcome in ('passed', 'failed', 'skipped'):
        print(f'SUBTEST REPORTS {outcome.upper()}: {summary.subtests[outcome]}')
    if not code and summary.counts['COLLECTION ERRORS']:
        code = 2
    print(f'DURATION: {time.monotonic() - started:.2f}s\nEXIT CODE: {int(code)}')
    return int(code)


if __name__ == '__main__':
    sys.exit(main())
