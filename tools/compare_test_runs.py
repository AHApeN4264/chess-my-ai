"""Run base and candidate from clean archives with the same test harness.

JUnit cases absent from the baseline are UNKNOWN, never implicitly passing.
A matching failure outcome on both sides is a candidate pre-existing failure,
not proof that their underlying causes are identical.
"""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def run(ref, destination, output, key):
    archive = output / f'{key}.zip'
    with archive.open('wb') as stream:
        subprocess.run(['git', 'archive', '--format=zip', ref], cwd=ROOT, stdout=stream, check=True)
    with ZipFile(archive) as snapshot:
        snapshot.extractall(destination)
    archive.unlink()
    harness = destination / 'tools' / '_comparison_runner.py'
    shutil.copyfile(ROOT / 'tools' / 'run_tests.py', harness)
    with (output / f'{key}.log').open('w', encoding='utf-8') as log:
        command = [sys.executable, str(harness), '--quiet', '--continue-on-collection-errors',
                   '--junitxml', str(output / f'{key}.xml')]
        code = subprocess.run(command, cwd=destination, stdout=log, stderr=subprocess.STDOUT).returncode
    lines = (output / f'{key}.log').read_text(encoding='utf-8', errors='replace').splitlines()
    print(f'{key} {ref} (exit {code}):\n' + '\n'.join(lines[-14:]), flush=True)
    return code


def outcomes(xml):
    cases = {}
    if not xml.is_file():
        return cases
    priority = {'passed': 0, 'skipped': 1, 'failure': 2, 'error': 3}
    for case in ET.parse(xml).iter('testcase'):
        name = (case.get('classname', ''), case.get('name', ''))
        outcome = max((tag for tag in priority if tag == 'passed' or case.find(tag) is not None),
                      key=priority.get)
        details = case.find(outcome)
        reason = details.get('message', '') if details is not None else ''
        if name not in cases or priority[outcome] > priority[cases[name][0]]:
            cases[name] = (outcome, reason)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='chess-ci-') as temp:
        tmp = Path(temp)
        run(args.base, tmp / 'base', output, 'base')
        code = run('HEAD', tmp / 'branch', output, 'branch')
    base, branch = (outcomes(output / f'{key}.xml') for key in ('base', 'branch'))
    with (output / 'comparison.tsv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['class', 'test', 'base', 'branch', 'classification', 'base detail', 'branch detail'])
        for name in sorted(base.keys() | branch.keys()):
            before, before_reason = base.get(name, ('not observed', ''))
            after, after_reason = branch.get(name, ('not observed', ''))
            kind = 'UNKNOWN'
            if 'ASSET_REQUIRED:' in after_reason:
                kind = 'ASSET_REQUIRED'
            elif after in ('failure', 'error'):
                if before == 'passed':
                    kind = 'REGRESSION'
                elif before in ('failure', 'error'):
                    kind = 'PRE_EXISTING' if before_reason == after_reason else 'UNKNOWN'
            elif after == 'passed':
                kind = 'PASSED'
            writer.writerow([*name, before, after, kind, before_reason, after_reason])
    return code


if __name__ == '__main__':
    sys.exit(main())
