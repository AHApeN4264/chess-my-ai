from pathlib import Path
import subprocess
import sys


RUNNER = Path(__file__).resolve().parents[1] / 'tools' / 'run_tests.py'


def run_suite(tmp_path, source):
    (tmp_path / 'test_sample.py').write_text(source, encoding='utf-8')
    return subprocess.run([sys.executable, str(RUNNER), '--quiet', '--suite', str(tmp_path)],
                          capture_output=True, text=True, timeout=30)


def test_mixed_suite(tmp_path):
    run = run_suite(tmp_path, '''
import unittest
import pytest
class Tests(unittest.TestCase):
    def test_ok(self): pass
@pytest.mark.skip(reason='intentional')
def test_skip(): pass
def test_assertion(): assert False
def test_exception(): raise RuntimeError('call exception')
@pytest.fixture
def broken(): raise RuntimeError('fixture exception')
def test_setup(broken): pass
''')
    assert run.returncode == 1
    for expected in ('COLLECTED: 5', 'EXECUTED: 5', 'PASSED: 1', 'FAILED: 2',
                     'ERRORS: 1', 'SKIPPED: 1', 'RuntimeError: call exception',
                     'RuntimeError: fixture exception'):
        assert expected in run.stdout


def test_empty_suite(tmp_path):
    run = run_suite(tmp_path, '# no tests')
    assert run.returncode == 5
    assert 'COLLECTED: 0' in run.stdout


def test_collection_error(tmp_path):
    run = run_suite(tmp_path, 'import nonexistent_release_runner_dependency')
    assert run.returncode != 0
    assert 'COLLECTION ERRORS: 1' in run.stdout
    assert 'ModuleNotFoundError' in run.stdout


def test_teardown_error_replaces_call_pass_or_failure(tmp_path):
    run = run_suite(tmp_path, '''
import pytest
@pytest.fixture
def broken_teardown():
    yield
    raise RuntimeError('teardown failure')
def test_pass(broken_teardown): pass
def test_fail(broken_teardown): assert False
''')
    assert run.returncode == 1
    for line in ('EXECUTED: 2', 'PASSED: 0', 'FAILED: 0', 'ERRORS: 2'):
        assert line in run.stdout.splitlines()
    assert 'RuntimeError: teardown failure' in run.stdout
