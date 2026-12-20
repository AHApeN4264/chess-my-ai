from pathlib import Path
import shutil
import subprocess
import sys


def test_clean_config_without_model(tmp_path):
    config = Path(__file__).resolve().parents[1] / 'config.py'
    shutil.copyfile(config, tmp_path / config.name)
    run = subprocess.run([sys.executable, '-c', '''
from pathlib import Path
import sys
import config
assert 'torch' not in sys.modules
assert not Path(config.BEST_MODEL_PATH).exists()
try:
    config.resolve_default_model_path()
except FileNotFoundError as exc:
    assert 'MODEL NOT FOUND' in str(exc)
else:
    raise AssertionError('Explicit NNUE validation must fail without a model')
'''], cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert run.returncode == 0, run.stderr
