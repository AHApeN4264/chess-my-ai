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


def test_device_resolution_and_safe_mode_without_torch(tmp_path):
    config = Path(__file__).resolve().parents[1] / 'config.py'
    shutil.copyfile(config, tmp_path / config.name)
    run = subprocess.run([sys.executable, '-c', '''
import os
import sys
class BlockTorch:
    def find_spec(self, name, *args):
        if name == 'torch':
            raise ModuleNotFoundError('no torch in test runtime')
sys.meta_path.insert(0, BlockTorch())
import config
assert config.set_device_mode('cpu') == {'mode': 'cpu', 'device': 'cpu'}
assert config.DEVICE == 'cpu'
os.environ['CHESSNNUE_SCREEN_ONLY'] = '1'
assert config.resolve_device('auto') == 'cpu'
try:
    config.resolve_device('cuda')
except RuntimeError as exc:
    assert 'safe mode' in str(exc)
else:
    raise AssertionError('CUDA must not silently fall back')
os.environ.pop('CHESSNNUE_SCREEN_ONLY')
os.environ.pop('CHESSNNUE_SAFE_STOCKFISH_ONLY', None)
try:
    config.set_device_mode('cuda')
except RuntimeError as exc:
    assert 'PyTorch is unavailable' in str(exc)
else:
    raise AssertionError('CUDA must not silently fall back')
assert config.DEVICE == 'cpu'
assert 'torch' not in sys.modules
'''], cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert run.returncode == 0, run.stderr
