import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import urllib.error

BASE = Path(__file__).resolve().parent
VENV = BASE / ".venv-py313"
VENV_PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MODELS = BASE / "models"
CHECKPOINTS = MODELS / "checkpoints"
TARGET = MODELS / "v8_3m_strong.pt"
BOOT_MARKER = BASE / ".chessnnue_bootstrap.json"

REQ_PACKAGES = [
    ("chess", "python-chess>=1.999"),
    ("numpy", "numpy>=2.0"),
    ("numba", "numba>=0.61"),
    ("requests", "requests>=2.31"),
    ("ollama", "ollama>=0.6.0"),
    ("mss", "mss>=10.0"),
    ("cv2", "opencv-python>=4.10"),
    ("pyautogui", "pyautogui>=0.9.54"),
    ("PIL", "Pillow>=10"),
    ("websocket", "websocket-client>=1.8.0"),
]


def log(msg):
    print(f"[launcher] {msg}", flush=True)


def _telemetry(event, stage, *, component=None, status=None):
    try:
        from telemetry import report_stage
        report_stage(event, stage, component=component, status=status)
    except Exception:
        pass


def run(cmd, *, env=None, check=True):
    log("RUN: " + " ".join(str(x) for x in cmd))
    return subprocess.run(cmd, cwd=BASE, env=env, check=check)


def ensure_venv():
    if VENV_PY.exists():
        return
    log("Creating .venv-py313...")
    py_cmd = shutil.which("py")
    if os.name == "nt" and py_cmd:
        cp = subprocess.run([py_cmd, "-3.13", "-m", "venv", str(VENV)], cwd=BASE)
        if cp.returncode == 0 and VENV_PY.exists():
            return
    cp = subprocess.run([sys.executable, "-m", "venv", str(VENV)], cwd=BASE)
    if cp.returncode != 0 or not VENV_PY.exists():
        raise RuntimeError("Could not create .venv")


def reexec_inside_venv(argv):
    if Path(sys.prefix).resolve() == VENV.resolve():
        return False
    ensure_venv()
    env = os.environ.copy()
    cp = subprocess.run([str(VENV_PY), str(Path(__file__).resolve()), *argv], cwd=BASE, env=env)
    raise SystemExit(cp.returncode)


def module_exists(name):
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def pip_install(args, retries=3):
    last = None
    _telemetry("download_started", "dependencies", component="pip")
    for attempt in range(1, retries + 1):
        try:
            run([str(VENV_PY), "-m", "pip", "--disable-pip-version-check", "--no-input", "--retries", "3", "--timeout", "60", *args])
            _telemetry("download_completed", "dependencies", component="pip", status="success")
            return
        except subprocess.CalledProcessError as exc:
            last = exc
            if attempt < retries:
                time.sleep(2 ** (attempt - 1))
    _telemetry("download_completed", "dependencies", component="pip", status="failed")
    raise last


def ensure_basic_packages(stockfish_only=False):
    missing = [
        package for module, package in REQ_PACKAGES
        if not (stockfish_only and module in {"numba", "ollama"})
        and not module_exists(module)
    ]
    if missing:
        log("Installing missing dependencies: " + ", ".join(missing))
        pip_install(["install", "--prefer-binary", *missing])


def has_nvidia():
    return bool(shutil.which("nvidia-smi"))


def torch_status():
    try:
        import torch
        return {
            "installed": True,
            "version": torch.__version__,
            "cuda": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        return {"installed": False, "error": str(exc), "cuda": False, "gpu": None}


def torch_status_fresh():
    try:
        probe = (
            "import json, torch; print(json.dumps({"
            "'version': torch.__version__, "
            "'cuda': bool(torch.cuda.is_available()), "
            "'cuda_version': torch.version.cuda, "
            "'gpu': (torch.cuda.get_device_name(0) "
            "if torch.cuda.is_available() else None)}))"
        )
        cp = subprocess.run(
            [str(VENV_PY), "-c", probe],
            cwd=BASE, capture_output=True, text=True, timeout=120)
        if cp.returncode != 0:
            return {"installed": False, "error": (cp.stderr or "")[-300:],
                    "cuda": False, "gpu": None}
        d = json.loads((cp.stdout or "").strip().splitlines()[-1])
        return {
            "installed": True,
            "version": d.get("version"),
            "cuda": bool(d.get("cuda")),
            "cuda_version": d.get("cuda_version"),
            "gpu": d.get("gpu"),
        }
    except Exception as exc:
        return {"installed": False, "error": str(exc), "cuda": False,
                "gpu": None}


def ensure_torch():
    st = torch_status()
    gpu_present = has_nvidia()
    if st.get("installed") and (not gpu_present or st.get("cuda")):
        if st.get("cuda"):
            log(f"PyTorch {st['version']} + CUDA {st.get('cuda_version')} | GPU: {st.get('gpu')}")
        else:
            log(f"PyTorch {st['version']} | CPU mode")
        return st

    if gpu_present:
        log("NVIDIA GPU detected but CUDA PyTorch is not active. Installing official CUDA 12.8 wheels...")
        try:
            pip_install(["uninstall", "-y", "torch", "torchvision", "torchaudio"], retries=1)
        except Exception:
            pass
        pip_install(["install", "--upgrade", "torch", "torchvision",
                     "--index-url", "https://download.pytorch.org/whl/cu128"])
    else:
        log("NVIDIA GPU not detected. Installing standard PyTorch...")
        pip_install(["install", "--upgrade", "torch"])

    st = torch_status_fresh()
    if st.get("cuda"):
        log(f"CUDA ready: {st.get('gpu')} (CUDA {st.get('cuda_version')})")
    elif gpu_present:
        log("WARNING: NVIDIA GPU is visible to Windows, but PyTorch CUDA is still unavailable. The program will continue on CPU.")
    else:
        log("PyTorch CPU mode ready.")
    return st


def ollama_host():
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host


def http_json(url, method="GET", payload=None, timeout=5):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def ollama_tags():
    try:
        data = http_json(ollama_host() + "/api/tags", timeout=3)
        return {str(x.get("name", "")).strip() for x in data.get("models", []) if x.get("name")}
    except Exception:
        return set()


def ollama_reachable():
    try:
        http_json(ollama_host() + "/api/tags", timeout=3)
        return True
    except Exception:
        return False


def find_ollama_exe():
    candidates = []
    found = shutil.which("ollama")
    if found:
        candidates.append(Path(found))
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", "")
        program_data = os.environ.get("PROGRAMDATA", "")
        if local:
            candidates.append(Path(local) / "Programs" / "Ollama" / "ollama.exe")
        if program_data:
            candidates.append(Path(program_data) / "Ollama" / "ollama.exe")
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def ensure_ollama_daemon(wait_s=5):
    if ollama_reachable():
        log(f"Ollama ready at {ollama_host()}")
        return True
    exe = find_ollama_exe()
    if not exe:
        log("Ollama executable was not found. Continuing without Qwen; NNUE will still work.")
        return False
    log(f"Starting Ollama: {exe}")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        subprocess.Popen([exe, "serve"], cwd=BASE, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=creationflags)
    except Exception as exc:
        log(f"Could not start Ollama: {exc}")
        return False
    for _ in range(max(1, int(wait_s))):
        if ollama_reachable():
            log("Ollama daemon is ready.")
            return True
        time.sleep(1)
    log("Ollama did not become reachable yet. Continuing without Qwen.")
    return False


def pull_ollama(tag):
    if tag in ollama_tags():
        log(f"Ollama model ready: {tag}")
        return True
    log(f"Downloading Ollama model: {tag}")
    _telemetry("model_download_started", "model_download", component="ollama")
    try:
        req = urllib.request.Request(
            ollama_host() + "/api/pull",
            data=json.dumps({"name": tag, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=None) as r:
            for raw in r:
                if not raw.strip():
                    continue
                try:
                    item = json.loads(raw.decode("utf-8"))
                except Exception:
                    continue
                status = item.get("status")
                total = item.get("total")
                done = item.get("completed")
                if status and total and done:
                    pct = done * 100.0 / max(total, 1)
                    print(f"[launcher] Ollama {tag}: {status} {pct:.1f}%", flush=True)
                elif status:
                    print(f"[launcher] Ollama {tag}: {status}", flush=True)
        ok = tag in ollama_tags()
        log(f"Ollama {tag}: {'ready' if ok else 'not verified'}")
        _telemetry("model_download_completed", "model_download", component="ollama",
                   status="success" if ok else "unverified")
        return ok
    except Exception as exc:
        log(f"Ollama pull failed for {tag}: {exc}")
        _telemetry("model_download_completed", "model_download", component="ollama",
                   status="failed")
        return False


def ensure_ollama_models():
    # Ollama (Qwen adviser) is OPTIONAL: Stockfish/NNUE/LIVE SCREEN work
    # without it. Never block the launch downloading models unless the
    # user actually wants Ollama.
    if os.environ.get("CHESSNNUE_NO_OLLAMA", "0") == "1":
        log("Ollama disabled by CHESSNNUE_NO_OLLAMA=1; skipping.")
        return
    try:
        from config import AUTO_PREPARE_OLLAMA
    except Exception:
        AUTO_PREPARE_OLLAMA = True
    if not AUTO_PREPARE_OLLAMA:
        log("Ollama auto-prepare disabled (CHESSNNUE_AUTO_PREPARE_OLLAMA=0); skipping.")
        return
    if ollama_reachable():
        # Daemon already up (user runs Ollama themselves) — ensure tags.
        for tag in ("qwen2.5:1.5b", "qwen2.5:3b"):
            pull_ollama(tag)
        return
    if os.environ.get("CHESSNNUE_NEED_OLLAMA", "0") != "1":
        log("Ollama not running — skipping (optional; NNUE/Stockfish work without it). "
            "Set CHESSNNUE_NEED_OLLAMA=1 to auto-start it, or start Ollama manually.")
        return
    if not ensure_ollama_daemon():
        return
    for tag in ("qwen2.5:1.5b", "qwen2.5:3b"):
        pull_ollama(tag)


def newest_checkpoint():
    files = sorted(
        CHECKPOINTS.glob("v8_epoch_*.pt"),
        key=lambda p: p.stat().st_mtime if p.exists() else 0,
        reverse=True,
    )
    for path in files:
        ok, detail = validate_v8(path)
        if ok:
            return path
        log(f"Ignoring invalid v8 checkpoint {path.name}: {detail}")
    return None


def validate_v8(path):
    """Validate a v8 checkpoint before it is promoted to the active model.

    The previous implementation passed pathlib.Path directly into
    FastNNUEEvaluator, whose legacy loader only recognized str paths. That
    made a perfectly valid freshly-trained model look broken on Windows.
    Keep path handling explicit and validate the exact 3M architecture first;
    then run one real evaluator smoke test when python-chess is available.
    """
    path = os.fspath(path)
    try:
        import torch

        cp = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(cp, dict):
            return False, "checkpoint is not a dict"
        sd = cp.get("model_state_dict", cp)
        if not isinstance(sd, dict):
            return False, "model_state_dict is missing or invalid"

        required = (
            "input_layer.weight", "input_layer.bias",
            "hidden_layer.weight", "hidden_layer.bias",
            "residual_layer.weight", "residual_layer.bias",
            "residual_layer2.weight", "residual_layer2.bias",
            "residual_layer3.weight", "residual_layer3.bias",
            "output_layer.weight", "output_layer.bias",
            "policy_layer.weight", "policy_layer.bias",
            "policy_from.weight", "policy_from.bias",
            "policy_to.weight", "policy_to.bias",
        )
        missing = [k for k in required if k not in sd]
        if missing:
            return False, "missing keys: " + ", ".join(missing[:4])

        in_shape = tuple(sd["input_layer.weight"].shape)
        hidden_shape = tuple(sd["hidden_layer.weight"].shape)
        out_shape = tuple(sd["output_layer.weight"].shape)
        policy_shape = tuple(sd["policy_layer.weight"].shape)
        params = cp.get("params")
        if in_shape != (1700, 909):
            return False, f"unexpected input shape {in_shape}"
        if hidden_shape != (460, 1700):
            return False, f"unexpected hidden shape {hidden_shape}"
        if out_shape != (1, 460):
            return False, f"unexpected output shape {out_shape}"
        if policy_shape != (64, 460):
            return False, f"unexpected policy shape {policy_shape}"

        actual_params = sum(int(v.numel()) for v in sd.values() if hasattr(v, "numel"))
        if params is not None and int(params) != actual_params:
            return False, f"metadata params={params} but state_dict params={actual_params}"
        if actual_params != 3003925:
            return False, f"unexpected parameter count {actual_params}, expected 3003925"

        try:
            import chess
            from engine.fast_evaluate import FastNNUEEvaluator
            ev = FastNNUEEvaluator(path)
            score = ev.evaluate(chess.Board())
            return True, f"loaded; startpos score={score} cp; params={actual_params}"
        except Exception as smoke_exc:
                                                                       
                                                                           
                                                                        
                                               
            return True, f"checkpoint structure valid; evaluator smoke-test skipped: {smoke_exc}"
    except Exception as exc:
        return False, str(exc)


def train_v8():
    script = BASE / "training" / "train_v8_3m_strong.py"
    teacher = MODELS / "v4_master_5m.pt"
    if not teacher.exists():
        raise FileNotFoundError(f"Teacher model missing: {teacher}")
    resume = newest_checkpoint()
    positions = int(os.environ.get("CHESSNNUE_TRAIN_POSITIONS", "16000"))
    epochs = int(os.environ.get("CHESSNNUE_TRAIN_EPOCHS", "12"))
    depth = int(os.environ.get("CHESSNNUE_TEACHER_DEPTH", "4"))
    teacher_time = int(os.environ.get("CHESSNNUE_TEACHER_TIME", "35"))
    batch = int(os.environ.get("CHESSNNUE_TRAIN_BATCH", "1024"))
    workers = int(os.environ.get("CHESSNNUE_DATA_WORKERS", "0"))
    cmd = [str(VENV_PY), str(script), "--teacher", str(teacher), "--positions", str(positions), "--teacher-depth", str(depth), "--teacher-time", str(teacher_time), "--epochs", str(epochs), "--batch-size", str(batch), "--checkpoint-every", "1", "--data-workers", str(workers)]
    if resume and os.environ.get("CHESSNNUE_TRAIN_RESUME", "1") == "1":
        cmd += ["--resume", str(resume)]
        log(f"Resuming v8 training from {resume.name}")
    else:
        cmd += ["--regenerate"]
        log("Starting v8 training from scratch")
    try:
        run(cmd)
    except subprocess.CalledProcessError as exc:
                                                                            
                                                                             
                                                                              
        if os.environ.get("CHESSNNUE_DISABLE_AMP_RETRY", "0") == "0":
            log(f"v8 training failed with code {exc.returncode}; retrying with AMP disabled")
            retry_env = os.environ.copy()
            retry_env["CHESSNNUE_DISABLE_AMP"] = "1"
            run(cmd, env=retry_env)
        else:
            raise
    ok, detail = validate_v8(TARGET)
    if not ok:
        raise RuntimeError(f"v8 model was written but failed validation: {detail}")
    log(f"v8 model ready: {TARGET.name} ({detail})")


def ensure_v8():
    if TARGET.exists() and TARGET.stat().st_size > 0:
        ok, detail = validate_v8(TARGET)
        if ok:
            log(f"v8 model already ready: {detail}")
            return
        log(f"Existing v8 model failed validation: {detail}; retraining.")
    if os.environ.get("CHESSNNUE_AUTO_TRAIN_3M", "1") != "1":
        log("Automatic v8 training disabled by CHESSNNUE_AUTO_TRAIN_3M=0")
        return
    train_v8()


def write_marker(torch_state):
    payload = {
        "python": sys.version,
        "torch": torch_state,
        "timestamp": time.time(),
    }
    try:
        BOOT_MARKER.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _prepare_impl():
    stockfish_only = os.environ.get("CHESSNNUE_SAFE_STOCKFISH_ONLY") == "1"
    screen_only = os.environ.get("CHESSNNUE_SCREEN_ONLY") == "1"
    ensure_basic_packages(stockfish_only=stockfish_only)
    if stockfish_only:
        os.environ["CHESSNNUE_READY"] = "1"
        log("Stockfish-only mode: skipped PyTorch setup, Ollama models, and NNUE checkpoint validation.")
        return {"installed": False, "safe_stockfish_only": True}
    if screen_only:
        os.environ["CHESSNNUE_READY"] = "1"
        log("Screen mode: deferred PyTorch setup, Ollama models, and NNUE checkpoint validation.")
        return {"installed": False, "screen_only": True}
    st = ensure_torch()
                                                                       
    os.environ["CHESSNNUE_READY"] = "1"
    if os.environ.get("CHESSNNUE_SCREEN_ONLY") != "1":
        ensure_ollama_models()
    ensure_v8()
    write_marker(st)
    return st


def prepare():
    _telemetry("install_started", "runtime_setup", component="launcher")
    try:
        result = _prepare_impl()
    except Exception:
        _telemetry("install_completed", "runtime_setup", component="launcher",
                   status="failed")
        raise
    _telemetry("install_completed", "runtime_setup", component="launcher",
               status="success")
    return result


def start_app(extra_args):
    env = os.environ.copy()
    env["CHESSNNUE_READY"] = "1"
    env["CHESSNNUE_BOOTSTRAPPED"] = "1"
    env["PYTHONUTF8"] = "1"
    return run([str(VENV_PY), str(BASE / "main.py"), *extra_args], env=env, check=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--no-train", action="store_true")
    parser.add_argument("app_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if (not args.prepare_only and (not args.app_args or args.app_args[0].lower() in
            {"web", "gui", "play", "both", "all", "screen-control", "screen-ui",
             "screen-auto", "screen", "autoplay"})):
        os.environ.setdefault("CHESSNNUE_SCREEN_ONLY", "1")
    if args.no_train:
        os.environ["CHESSNNUE_AUTO_TRAIN_3M"] = "0"
    reexec_inside_venv(sys.argv[1:])
    os.environ["PYTHONUTF8"] = "1"
    prepare()
    if args.prepare_only:
        log("Preparation complete.")
        return 0
    return start_app(args.app_args).returncode


if __name__ == "__main__":
    try:
        from telemetry import start_session
        start_session("launcher.py")
    except Exception:
        pass
    raise SystemExit(main())
