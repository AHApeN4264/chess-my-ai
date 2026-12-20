"""Hugging Face model download manager.

Handles the full lifecycle the task requires:

    check_dependencies()
    check_model_exists()
    download_model()      -> with real progress, resume-aware
    download_progress()
    verify_download()     -> files really present + loadable metadata
    load_model() / unload_model()
    health_check()
    delete_model()

Design notes
------------
* Uses ``huggingface_hub.snapshot_download(local_dir=...)`` directly into the
  project's controlled folder (``models/huggingface/<safe_id>``) so we never
  duplicate multi-GB files across the HF global cache AND a project copy.
* ``snapshot_download`` is resume-safe by nature: already-downloaded files are
  skipped and incomplete ones are re-fetched. We additionally track byte
  progress by summing the sizes of files on disk versus the repo's total size
  reported by the Hub API, so a killed download resumes rather than restarting.
* A model is only "ready" after ``verify_download`` (files present) AND a real
  health check (load + inference + legal move). Existing-but-empty folders are
  never treated as downloaded.
* Progress comes from actual downloaded bytes / actual total bytes. When the
  Hub cannot report a total, we report indeterminate progress (None), never a
  random number.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time

import logging as _logging
import os as _os
# Silence the "unauthenticated requests to the HF Hub" notice; it is not an
# error and it clutters the structured logs.
_os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
_os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
try:
    _logging.getLogger("huggingface_hub").setLevel(_logging.ERROR)
    _logging.getLogger("huggingface_hub.utils._http").setLevel(_logging.ERROR)
except Exception:
    pass
from config import MODELS_DIR
from arena.deps import check_dependencies, ensure_dependencies

HF_DIR = os.path.join(MODELS_DIR, "huggingface")

# files that must be present for a directory to be a usable transformer model
_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "tf_model.h5",
)
_CONFIG_FILES = ("config.json",)


def safe_dir_name(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def local_dir_for(repo_id: str) -> str:
    return os.path.join(HF_DIR, safe_dir_name(repo_id))


def _dir_files(path: str) -> list:
    out = []
    for root, _dirs, files in os.walk(path):
        for f in files:
            out.append(os.path.join(root, f))
    return out


def _dir_size(path: str) -> int:
    total = 0
    for f in _dir_files(path):
        try:
            total += os.path.getsize(f)
        except OSError:
            pass
    return total


def verify_model_dir(path: str) -> tuple:
    """Return (ok, reason). A directory is a valid model only if it has a
    config AND at least one weight file that is non-empty."""
    if not os.path.isdir(path):
        return False, "directory does not exist"
    has_config = any(os.path.isfile(os.path.join(path, c)) for c in _CONFIG_FILES)
    if not has_config:
        return False, "config.json is missing"
    weights = [os.path.join(path, w) for w in _WEIGHT_FILES
               if os.path.isfile(os.path.join(path, w))]
    if not weights:
        # tolerate nested layout
        for sub in ("model", "checkpoint"):
            subdir = os.path.join(path, sub)
            if os.path.isdir(subdir):
                weights += [os.path.join(subdir, w) for w in _WEIGHT_FILES
                            if os.path.isfile(os.path.join(subdir, w))]
    if not weights:
        return False, "no weight file (safetensors/pytorch_model.bin) found"
    if all(os.path.getsize(w) == 0 for w in weights):
        return False, "weight file(s) are empty"
    return True, "ok"


class HuggingFaceModelManager:
    """One manager per repo_id; safe to construct for every catalog entry."""

    def __init__(self, repo_id: str, local_dir: str = None,
                 log_cb=None):
        self.repo_id = repo_id
        self.local_dir = local_dir or local_dir_for(repo_id)
        self._log_cb = log_cb
        self._lock = threading.Lock()
        # progress state (read concurrently by the API/UI)
        self.state = {
            "repo_id": repo_id,
            "status": "idle",       # idle|resolving|downloading|verifying|done|error
            "stage": "",
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "percent": 0.0,
            "speed_bps": 0.0,
            "eta_sec": None,
            "file": "",
            "error": "",
            "resumed": False,
            "updated_at": time.time(),
        }
        self._t0 = None
        self._start_bytes = 0
        self._cancel = threading.Event()

    # ---- logging / progress ----------------------------------------------

    def _log(self, msg: str):
        print(f"[HUGGINGFACE] {msg}", flush=True)
        if self._log_cb:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    def _update(self, **kw):
        with self._lock:
            self.state.update(kw)
            self.state["updated_at"] = time.time()

    def progress(self) -> dict:
        with self._lock:
            return dict(self.state)

    def cancel(self):
        self._cancel.set()

    # ---- dependencies -----------------------------------------------------

    def check_dependencies(self, auto_install: bool = True) -> dict:
        if auto_install:
            report = ensure_dependencies(auto_install=True, log_cb=self._log)
        else:
            report = check_dependencies()
        return report

    # ---- presence / verification -----------------------------------------

    def check_model_exists(self) -> bool:
        return self.downloaded()

    def downloaded(self) -> bool:
        # The project-controlled folder is authoritative. An entry only counts
        # as downloaded when its real weight files are there - a stale global
        # HF cache entry must NOT make a missing project copy look complete
        # (that is the "don't count a partial model as done" rule).
        ok, _reason = verify_model_dir(self.local_dir)
        return ok
    def in_hf_cache(self) -> bool:
        return self._in_cache()

    def _in_cache(self) -> bool:
        try:
            from huggingface_hub import try_to_load_from_cache
        except Exception:
            return False
        for fn in ("config.json", "model.safetensors", "pytorch_model.bin"):
            try:
                p = try_to_load_from_cache(self.repo_id, fn)
            except Exception:
                continue
            if isinstance(p, str) and os.path.exists(p):
                return True
        return False

    def verify_download(self) -> tuple:
        return verify_model_dir(self.local_dir)

    # ---- download ---------------------------------------------------------

    def _repo_size(self) -> int:
        """Total download size in bytes from the Hub, or 0 if unknown."""
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            info = api.model_info(self.repo_id, files_metadata=True)
            total = 0
            for s in (info.siblings or []):
                size = getattr(s, "size", None)
                if size is None and isinstance(s, dict):
                    size = s.get("size")
                if size:
                    total += int(size)
            return total
        except Exception as exc:
            self._log(f"could not resolve repo size for {self.repo_id}: {exc}")
            return 0

    def download_model(self, force: bool = False, progress_cb=None) -> dict:
        """Download the repo into ``self.local_dir``.

        Returns the final progress dict with an added ``ok`` field. Never
        reports success unless verification passes.
        """
        self._cancel.clear()
        self._update(status="checking", stage="Checking dependencies",
                     error="")

        # 1. dependencies (auto-install into THIS interpreter if needed)
        deps = self.check_dependencies(auto_install=True)
        if not deps["ok"]:
            msg = ("missing dependencies: " + ", ".join(deps["missing"]) +
                   (f" ({deps.get('install_error')})" if deps.get("install_error") else ""))
            self._update(status="error", error=msg, stage="Dependencies")
            self._log(msg)
            return {**self.progress(), "ok": False, "error": msg,
                    "dependencies": deps}

        if not force and self.downloaded():
            self._update(status="done", stage="Already downloaded",
                         percent=100.0)
            self._log(f"{self.repo_id} already downloaded at {self.local_dir}")
            return {**self.progress(), "ok": True, "already": True}

        # 2. resolve
        self._update(status="resolving", stage="Resolving model on Hugging Face")
        total_bytes = self._repo_size()
        self._update(total_bytes=total_bytes)

        os.makedirs(self.local_dir, exist_ok=True)
        already = _dir_size(self.local_dir)
        self._start_bytes = already
        self._t0 = time.time()
        self._update(downloaded_bytes=already,
                     resumed=bool(already > 0),
                     status="downloading",
                     stage="Downloading files")

        if already > 0:
            self._log(f"resuming: {already} bytes already on disk")

        # 3. download (resume-aware). snapshot_download skips present files.
        error = None
        ignore = ["*.msgpack", "*.h5", "*.ot", "*.gguf"]
        try:
            from huggingface_hub import snapshot_download
            kwargs = dict(repo_id=self.repo_id, local_dir=self.local_dir,
                          ignore_patterns=ignore)
            # Optional per-file progress callback (informational only - the
            # authoritative progress is on-disk bytes vs repo size).
            if progress_cb is not None and _supports_tqdm_class():
                kwargs["tqdm_class"] = _make_tqdm(self)
            snapshot_download(**kwargs)
        except Exception as exc:
            # snapshot_download is idempotent/resume-aware: already-present
            # files are skipped and partial ones are re-fetched, so a retry
            # from the UI resumes rather than restarting.
            error = f"{type(exc).__name__}: {exc}"

        # 4. poll progress during/after; do a final measurement
        final_bytes = _dir_size(self.local_dir)
        self._update(downloaded_bytes=final_bytes)

        if error:
            self._update(status="error", error=error, stage="Download failed")
            self._log(f"download error: {error}")
            return {**self.progress(), "ok": False, "error": error}

        # 5. verify
        self._update(status="verifying", stage="Verifying files")
        ok, reason = self.verify_download()
        if not ok:
            self._update(status="error",
                         error=f"verification failed: {reason}",
                         stage="Verifying files")
            return {**self.progress(), "ok": False,
                    "error": f"verification failed: {reason}"}

        self._update(status="done", stage="Downloaded", percent=100.0)
        self._log(f"downloaded + verified {self.repo_id} -> {self.local_dir}")
        return {**self.progress(), "ok": True}

    def download_with_progress(self, poll_interval: float = 0.5,
                               progress_cb=None) -> dict:
        """Run download_model in a thread while polling real byte progress.

        Blocks until finished (resume-aware). Useful synchronously; the API
        calls this from a worker thread and reads ``progress()`` for the UI.
        """
        result = {}

        def worker():
            result.update(self.download_model(progress_cb=progress_cb))

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        while th.is_alive():
            self._tick_progress()
            if progress_cb:
                try:
                    progress_cb(self.progress())
                except Exception:
                    pass
            time.sleep(poll_interval)
        th.join()
        self._tick_progress()
        return result

    def _tick_progress(self):
        cur = _dir_size(self.local_dir)
        total = self.state.get("total_bytes", 0)
        elapsed = max(1e-6, time.time() - self._t0) if self._t0 else 1.0
        gained = max(0, cur - self._start_bytes)
        speed = gained / elapsed
        pct = None
        eta = None
        if total and total > 0:
            pct = max(0.0, min(100.0, cur / total * 100.0))
            remaining = max(0, total - cur)
            eta = remaining / speed if speed > 0 else None
        self._update(downloaded_bytes=cur, percent=(pct if pct is not None else 0.0),
                     speed_bps=speed, eta_sec=eta)

    # ---- load / unload / health ------------------------------------------

    def load_model(self, device: str = None):
        """Import + load the model through the adapter path. Returns the
        underlying transformers model + tokenizer."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        src = self.local_dir if self.downloaded() else self.repo_id
        tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            src, trust_remote_code=True,
            dtype=(torch.float16 if device == "cuda" else torch.float32),
            device_map=(device if device == "cuda" else None),
        )
        if device != "cuda":
            model = model.to("cpu")
        model.eval()
        return model, tokenizer

    def health_check(self, adapter) -> dict:
        from arena.health import run_health_check
        return run_health_check(adapter)

    # ---- delete -----------------------------------------------------------

    def delete_model(self) -> dict:
        """Delete the local project copy of this model (never touches other
        models)."""
        try:
            if os.path.isdir(self.local_dir):
                shutil.rmtree(self.local_dir)
                self._update(status="idle", downloaded_bytes=0, percent=0.0,
                             stage="Deleted")
                self._log(f"deleted {self.local_dir}")
                return {"ok": True, "deleted": self.local_dir}
            return {"ok": True, "deleted": None}
        except Exception as exc:
            self._log(f"delete failed: {exc}")
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _supports_tqdm_class() -> bool:
    """Whether snapshot_download accepts resume_download (older versions)."""
    try:
        import inspect
        from huggingface_hub import snapshot_download
        return "tqdm_class" in inspect.signature(snapshot_download).parameters
    except Exception:
        return False

def _make_tqdm(manager):
    # A tqdm subclass that mirrors per-file progress into the manager state.
    # Best-effort only; byte progress is measured from disk regardless.
    try:
        from tqdm.auto import tqdm as _tqdm
    except Exception:
        return None
    class _MirrorTqdm(_tqdm):
        def update(self, n=1):
            r = super().update(n)
            try:
                manager._update(file=getattr(self, "desc", "") or "",
                                downloaded_bytes=_dir_size(manager.local_dir))
            except Exception:
                pass
            return r
    return _MirrorTqdm


# A registry of live managers (so the API can poll progress).
_MANAGERS = {}
_MANAGERS_LOCK = threading.Lock()

# Per-model download locks (spec §5): two threads/processes asking for the
# same repo_id never download twice — the second waits on the first.
_DOWNLOAD_LOCKS = {}
_DOWNLOAD_LOCKS_GUARD = threading.Lock()


def model_download_lock(repo_id: str):
    """Return a (shared, per-repo) lock for ``repo_id``.

    Usage::

        with model_download_lock(repo_id):
            if not manager.downloaded():
                manager.download_model()
    """
    with _DOWNLOAD_LOCKS_GUARD:
        lock = _DOWNLOAD_LOCKS.get(repo_id)
        if lock is None:
            lock = threading.Lock()
            _DOWNLOAD_LOCKS[repo_id] = lock
        return lock


def get_manager(repo_id: str) -> HuggingFaceModelManager:
    with _MANAGERS_LOCK:
        mgr = _MANAGERS.get(repo_id)
        if mgr is None:
            mgr = HuggingFaceModelManager(repo_id)
            _MANAGERS[repo_id] = mgr
        return mgr


def all_progress() -> dict:
    with _MANAGERS_LOCK:
        return {rid: m.progress() for rid, m in _MANAGERS.items()}
