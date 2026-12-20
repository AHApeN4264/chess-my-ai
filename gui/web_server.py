import os
import sys
import json
import glob
import socket
import uuid
import webbrowser
import threading
import queue
from socketserver import ThreadingMixIn
from concurrent.futures import ThreadPoolExecutor
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import time
import chess
from config import BEST_MODEL_PATH, CURRENT_MODEL_PATH, MODELS_DIR, CHECKPOINT_DIR, resolve_device, get_device_mode, set_device_mode, MAX_PARALLEL_GAMES
SAFE_STOCKFISH_ONLY = os.environ.get("CHESSNNUE_SAFE_STOCKFISH_ONLY") == "1"
SCREEN_ONLY = os.environ.get("CHESSNNUE_SCREEN_ONLY") == "1"
UCIEngine = None
FastNNUEEvaluator = None
from engine.search import SearchLimits
from engine.stats_tracker import stats_tracker
from engine.experience_memory import experience_memory
from evaluation_system import init_registry, get_models as get_evaluation_models, leaderboard as get_evaluation_leaderboard, get_benchmarks as get_evaluation_benchmarks, model_detail as get_evaluation_model_detail, get_ratings as get_evaluation_ratings, run_position_benchmark, run_model_match, BenchmarkConfig

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")

_selfplay_running = False
_selfplay_lock = threading.Lock()
_evaluation_jobs = {}
_evaluation_lock = threading.Lock()
# Web training jobs (§88-96): {job_id: {spec, status, thread info...}}.
# Heavy lifting in training/web_training.py (pure, unit-tested) and
# training/train_scale.py --job-id (progress/control files).
_training_jobs = {}
_training_lock = threading.Lock()
from engine.model_profiles import is_cautious_model, resolve_hash_mb, resolve_search_limits, is_v8_model, is_deep_model_path

STOCKFISH_MODEL_ID = "stockfish:bundled"
_WEB_ADAPTER_LOCKS = {}
_WEB_ADAPTER_LOCKS_LOCK = threading.Lock()
_NNUE_DEVICE_TRANSITION_LOCK = threading.RLock()
_NNUE_DEVICE_TRANSITION = threading.Event()
_NNUE_DEVICE_TRANSITION_PHASE = None
_NNUE_DEVICE_TRANSITION_TIMEOUT_S = 10.0


def is_stockfish_identifier(model_identifier):
    return isinstance(model_identifier, str) and model_identifier.startswith("stockfish:")


def search_budget_for_depth(depth, base_ms, max_ms=8000):
    """Бюджет/ms для depth_scaled ходов.

    Было ((depth/10)^2): глубина 20 давала x4, 30 — x9, 45+ — до 60 с
    на ход. Теперь мягкий рост x(min(3, (depth/10)^1.35)) с абсолютным
    потолком 12 с: оппонент тратит разумное время на любом слайдере.
    """
    try:
        requested_depth = max(1, min(50, int(depth)))
    except (TypeError, ValueError):
        requested_depth = 10
    try:
        base_budget = max(1, min(30000, int(base_ms)))
    except (TypeError, ValueError):
        base_budget = 2500
    try:
        maximum = max(base_budget, min(12000, max(8000, int(max_ms))))
    except (TypeError, ValueError):
        maximum = max(base_budget, 8000)
    factor = min(3.0, (requested_depth / 10.0) ** 1.35)
    scaled = int(round(base_budget * factor))
    return min(maximum, max(base_budget, scaled))


def stockfish_binary():
    try:
        from arena.adapters.stockfish_adapter import find_stockfish
        return find_stockfish()
    except Exception:
        return ""


def _load_nnue_runtime():
    global UCIEngine, FastNNUEEvaluator
    if SAFE_STOCKFISH_ONLY:
        return None, None
    if UCIEngine is None:
        from engine.uci import UCIEngine as uci_engine
        UCIEngine = uci_engine
    if FastNNUEEvaluator is None:
        from engine.fast_evaluate import FastNNUEEvaluator as evaluator_type
        FastNNUEEvaluator = evaluator_type
    return UCIEngine, FastNNUEEvaluator


def _create_nnue_engine(*args, **kwargs):
    engine_type, _ = _load_nnue_runtime()
    if engine_type is None:
        raise RuntimeError("NNUE is unavailable in Stockfish-only mode")
    return engine_type(*args, **kwargs)


def is_nnue_engine(engine):
    return UCIEngine is not None and isinstance(engine, UCIEngine)


def model_identifier_for_display(model_path):
    if is_llm_identifier(model_path) or is_stockfish_identifier(model_path):
        return model_path
    return os.path.relpath(model_path, BASE_DIR).replace("\\", "/")
                                                                           
                                                                      
                                                                        
                                                                        
                                                             
                                                                         
                                   


class EnginePool:
    NOT_LOADED = "NOT_LOADED"
    LOADING = "LOADING"
    READY = "READY"
    ACTIVE = "ACTIVE"
    UNLOADING = "UNLOADING"
    FAILED = "FAILED"

    def __init__(self, max_loaded=2):
        self._lock = threading.Lock()
        self._max_loaded = max(1, int(max_loaded or 2))
        self._states = {}
        self._loading = {}
        self._refs = {}
        self._used_at = {}
        self._gen = 0
        self._engines = {}
        self._evaluators = {}

    def _pool_key(self, resolved):
        try:
            norm = os.path.normpath(resolved)
        except Exception:
            return os.path.normpath(str(resolved))
        try:
            rel = os.path.relpath(norm, BASE_DIR)
        except Exception:
            return os.path.normcase(norm)
        try:
            if rel != norm and not rel.startswith(".."):
                return os.path.normcase(os.path.normpath(rel))
        except Exception:
            pass
        return os.path.normcase(norm)

    def _state_of(self, norm):
        try:
            return str(self._states.get(norm, self.NOT_LOADED))
        except Exception:
            return self.NOT_LOADED

    def lifecycle(self):
        try:
            with self._lock:
                return {k: {"state": str(v),
                            "refs": sorted(self._refs.get(k, set())),
                            "used_at": float(self._used_at.get(k, 0.0) or 0.0)}
                        for k, v in self._states.items()}
        except Exception:
            return {}

    def _touch(self, norm):
        try:
            self._used_at[norm] = time.monotonic()
            if self._states.get(norm) == self.READY:
                self._states[norm] = self.ACTIVE
        except Exception:
            pass

    def _evict_lru(self, keep=None):
        try:
            loaded = [k for k, v in self._states.items()
                      if v in (self.READY, self.ACTIVE) and k != keep]
            while len(loaded) >= max(1, int(self._max_loaded or 2)):
                try:
                    loaded.sort(key=lambda k: float(self._used_at.get(k, 0.0) or 0.0))
                except Exception:
                    pass
                victim = None
                for cand in loaded:
                    try:
                        if not self._refs.get(cand):
                            victim = cand
                            break
                    except Exception:
                        continue
                if victim is None:
                    return
                try:
                    self._release_locked(victim)
                except Exception:
                    pass
                try:
                    loaded = [k for k, v in self._states.items()
                              if v in (self.READY, self.ACTIVE) and k != keep]
                except Exception:
                    return
        except Exception:
            pass

    def _release_locked(self, norm):
        try:
            self._states[norm] = self.UNLOADING
        except Exception:
            pass
        try:
            self._engines.pop(norm, None)
        except Exception:
            pass
        try:
            for key in [k for k in list(self._engines.keys())
                        if isinstance(k, tuple) and len(k) == 2 and k[1] == norm]:
                try:
                    self._engines.pop(key, None)
                except Exception:
                    pass
        except Exception:
            pass
        try:
            ev = self._evaluators.pop(norm, None)
            if ev is not None:
                try:
                    close = getattr(ev, "close", None)
                    if callable(close):
                        close()
                except Exception:
                    pass
                del ev
        except Exception:
            pass
        try:
            import gc as _gc
            _gc.collect()
        except Exception:
            pass
        if not SAFE_STOCKFISH_ONLY and not SCREEN_ONLY:
            try:
                import torch as _torch
                if hasattr(_torch, "cuda") and _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            except Exception:
                pass
        try:
            self._states[norm] = self.NOT_LOADED
        except Exception:
            pass
        try:
            self._refs.pop(norm, None)
            self._loading.pop(norm, None)
        except Exception:
            pass

    def acquire(self, model_path, owner=None):
        try:
            resolved = resolve_model_file(model_path)
            norm = self._pool_key(resolved)
        except Exception:
            return None
        try:
            with self._lock:
                refs = self._refs.setdefault(norm, set())
                if owner:
                    refs.add(str(owner))
                if self._states.get(norm) in (self.READY, self.ACTIVE):
                    self._touch(norm)
                    return norm
        except Exception:
            return None
        return norm

    def release(self, model_path=None, owner=None):
        try:
            if model_path is None:
                with self._lock:
                    for norm in list(self._states.keys()):
                        try:
                            refs = self._refs.get(norm, set())
                            if owner and str(owner) in refs:
                                refs.discard(str(owner))
                            if not owner or not refs:
                                self._release_locked(norm)
                        except Exception:
                            continue
                return True
            try:
                resolved = resolve_model_file(model_path)
                norm = self._pool_key(resolved)
            except Exception:
                try:
                    with self._lock:
                        self._states[os.path.normcase(os.path.normpath(model_path))] = self.NOT_LOADED
                        self._refs.pop(os.path.normcase(os.path.normpath(model_path)), None)
                        self._loading.pop(os.path.normcase(os.path.normpath(model_path)), None)
                except Exception:
                    pass
                return True
            with self._lock:
                try:
                    refs = self._refs.get(norm, set())
                    if owner and str(owner) in refs:
                        refs.discard(str(owner))
                except Exception:
                    pass
                try:
                    if not owner or not self._refs.get(norm):
                        self._release_locked(norm)
                except Exception:
                    pass
            return True
        except Exception:
            return False

    def get_evaluator(self, model_path, owner=None):
        try:
            resolved = resolve_model_file(model_path)
            norm = self._pool_key(resolved)
        except Exception:
            try:
                with self._lock:
                    self._states[os.path.normcase(os.path.normpath(model_path))] = self.FAILED
            except Exception:
                pass
            return None
        try:
            self._gen = int(getattr(self, "_gen", 0) or 0) + 1
            my_gen = int(self._gen)
        except Exception:
            my_gen = 0
        with self._lock:
            evaluator = self._evaluators.get(norm)
            if evaluator is not None and self._states.get(norm) in (self.READY, self.ACTIVE):
                try:
                    refs = self._refs.setdefault(norm, set())
                    if owner:
                        refs.add(str(owner))
                    self._touch(norm)
                except Exception:
                    pass
                return evaluator
            if self._states.get(norm) == self.LOADING:
                waiter = self._loading.get(norm)
            else:
                waiter = None
                self._states[norm] = self.LOADING
                try:
                    refs = self._refs.setdefault(norm, set())
                    if owner:
                        refs.add(str(owner))
                except Exception:
                    pass
                self._loading[norm] = {"event": threading.Event(), "gen": my_gen}
                waiter = self._loading[norm]
        if waiter is not None and waiter.get("gen") != my_gen:
            try:
                ok = waiter["event"].wait(timeout=120.0)
            except Exception:
                ok = False
            if not ok:
                return None
            with self._lock:
                evaluator = self._evaluators.get(norm)
                if evaluator is not None and self._states.get(norm) in (self.READY, self.ACTIVE):
                    try:
                        refs = self._refs.setdefault(norm, set())
                        if owner:
                            refs.add(str(owner))
                        self._touch(norm)
                    except Exception:
                        pass
                    return evaluator
                return None
        try:
            self._evict_lru(keep=norm)
        except Exception:
            pass
        try:
            _, evaluator_type = _load_nnue_runtime()
            if evaluator_type is None:
                raise RuntimeError("NNUE is unavailable in Stockfish-only mode")
            requested_device = resolve_device()
            try:
                evaluator = evaluator_type(
                    resolved, device=requested_device)
            except Exception as exc:
                if (get_device_mode() == "auto"
                        and str(requested_device).lower().startswith("cuda")):
                    print(f"[EnginePool] Auto CUDA initialization failed for "
                          f"{resolved}; using CPU: {type(exc).__name__}: {exc}",
                          flush=True)
                    evaluator = evaluator_type(resolved, device="cpu")
                else:
                    raise
        except Exception as e:
            print(f"[EnginePool] Failed to load evaluator for {resolved}: {e}")
            with self._lock:
                try:
                    self._states[norm] = self.FAILED
                    self._loading.pop(norm, None)
                except Exception:
                    pass
            return None
        with self._lock:
            try:
                current = self._loading.get(norm) or {}
                if int(current.get("gen", my_gen)) != my_gen:
                    stale = evaluator
                else:
                    stale = None
                    existing = self._evaluators.get(norm)
                    if existing is None:
                        self._evaluators[norm] = evaluator
                        self._states[norm] = self.READY
                        self._touch(norm)
                        try:
                            refs = self._refs.setdefault(norm, set())
                            if owner:
                                refs.add(str(owner))
                        except Exception:
                            pass
                        evaluator = self._evaluators[norm]
                    else:
                        stale = evaluator
                        evaluator = existing
                        try:
                            refs = self._refs.setdefault(norm, set())
                            if owner:
                                refs.add(str(owner))
                            self._touch(norm)
                        except Exception:
                            pass
                try:
                    ev = self._loading.pop(norm, None)
                    if ev is not None:
                        ev["event"].set()
                except Exception:
                    pass
            except Exception:
                stale = evaluator
                evaluator = None
        try:
            if stale is not None:
                del stale
                import gc as _gc
                _gc.collect()
        except Exception:
            pass
        return evaluator

    def get(self, model_path):
        resolved = resolve_model_file(model_path)
        norm = self._pool_key(resolved)
        with self._lock:
            engine = self._engines.get(norm)
            if engine is not None:
                return engine
        fname = os.path.basename(resolved)
        evaluator = self.get_evaluator(resolved)
        if evaluator is None:
            return None
        try:
            engine = _create_nnue_engine(model_path=resolved, cautious=is_cautious_model(resolved), hash_size_mb=resolve_hash_mb(resolved), evaluator=evaluator)
        except Exception as e:
            print(f"[EnginePool] Failed to create engine for {resolved}: {e}")
            return None
        with self._lock:
            existing = self._engines.get(norm)
            if existing is None:
                self._engines[norm] = engine
                return engine
            return existing

    def get_parallel_engine(self, game_key, model_path, hash_size_mb=8):
        resolved = resolve_model_file(model_path)
        fname = os.path.basename(resolved)
        evaluator = self.get_evaluator(resolved)
        if evaluator is None:
            return None
        key = (str(game_key), os.path.normpath(resolved))
        with self._lock:
            engine = self._engines.get(key)
            if engine is not None:
                return engine
        try:
            engine = _create_nnue_engine(model_path=resolved, cautious=is_cautious_model(resolved), hash_size_mb=hash_size_mb or resolve_hash_mb(resolved), evaluator=evaluator)
        except Exception as e:
            print(f"[EnginePool] Failed to create parallel engine for {resolved}: {e}")
            return None
        with self._lock:
            existing = self._engines.get(key)
            if existing is None:
                self._engines[key] = engine
                return engine
            return existing

    def clear(self):
        try:
            with self._lock:
                norms = list(self._states.keys()) + list(self._evaluators.keys())
            for norm in dict.fromkeys(norms):
                try:
                    with self._lock:
                        self._release_locked(norm)
                except Exception:
                    continue
            with self._lock:
                self._engines.clear()
                self._evaluators.clear()
        except Exception:
            pass


ENGINE_POOL = EnginePool(max_loaded=4)


def _device_status():
    mode = get_device_mode()
    safe_mode = SAFE_STOCKFISH_ONLY or SCREEN_ONLY
    try:
        runtime_device = str(resolve_device())
        error = None
    except Exception as exc:
        runtime_device = "unavailable"
        error = f"{type(exc).__name__}: {exc}"
    cuda_available = False
    gpu_name = None
    if not safe_mode:
        try:
            import torch
            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    try:
        with ENGINE_POOL._lock:
            loaded = sorted({str(getattr(ev, "actual_device", "unknown"))
                             for ev in ENGINE_POOL._evaluators.values()})
    except Exception:
        loaded = []
    inference_device = (loaded[0] if len(loaded) == 1
                        else loaded if loaded else
                        "not_used" if safe_mode else "not_loaded")
    with _NNUE_DEVICE_TRANSITION_LOCK:
        transitioning = _NNUE_DEVICE_TRANSITION.is_set()
        transition_phase = _NNUE_DEVICE_TRANSITION_PHASE
    return {"mode": mode, "runtime_device": runtime_device,
            "inference_device": inference_device,
            "cuda_available": cuda_available, "gpu_name": gpu_name,
            "safe_mode": safe_mode, "error": error,
            "transitioning": transitioning,
            "transition_phase": transition_phase}

PIECE_SYMBOLS = {
    (chess.PAWN, chess.WHITE): "P",
    (chess.KNIGHT, chess.WHITE): "N",
    (chess.BISHOP, chess.WHITE): "B",
    (chess.ROOK, chess.WHITE): "R",
    (chess.QUEEN, chess.WHITE): "Q",
    (chess.KING, chess.WHITE): "K",
    (chess.PAWN, chess.BLACK): "p",
    (chess.KNIGHT, chess.BLACK): "n",
    (chess.BISHOP, chess.BLACK): "b",
    (chess.ROOK, chess.BLACK): "r",
    (chess.QUEEN, chess.BLACK): "q",
    (chess.KING, chess.BLACK): "k",
}

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


_CKPT_META_CACHE: dict = {}
_CKPT_META_LOCK = threading.Lock()


def _describe_checkpoint(path):
    """Read a .pt checkpoint's own metadata (name/params/hidden1/hidden2)
    and build a display label from it, instead of a generic "Чекпоинт
    filename.pt" or a hardcoded string that drifts out of sync with
    reality every time the file gets retrained —
    that drift is exactly how the whole "5M model" mislabeling happened
    in the first place). Returns (name, cautious) or (None, False) if the
    file can't be read as a checkpoint at all.

    PERF: results are cached by (size, mtime). torch.load runs ONLY for
    new/changed files — a dashboard page view must never load weights.
    A persisted sidecar cache (models/.meta_cache.json) survives restarts;
    unknown files fall back to filename labels instantly.
    """
    try:
        from arena.adapters.local_nn import cached_meta as _cached_meta
        _hit = _cached_meta(path)
        if _hit is not None:
            return str(_hit.get("name") or os.path.splitext(os.path.basename(path))[0]), False
    except Exception:
        pass
    try:
        st = os.stat(path)
        sig = (st.st_size, st.st_mtime_ns)
    except Exception:
        return None, False
    with _CKPT_META_LOCK:
        hit = _CKPT_META_CACHE.get(os.path.normpath(path))
        if hit is not None and hit[0] == sig:
            return hit[1], hit[2]
    if SCREEN_ONLY:
        return None, False
    try:
        import torch
        cp = torch.load(path, map_location="cpu")
    except Exception:
        return None, False
    if not isinstance(cp, dict):
        return None, False

    params = cp.get("params")
    if params is None and "model_state_dict" in cp:
        try:
            params = sum(v.numel() for v in cp["model_state_dict"].values() if hasattr(v, "numel"))
        except Exception:
            params = None

    base_name = cp.get("name") or os.path.splitext(os.path.basename(path))[0]

    if params:
        name = f"{base_name} — {params:,}".replace(",", " ") + " параметров"
    else:
        name = base_name

    cautious = bool(cp.get("cautious_mode", False))
    with _CKPT_META_LOCK:
        _CKPT_META_CACHE[os.path.normpath(path)] = (sig, name, cautious)
    return name, cautious


def ckpt_meta_cache_stats() -> dict:
    """For tests/monitoring: proves page views don't torch.load."""
    with _CKPT_META_LOCK:
        return {"entries": len(_CKPT_META_CACHE)}


_OLLAMA_TAGS_CACHE = {"at": 0.0, "up": False, "tags": set()}
_OLLAMA_TAGS_LOCK = threading.Lock()


def _ollama_tags_fast(timeout=0.35):
    try:
        now = time.monotonic()
    except Exception:
        now = 0.0
    try:
        with _OLLAMA_TAGS_LOCK:
            hit = dict(_OLLAMA_TAGS_CACHE)
        if now - float(hit.get("at", 0.0) or 0.0) < 10.0:
            return bool(hit.get("up", False)), set(hit.get("tags", set()) or set())
    except Exception:
        pass
    up, tags = False, set()
    try:
        import requests as _rq
        try:
            base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        except Exception:
            base = "http://127.0.0.1:11434"
        session = _rq.Session()
        try:
            session.trust_env = False
        except Exception:
            pass
        resp = session.get(base + "/api/tags", timeout=max(0.2, float(timeout or 0.8)))
        data = resp.json()
        tags = {str(item.get("name", "")).strip()
                for item in (data.get("models", []) or []) if item.get("name")}
        up = True
    except Exception:
        up, tags = False, set()
    try:
        with _OLLAMA_TAGS_LOCK:
            _OLLAMA_TAGS_CACHE["at"] = now
            _OLLAMA_TAGS_CACHE["up"] = bool(up)
            _OLLAMA_TAGS_CACHE["tags"] = set(tags)
    except Exception:
        pass
    return up, tags


def models_summary(limit: int = 100, offset: int = 0) -> dict:
    """Compact first-render projection (§11, §39): metadata only.

    No histories, curves, PGN or manifests. Runtime state is reported
    as UNLOADED/RAM (this process never CUDA-loads on a page view).
    Details load on click via /api/evaluation/model or /api/model_metrics.
    """
    items = list_available_models()
    total = len(items)
    rows = []
    for m in items[offset:offset + limit]:
        size = None
        try:
            if m.get("path"):
                size = os.path.getsize(m["path"])
        except Exception:
            size = None
        rows.append({
            "id": m.get("id"),
            "filename": m.get("filename"),
            "name": m.get("name"),
            "file_size": size,
            "llm": bool(m.get("llm")),
            "available": m.get("available", True),
            "status": m.get("status", "ready"),
            "runtime": "UNLOADED",
        })
    return {"models": rows, "total": total, "limit": limit,
            "offset": offset}


def list_available_models():
    """Finds all available .pt model files in models/ and checkpoints/,
    plus the real Qwen2.5 LLM evaluators from config.LLM_MODEL_INFO.

    Every NNUE entry's display name is built from the checkpoint's OWN
    stored metadata (name + real parameter count, via _describe_checkpoint
    above), not a hardcoded string — hardcoded labels are exactly what
    caused the "5M model" that was actually ~1.03M params.
    Retrain a checkpoint to a different size and this list updates itself
    automatically, no code change needed here.

    Cleanup notes:
    - INT8 entries (v4_master_int8.pt / v3_strong_int8.pt) skipped: the
      quantize_model.py pipeline and both *_int8.pt checkpoints have been
      deleted from the project; any leftover *_int8.pt file on disk is
      filtered out below rather than shown.
    - "ollama_1_5b.pt" / "ollama_3b.pt" / "ollama_5m.pt" / fake
      "qwen2.5_*.pt" placeholders removed entirely (see git history) —
      they never existed as real files and/or mislabeled NNUE nets as
      billion-parameter LLMs.
    """
    if SAFE_STOCKFISH_ONLY:
        binary = stockfish_binary()
        return [{
            "id": STOCKFISH_MODEL_ID,
            "name": "Stockfish 19" if binary else "Stockfish не найден",
            "path": STOCKFISH_MODEL_ID,
            "filename": os.path.basename(binary) if binary else None,
            "cautious": False,
            "llm": False,
            "provider": "stockfish",
            "available": bool(binary),
            "status": "ready" if binary else "not_installed",
        }]
    models = []
    seen_paths = set()

                                                                        
                                                                        
                                                                        
                
    known_order = [
        "v8_3m_strong.pt",
        "v7_5m_strong.pt",
        "v5_10m.pt",
        "v4_master_5m.pt",
        "v4_master.pt",
        "v3_strong_1m.pt",
        "v3_strong.pt",
        "v3_distilled.pt",
        "v2_enhanced_500k.pt",
        "v2_enhanced.pt",
        os.path.basename(BEST_MODEL_PATH),
        os.path.basename(CURRENT_MODEL_PATH),
    ]

    for fname in known_order:
        path = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(path):
            continue
        norm = os.path.normpath(path)
        if norm in seen_paths:
            continue
        seen_paths.add(norm)
        name, cautious = _describe_checkpoint(path)
        if name is None:
            name = fname
        rel = os.path.relpath(path, BASE_DIR).replace("\\", "/")
        models.append({
            "id": rel,
            "name": name,
            "path": path,
            "filename": fname,
            "cautious": cautious,
        })

                                                                        
                                                                         
                                                                        
                                                                
                                                                       
                                                                      
                                                                       
                                                                       
                                                                    
    try:
        from config import LLM_MODEL_INFO
        daemon_up, tags = _ollama_tags_fast()
        for key, info in LLM_MODEL_INFO.items():
            model_ready = info["ollama_model"] in tags
            models.append({
                "id": f"llm:{key}",
                "name": info["name"],
                "path": None,
                "filename": None,
                "cautious": False,
                "llm": True,
                "ollama_model": info["ollama_model"],
                "available": bool(daemon_up and model_ready),
                "status": "ready" if model_ready and daemon_up else ("daemon_off" if not daemon_up else "not_pulled"),
            })
    except Exception:
        pass

                              
    patterns = [
        os.path.join(MODELS_DIR, "*.pt"),
        os.path.join(CHECKPOINT_DIR, "*.pt"),
    ]
    for pattern in patterns:
        for p in glob.glob(pattern):
            norm = os.path.normpath(p)
            fname = os.path.basename(p)
            if norm in seen_paths:
                continue
            if "int8" in fname.lower():
                                                                      
                                                                     
                                                                     
                                                                          
                                                                      
                                                                           
                continue
            seen_paths.add(norm)
            rel = os.path.relpath(p, BASE_DIR).replace("\\", "/")
            name, cautious = _describe_checkpoint(p)
            if name is None:
                name = f"Чекпоинт {fname}"
            models.append({
                "id": rel,
                "name": name,
                "path": p,
                "filename": fname,
                "cautious": cautious
            })

                                                                       
                                                                       
                                                                             
                                                                          
                                                                             
                                       
    def _v8_candidate(item):
        text = f"{item.get('id', '')} {item.get('filename', '')} {item.get('name', '')}".lower()
        return 'v8_3m_strong' in text and '3 003 925' in text

    v8_models = [m for m in models if _v8_candidate(m)]
    v8_first_index = next((i for i, m in enumerate(models) if _v8_candidate(m)), len(models))
    if len(v8_models) > 1:
        final_v8 = next(
            (m for m in v8_models if m.get('id') == 'models/v8_3m_strong.pt'),
            None,
        )
        if final_v8 is None:
                                                                           
                                                             
            import re
            def epoch_number(item):
                match = re.search(r'v8_epoch_(\d+)', os.path.basename(item.get('id', '')))
                return int(match.group(1)) if match else -1
            final_v8 = max(v8_models, key=epoch_number)
        models = [m for m in models if not _v8_candidate(m)]
        models.insert(min(v8_first_index, len(models)), final_v8)

                                                                         
                                                                              
                                                             
    v3_candidates = [
        m for m in models
        if m.get('name') == 'ChessNNUE v3 Strong (Self-Play Distilled, ~500k params)'
        and '498 817' in m.get('name', '')
    ]
    if len(v3_candidates) > 1:
        canonical_v3 = next(
            (m for m in v3_candidates if m.get('id') == 'models/v3_strong.pt'),
            v3_candidates[0],
        )
        models = [m for m in models if m not in v3_candidates or m is canonical_v3]

    if not models:
                                             
        models.append({
            "id": "models/best.pt",
            "name": "Основная модель (по умолчанию)",
            "path": BEST_MODEL_PATH,
            "filename": "best.pt"
        })
    if not SCREEN_ONLY:
        try:
            from arena.adapters.local_nn import enrich_meta_cache_async
            enrich_meta_cache_async([m.get("path") for m in models if m.get("path")])
        except Exception:
            pass

    return models


def is_llm_identifier(model_identifier):
    return isinstance(model_identifier, str) and model_identifier.startswith("llm:")


def llm_key_from_identifier(model_identifier):
    if not is_llm_identifier(model_identifier):
        return None
    return model_identifier.split(":", 1)[1]


def normalize_game_model_id(model_identifier):
    """Map GlobalModelRegistry ids to game-accepted ids (§30).

    `ollama:<tag>` -> `llm:<key>` when the tag is a known LLM mapping.
    Unknown/incompatible ids pass through and fail loudly downstream
    (MODEL ERROR, never substitution).
    """
    if isinstance(model_identifier, str) \
            and model_identifier.startswith("ollama:"):
        tag = model_identifier.split(":", 1)[1]
        try:
            from config import LLM_MODEL_INFO
            for _k, _info in (LLM_MODEL_INFO or {}).items():
                if str(_info.get("ollama_model", "")) == tag:
                    return f"llm:{_k}"
        except Exception:
            pass
    return model_identifier


def model_path_for_storage(model_identifier):
    model_identifier = normalize_game_model_id(model_identifier)
    if is_llm_identifier(model_identifier) or is_stockfish_identifier(model_identifier) \
            or isinstance(model_identifier, str) and model_identifier.startswith(("hf:", "ollama:")):
        return model_identifier
    return resolve_model_file(model_identifier)


def model_display_name(model_identifier):
    if is_stockfish_identifier(model_identifier):
        return "Stockfish 19"
    if is_llm_identifier(model_identifier):
        try:
            from config import get_llm_model_info
            info = get_llm_model_info(llm_key_from_identifier(model_identifier))
            if info:
                return info["name"]
        except Exception:
            pass
        return model_identifier
    if isinstance(model_identifier, str) and model_identifier.startswith(("hf:", "ollama:")):
        return model_identifier.split(":", 1)[1].split("/")[-1]
    return os.path.basename(resolve_model_file(model_identifier))


def resolve_model_file(model_identifier):
    """Resolves an ID, filename, or path to an absolute path.

    Accepts GlobalModelRegistry ids: `nn:<rel>` resolves through the
    arena registry to the adapter's real checkpoint path (§30). Anything
    unresolvable raises FileNotFoundError (MODEL NOT FOUND, §64).
    """
    if not model_identifier:
        return BEST_MODEL_PATH
    if is_llm_identifier(model_identifier) or is_stockfish_identifier(model_identifier) \
            or isinstance(model_identifier, str) and model_identifier.startswith(("hf:", "ollama:")):
        return model_identifier
    if isinstance(model_identifier, str) and model_identifier.startswith("nn:"):
        try:
            from arena.registry import get_registry
            reg = get_registry()
            adapter = reg.get(model_identifier)
            if adapter is None:
                # Lazy discovery: the web process may not have scanned yet.
                try:
                    reg.discover()
                except Exception:
                    pass
                adapter = reg.get(model_identifier)
            mp = getattr(adapter, "model_path", None) if adapter else None
            if mp and os.path.exists(mp):
                return mp
        except Exception:
            pass
        raise FileNotFoundError(f"Model not found: {model_identifier}")
    if os.path.isabs(model_identifier) and os.path.exists(model_identifier):
        return model_identifier
                              
    rel_path = os.path.join(BASE_DIR, model_identifier)
    if os.path.exists(rel_path):
        return rel_path
                       
    in_models = os.path.join(MODELS_DIR, model_identifier)
    if os.path.exists(in_models):
        return in_models
    raise FileNotFoundError(f"Model not found: {model_identifier}")


def get_default_model_path():
    if SAFE_STOCKFISH_ONLY:
        return STOCKFISH_MODEL_ID
    best_100k_path = os.path.join(MODELS_DIR, "best.pt")
    if os.path.isfile(best_100k_path) and os.path.getsize(best_100k_path) > 0:
        return best_100k_path
    if os.path.isfile(BEST_MODEL_PATH) and os.path.getsize(BEST_MODEL_PATH) > 0:
        return BEST_MODEL_PATH
    return BEST_MODEL_PATH


class ChessGameState:
    def __init__(self, model_path=None, parallel_mode=False, allow_fallback=True):
        default_p = get_default_model_path()
        m_path = model_path if model_path else default_p
        self.lock = threading.Lock()
        self.board = chess.Board()
        self.move_history_san = []
        self.last_move_uci = None
        self.last_actor = None
        self.last_move_at = 0.0
        self.white_model_path = m_path
        self.black_model_path = m_path
        # The interactive GUI is a human game, not an official benchmark, so a
        # safety net is allowed by default there. IMPORTANT: the arena /
        # tournament layer NEVER uses this class - it drives its own adapters
        # with fallback hard-disabled, so an official AI-vs-AI game can never
        # contain a substituted move. Passing allow_fallback=False here makes
        # compute_ai_move raise a ModelError instead of substituting a move.
        # CAUTIOUS_MODELS incident.
        self.allow_fallback = bool(allow_fallback)
        # Populated with the last error dict when allow_fallback is False and
        # compute_ai_move failed. Reset on every successful move.
        self.last_error = None
        self.engines = {}
        self.engines_lock = threading.Lock()
        self.stockfish_engine = None
        self.stockfish_lock = threading.Lock()
        self.critics = {}
        self.local_engines = {}
        self.parallel_engine_hash_mb = 8
        self.latest_eval_cp = 0
        self.game_start_time = None
        self.game_start_wall = None  # epoch sec for reconnect (§13-15)
        self.game_end_time = None
        self.game_duration_sec = 0.0
        self.parallel_mode = bool(parallel_mode)
        self.state_revision = 0
        self._active_analysis_lock = threading.Lock()
        self._active_analysis_event = None
        self._active_search_count = 0
        self._active_analysis_revision = None
        self._device_analysis_events = set()
        try:
            self.session_token = str(uuid.uuid4())
        except Exception:
            self.session_token = str(time.time())
        self._archived = False  # §56: archive finished games exactly once
        self.time_control_ms = 0
        self.clocks_ms = {"white": 0, "black": 0}
        self._clock_stamp = None
        self.flagged_loser = None

    def get_engine(self, path):
        """Return a private, per-game search engine.

        Evaluator weights can be shared, but Searcher state cannot. Each game
        therefore owns its Searcher and TT. The creation lock prevents two
        simultaneous HTTP requests from constructing duplicate engines for the
        same model.
        """
        with _NNUE_DEVICE_TRANSITION_LOCK:
            if _NNUE_DEVICE_TRANSITION.is_set():
                return None
            return self._get_engine_for_current_device(path)

    def _get_engine_for_current_device(self, path):
        if SAFE_STOCKFISH_ONLY or is_stockfish_identifier(path):
            return None
        resolved = resolve_model_file(path)
        norm = os.path.normpath(resolved)
        with self.engines_lock:
            engine = self.engines.get(norm)
            if engine is not None:
                return engine

        with self.engines_lock:
            engine = self.engines.get(norm)
            if engine is not None:
                return engine
            evaluator = ENGINE_POOL.get_evaluator(resolved)
            if evaluator is None:
                return None
            try:
                engine = _create_nnue_engine(
                    model_path=resolved,
                    cautious=is_cautious_model(resolved),
                    hash_size_mb=resolve_hash_mb(
                        resolved,
                        self.parallel_engine_hash_mb if self.parallel_mode else 16,
                    ),
                    evaluator=evaluator,
                )
            except Exception as exc:
                print(f"[ChessGameState] Failed to create private engine for {resolved}: {exc}")
                return None
            self.engines[norm] = engine
            return engine

    def _begin_analysis(self, cancel_event, revision, fen,
                        device_sensitive=False):
        with self.lock:
            if self.state_revision != revision or self.board.fen() != fen:
                return False
            with self._active_analysis_lock:
                self._active_search_count = (
                    self._active_search_count + 1)
                try:
                    from gui.bench_queue import set_active_search_count
                except Exception:
                    set_active_search_count = None
                if set_active_search_count is not None:
                    try:
                        set_active_search_count(self._active_search_count)
                    except Exception:
                        pass
                active_event = self._active_analysis_event
                if active_event is not None and not active_event.is_set():
                    active_event.set()
                self._active_analysis_event = cancel_event
                self._active_analysis_revision = revision
                if device_sensitive:
                    events = getattr(self, "_device_analysis_events", None)
                    if events is None:
                        events = self._device_analysis_events = set()
                    events.add(cancel_event)
            return True

    def _cancel_stale_analysis(self):
        with self._active_analysis_lock:
            if self._active_analysis_event is not None \
                    and self._active_analysis_revision != self.state_revision:
                self._active_analysis_event.set()

    def _end_analysis(self, cancel_event):
        with self._active_analysis_lock:
            events = getattr(self, "_device_analysis_events", None)
            if events is not None:
                events.discard(cancel_event)
            if self._active_analysis_event is cancel_event:
                self._active_analysis_event = None
                self._active_analysis_revision = None
            self._active_search_count = max(
                0, self._active_search_count - 1)
            try:
                from gui.bench_queue import set_active_search_count
            except Exception:
                set_active_search_count = None
            if set_active_search_count is not None:
                try:
                    set_active_search_count(self._active_search_count)
                except Exception:
                    pass

    def _cancel_device_sensitive_analyses(self):
        with self.lock:
            with self._active_analysis_lock:
                events = list(getattr(
                    self, "_device_analysis_events", set()))
                if not events:
                    return 0
                self.state_revision += 1
                for event in events:
                    event.set()
                return len(events)

    def _device_sensitive_analyses_active(self):
        with self._active_analysis_lock:
            return bool(getattr(self, "_device_analysis_events", set()))

    def _clear_private_nnue_engines(self):
        with self.engines_lock:
            self.engines.clear()

    def get_critic(self, model_path=None):
        if SAFE_STOCKFISH_ONLY:
            raise RuntimeError("Критика NNUE недоступна в режиме Stockfish")
        path = resolve_model_file(model_path) if model_path else self.white_model_path
        norm = os.path.normpath(path)
        if norm not in self.critics:
            from engine.critic import AICritic
            self.critics[norm] = AICritic(model_path=path)
        return self.critics[norm]

    def critique_current_move(self, model_path=None):
        with self.lock:
            if not self.board.move_stack:
                return None
            last_move = self.board.pop()
            critic = self.get_critic(model_path)
            report = critic.analyze_move(self.board, last_move)
            self.board.push(last_move)
            return report

    def critique_full_game(self, model_path=None):
        with self.lock:
            moves = list(self.move_history_san)
        critic = self.get_critic(model_path)
        return critic.critique_game(moves)

    def set_models(self, white_model=None, black_model=None):
        with self.lock:
            if white_model:
                self.white_model_path = model_path_for_storage(white_model)
            if black_model:
                self.black_model_path = model_path_for_storage(black_model)
            try:
                keep = set()
                for p in (self.white_model_path, self.black_model_path):
                    try:
                        if p and not is_llm_identifier(p):
                            keep.add(os.path.normpath(resolve_model_file(p)))
                    except Exception:
                        continue
                for key in list(self.engines.keys()):
                    try:
                        norm = key[1] if isinstance(key, tuple) and len(key) == 2 else os.path.normpath(key)
                        if norm not in keep:
                            self.engines.pop(key, None)
                    except Exception:
                        continue
            except Exception:
                pass
            self.state_revision += 1
            self._cancel_stale_analysis()

    def new_game(self, fen=None, time_control_ms=0):
        with self.lock:
            try:
                self.session_token = str(uuid.uuid4())
            except Exception:
                self.session_token = str(time.time())
            if fen:
                self.board = chess.Board(fen)
            else:
                self.board = chess.Board()
            self.move_history_san.clear()
            self.last_move_uci = None
            try:
                self.last_actor = None
                self.last_move_at = 0.0
            except Exception:
                pass
            self.game_start_time = None
            self.game_start_wall = None
            self.game_end_time = None
            self.game_duration_sec = 0.0
            try:
                tc = int(time_control_ms or 0)
            except Exception:
                tc = 0
            if tc < 0:
                tc = 0
            self.time_control_ms = tc
            self.clocks_ms = {"white": tc, "black": tc}
            self._clock_stamp = None
            self.flagged_loser = None
            self.latest_eval_cp = self._eval_board()
            self.state_revision += 1
            self._cancel_stale_analysis()
            self._archived = False

    def _clock_consume_locked(self, color):
        """Deduct thinking time from `color` ('white'/'black').

        Must be called with the lock held, BEFORE the move is pushed.
        Returns True if the side still has time, False on flag (sets
        flagged_loser, zeroes the clock and freezes the stamp).
        """
        try:
            if not self.time_control_ms or self.flagged_loser:
                return self.flagged_loser is None
            if self._clock_stamp is not None:
                elapsed_ms = (time.perf_counter() - self._clock_stamp) * 1000.0
                if elapsed_ms > 0:
                    self.clocks_ms[color] = self.clocks_ms.get(color, 0) - elapsed_ms
            if self.clocks_ms.get(color, 0) <= 0:
                self.clocks_ms[color] = 0
                self.flagged_loser = color
                self._clock_stamp = None
                if self.game_end_time is None and self.game_start_time is not None:
                    self.game_end_time = time.perf_counter()
                self._maybe_archive()
                return False
            return True
        except Exception:
            return True

    def _clock_restart_locked(self):
        try:
            if self.time_control_ms and not self.flagged_loser \
                    and not self.board.is_game_over(claim_draw=True):
                self._clock_stamp = time.perf_counter()
            else:
                self._clock_stamp = None
        except Exception:
            self._clock_stamp = None

    def _clock_view_locked(self):
        try:
            w = float(self.clocks_ms.get("white", 0) or 0)
            b = float(self.clocks_ms.get("black", 0) or 0)
            if self.time_control_ms and self._clock_stamp is not None \
                    and not self.flagged_loser:
                elapsed_ms = (time.perf_counter() - self._clock_stamp) * 1000.0
                if elapsed_ms > 0:
                    if self.board.turn == chess.WHITE:
                        w -= elapsed_ms
                    else:
                        b -= elapsed_ms
            return {"enabled": bool(self.time_control_ms),
                    "white_ms": max(0, int(w)),
                    "black_ms": max(0, int(b)),
                    "flagged": self.flagged_loser}
        except Exception:
            return {"enabled": bool(self.time_control_ms),
                    "white_ms": 0, "black_ms": 0,
                    "flagged": self.flagged_loser}

    def make_move(self, uci_str, actor=None):
        with self.lock:
            try:
                move = chess.Move.from_uci(uci_str)
            except Exception:
                return False, "Invalid move notation"
            if move not in self.board.legal_moves:
                return False, "Illegal move"

            if self.game_start_time is None:
                self.game_start_time = time.perf_counter()
                self.game_start_wall = time.time()

            mover = "white" if self.board.turn == chess.WHITE else "black"
            if not self._clock_consume_locked(mover):
                return False, "Время вышло (флаг)"
            san = self.board.san(move)
            is_capture = self.board.is_capture(move)
            self.board.push(move)
            self.move_history_san.append(san)
            self.last_move_uci = uci_str
            self.latest_eval_cp = self._eval_board()
            self.state_revision += 1
            self._cancel_stale_analysis()
            self._clock_restart_locked()
            try:
                self.last_actor = str(actor or "human")
                self.last_move_at = time.monotonic()
            except Exception:
                pass

            if self.board.is_game_over(claim_draw=True):
                if self.game_end_time is None and self.game_start_time is not None:
                    self.game_end_time = time.perf_counter()
                if self.game_start_time is not None and self.game_end_time is not None:
                    self.game_duration_sec = round(self.game_end_time - self.game_start_time, 2)
                self._maybe_archive()

            return True, {"is_capture": is_capture}

    def _note_applied_actor(self, actor):
        try:
            with self.lock:
                self._note_applied_actor_locked(actor)
        except Exception:
            pass

    def _note_applied_actor_locked(self, actor):
        self.last_actor = str(actor or "site_opponent")
        self.last_move_at = time.monotonic()

    def _maybe_archive(self):
        """§56: finished interactive games go to history DB exactly once."""
        if getattr(self, "_archived", False):
            return
        try:
            outcome = self.board.outcome(claim_draw=True)
            if outcome is None:
                return
            if outcome.winner is None:
                res, detail = "DRAW", "draw"
            else:
                res = "WIN" if outcome.winner == chess.WHITE else "LOSS"
                detail = f"{res} for white" if res == "WIN" else \
                    "win for black"
            from arena.store import ArenaStore
            ArenaStore().record_gui_game(
                white_model=str(self.white_model_path),
                black_model=str(self.black_model_path),
                moves_uci=[m.uci() for m in self.board.move_stack],
                result=res, result_detail=detail,
                num_moves=len(self.board.move_stack),
                duration_s=float(self.game_duration_sec or 0.0))
            self._archived = True
        except Exception as exc:
            print(f"[ERROR] stage=gui-archive reason={type(exc).__name__}: "
                  f"{exc} action=skip (game continues in memory)")

    def undo_move(self, plies=2):
        with self.lock:
            for _ in range(plies):
                if len(self.board.move_stack) > 0:
                    self.board.pop()
                    if self.move_history_san:
                        self.move_history_san.pop()
            self.last_move_uci = (
                self.board.peek().uci() if self.board.move_stack else None
            )
            self.latest_eval_cp = self._eval_board()
            self.state_revision += 1
            self._cancel_stale_analysis()
            return True

    def is_game_over(self):
        with self.lock:
            return self.board.is_game_over(claim_draw=True) or bool(self.flagged_loser)

    def _stockfish_engine_locked(self):
        engine = self.stockfish_engine
        if engine is not None:
            return engine
        import chess.engine
        binary = stockfish_binary()
        if not binary:
            raise FileNotFoundError("Stockfish binary not found")
        engine = chess.engine.SimpleEngine.popen_uci(binary)
        self.stockfish_engine = engine
        return engine

    def _stockfish_play(self, board, depth, movetime, root_moves=None,
                        cancel_event=None):
        import chess.engine
        if int(movetime or 0) > 0:
            limit = chess.engine.Limit(
                time=max(0.01, min(60.0, int(movetime) / 1000.0)),
                depth=max(1, min(50, int(depth or 1))))
        else:
            limit = chess.engine.Limit(depth=max(1, min(50, int(depth or 1))))
        with self.stockfish_lock:
            engine = self._stockfish_engine_locked()
            options = {"info": chess.engine.INFO_ALL}
            if root_moves is not None:
                options["root_moves"] = root_moves
            if cancel_event is None:
                return engine.play(board, limit, **options)
            if cancel_event.is_set():
                return None
            manager = engine.analysis(board, limit, **options)
            analysis = manager.__enter__()
            watcher_done = threading.Event()

            def stop_analysis_on_position_change():
                while not watcher_done.wait(0.03):
                    if cancel_event.is_set():
                        try:
                            analysis.stop()
                        except Exception:
                            pass
                        return

            watcher = threading.Thread(target=stop_analysis_on_position_change,
                                       daemon=True)
            watcher.start()
            last_info = {}
            try:
                for update in analysis:
                    last_info.update(dict(update or {}))
                    if cancel_event.is_set():
                        try:
                            analysis.stop()
                        except Exception:
                            pass
                        break
                result = analysis.wait()
            finally:
                watcher_done.set()
                watcher.join(timeout=1.0)
                manager.__exit__(None, None, None)
            if cancel_event.is_set():
                return None
            if result is not None:
                result_info = dict(getattr(result, "info", {}) or {})
                result_info.update(last_info)
                class SearchResult:
                    pass
                wrapped = SearchResult()
                wrapped.move = result.move
                wrapped.ponder = result.ponder
                wrapped.info = result_info
                return wrapped
            return None

    def _eval_board(self):
        if SAFE_STOCKFISH_ONLY:
            try:
                import chess.engine
                with self.stockfish_lock:
                    engine = self._stockfish_engine_locked()
                    info = engine.analyse(self.board, chess.engine.Limit(time=0.03))
                score = info.get("score")
                return score.pov(chess.WHITE).score(mate_score=100000) if score else 0
            except Exception:
                return 0
        try:
            chosen = self.white_model_path if self.board.turn == chess.WHITE else self.black_model_path
            if is_llm_identifier(chosen):
                return self.latest_eval_cp
            eng = self.get_engine(chosen)
            if not is_nnue_engine(eng):
                return 0
            score = eng.evaluator.evaluate(self.board)
            return score if self.board.turn == chess.WHITE else -score
        except Exception:
            return 0

    def _fallback_ai_move(self, board_copy, model_name, reason=""):
        legal = list(board_copy.legal_moves)
        if not legal:
            return None, 0, {"depth": 0, "nodes": 0, "nps": 0, "error": reason}, "", False, model_name, 0.0
        try:
            from engine.repetition_guard import move_risks
            non_repeating = []
            for candidate in legal:
                risks = move_risks(board_copy, candidate)
                if not risks.get("repetition_risk") \
                        and not risks.get("cycle_risk") \
                        and not risks.get("shuffle_risk"):
                    non_repeating.append(candidate)
            if non_repeating:
                legal = non_repeating
        except Exception:
            pass

        chosen_path = self.white_model_path if board_copy.turn == chess.WHITE else self.black_model_path
        evaluator = None
        try:
            eng = self.get_engine(chosen_path)
            evaluator = eng.evaluator if is_nnue_engine(eng) else None
        except Exception:
            evaluator = None

        piece_values = {
            chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000,
        }
        best_move = legal[0]
        best_key = (-10**12, -10**12, -10**12)
        for mv in legal:
            capture_value = 0
            victim = board_copy.piece_at(mv.to_square)
            if victim is not None:
                capture_value = piece_values.get(victim.piece_type, 0)
            promo_value = piece_values.get(mv.promotion, 0) if mv.promotion else 0
            gives_check = int(board_copy.gives_check(mv))
            mate = 0
            eval_after = 0
            board_copy.push(mv)
            try:
                if board_copy.is_checkmate():
                    mate = 10**9
                elif evaluator is not None:
                    try:
                        raw = int(evaluator.evaluate(board_copy))
                        eval_after = raw if board_copy.turn == chess.BLACK else -raw
                    except Exception:
                        eval_after = 0
            finally:
                board_copy.pop()

            key = (mate + gives_check * 200000 + capture_value * 100 + promo_value * 10 + eval_after, gives_check, capture_value + promo_value)
            if key > best_key:
                best_key = key
                best_move = mv

        move = best_move
        with self.lock:
            if self.board.fen() != board_copy.fen():
                return None, 0, {"depth": 0, "nodes": 0, "nps": 0,
                                "position_changed": True}, "", False, model_name, 0.0
            san = self.board.san(move)
            is_capture = self.board.is_capture(move)
            self.board.push(move)
            self.move_history_san.append(san)
            self.last_move_uci = move.uci()
            self._note_applied_actor_locked("site_opponent")
            self.latest_eval_cp = self._eval_board()
            self.state_revision += 1
            self._cancel_stale_analysis()
        print(f"[ENGINE] Fallback legal move {move.uci()} used ({reason}) "
              f"- model {model_name} did NOT produce this move")
        return (move.uci(), 0,
                {"depth": 0, "nodes": 1, "nps": 0, "fallback": True,
                 "error": reason},
                move.uci(), is_capture, model_name, 0.0)

    def _engine_failure(self, model_name, reason, board_copy):
        # Handle a failed AI move.
        #
        # With fallbacks disabled (default; the ONLY mode allowed in an
        # official benchmark) this RAISES a ModelError naming the exact stage
        # that failed, so the tournament records the game as ERROR/INVALID and
        # the UI shows the real reason. It never invents a move for the model.
        from arena.model import ModelError
        self.last_error = {
            "model": model_name,
            "stage": reason.split(":", 1)[0] or "engine",
            "reason": reason,
            "fen": board_copy.fen() if board_copy is not None else None,
        }
        if self.allow_fallback:
            return self._fallback_ai_move(board_copy, model_name, reason)
        raise ModelError(
            model_name or "unknown model",
            stage=reason.split(":", 1)[0] or "engine",
        )

    def _compute_stockfish_move(self, board_copy, start_revision, depth,
                                movetime, model_name, commit_guard,
                                cancel_event=None, actor="site_opponent"):
        started = time.perf_counter()
        try:
            result = self._stockfish_play(board_copy, depth, movetime,
                                          cancel_event=cancel_event)
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                return None, 0, {"depth": 0, "nodes": 0, "nps": 0,
                                 "position_changed": True}, "", False, model_name, 0.0
            return None, 0, {"depth": 0, "nodes": 0, "nps": 0,
                             "error": f"stockfish_error:{type(exc).__name__}"}, "", False, model_name, 0.0
        if result is None:
            return None, 0, {"depth": 0, "nodes": 0, "nps": 0,
                             "position_changed": bool(cancel_event and cancel_event.is_set())}, "", False, model_name, 0.0
        best_move = result.move
        info = result.info or {}
        score_obj = info.get("score")
        score = score_obj.pov(board_copy.turn).score(mate_score=100000) if score_obj else None
        original_move = best_move
        cycle_guard = None
        if best_move is not None and best_move in board_copy.legal_moves:
            try:
                from engine.repetition_guard import move_risks
                risks = move_risks(board_copy, best_move)
                if risks.get("repetition_risk") or risks.get("cycle_risk") or risks.get("shuffle_risk"):
                    safe_moves = []
                    for candidate in board_copy.legal_moves:
                        candidate_risks = move_risks(board_copy, candidate)
                        if not candidate_risks.get("repetition_risk") \
                                and not candidate_risks.get("cycle_risk") \
                                and not candidate_risks.get("shuffle_risk"):
                            safe_moves.append(candidate)
                    if safe_moves:
                        try:
                            alternative = self._stockfish_play(
                                board_copy, depth, movetime, root_moves=safe_moves,
                                cancel_event=cancel_event)
                            alternative_move = alternative.move
                            alternative_info = alternative.info or {}
                            alternative_score_obj = alternative_info.get("score")
                            alternative_score = (
                                alternative_score_obj.pov(board_copy.turn).score(mate_score=100000)
                                if alternative_score_obj else None)
                            score_drop = (
                                score - alternative_score
                                if score is not None and alternative_score is not None
                                else 0)
                            if alternative_move in safe_moves and score_drop <= 900:
                                best_move = alternative_move
                                info = alternative_info
                                score = alternative_score
                                cycle_guard = "avoided"
                            else:
                                cycle_guard = "kept_eval_or_legality"
                        except Exception as exc:
                            cycle_guard = f"retry_failed:{type(exc).__name__}"
                    else:
                        cycle_guard = "no_non_cycling_move"
            except Exception as exc:
                cycle_guard = f"check_failed:{type(exc).__name__}"
        score = score if score is not None else 0
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
        stats = {
            "depth": int(info.get("depth", 0) or 0),
            "depth_target": max(1, min(50, int(depth or 1))),
            "depth_target_reached": int(info.get("depth", 0) or 0) >= max(1, min(50, int(depth or 1))),
            "nodes": int(info.get("nodes", 0) or 0),
            "nps": int(info.get("nps", 0) or 0),
            "search_budget_ms": int(movetime or 0),
            "think_time_ms": elapsed_ms,
            "avg_time_ms": elapsed_ms,
        }
        if cycle_guard is not None:
            stats["cycle_guard"] = cycle_guard
            stats["cycle_guard_move"] = original_move.uci()
        pv = info.get("pv") or ([best_move] if best_move else [])
        pv_str = " ".join(move.uci() for move in pv)
        if best_move is None or best_move not in board_copy.legal_moves:
            if cancel_event is not None and cancel_event.is_set():
                stats["position_changed"] = True
            return None, score, stats, pv_str, False, model_name, elapsed_ms
        with self.lock:
            if (self.state_revision != start_revision or self.board.fen() != board_copy.fen()
                    or (commit_guard is not None and not commit_guard())):
                stats["position_changed"] = True
                return None, score, stats, pv_str, False, model_name, elapsed_ms
            san = self.board.san(best_move)
            is_capture = self.board.is_capture(best_move)
            mover = "white" if self.board.turn == chess.WHITE else "black"
            if not self._clock_consume_locked(mover):
                return None, score, stats, pv_str, False, model_name, elapsed_ms
            self.board.push(best_move)
            self.move_history_san.append(san)
            self.last_move_uci = best_move.uci()
            self._note_applied_actor_locked(actor)
            self.latest_eval_cp = score if board_copy.turn == chess.WHITE else -score
            self.state_revision += 1
            self._clock_restart_locked()
            if self.board.is_game_over(claim_draw=True):
                if self.game_end_time is None and self.game_start_time is not None:
                    self.game_end_time = time.perf_counter()
                if self.game_start_time is not None and self.game_end_time is not None:
                    self.game_duration_sec = round(self.game_end_time - self.game_start_time, 2)
                self._maybe_archive()
        self.last_error = None
        return best_move.uci(), score, stats, pv_str, is_capture, model_name, elapsed_ms

    def _compute_registry_adapter_move(self, model_identifier, board_copy,
                                       start_revision, model_name, commit_guard,
                                       actor="site_opponent"):
        started = time.perf_counter()
        try:
            from arena.registry import get_registry, resolve_adapter
            adapter = get_registry().get(model_identifier)
            if adapter is None:
                adapter, _ = resolve_adapter(model_identifier)
            if adapter is None:
                raise RuntimeError(f"unknown model: {model_identifier}")
            provider = str(getattr(adapter, "provider", "unknown"))
            if provider not in ("ollama", "huggingface"):
                raise RuntimeError(f"unsupported game provider: {provider}")
            with _WEB_ADAPTER_LOCKS_LOCK:
                adapter_lock = _WEB_ADAPTER_LOCKS.setdefault(
                    model_identifier, threading.RLock())
            with adapter_lock:
                if not getattr(adapter, "ready", False):
                    if provider == "huggingface":
                        adapter.ensure_ready()
                    else:
                        if not adapter.is_installed():
                            try:
                                from config import AUTO_PREPARE_OLLAMA
                            except Exception:
                                AUTO_PREPARE_OLLAMA = True
                            if not AUTO_PREPARE_OLLAMA:
                                raise RuntimeError(
                                    f"Ollama model is not installed: {adapter.ollama_model}")
                            adapter.pull()
                        adapter.load()
                from arena.model import assert_legal
                best_move = assert_legal(board_copy, adapter.predict_move(board_copy))
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            score = int(getattr(adapter, "last_score_cp", 0) or 0)
            stats = {"depth": 1, "nodes": 1, "nps": 0,
                     "think_time_ms": elapsed_ms, "avg_time_ms": elapsed_ms,
                     "provider": provider}
            with self.lock:
                if (self.state_revision != start_revision
                        or self.board.fen() != board_copy.fen()
                        or (commit_guard is not None and not commit_guard())):
                    stats["position_changed"] = True
                    return None, 0, stats, "", False, model_name, elapsed_ms
                san = self.board.san(best_move)
                is_capture = self.board.is_capture(best_move)
                mover = "white" if self.board.turn == chess.WHITE else "black"
                if not self._clock_consume_locked(mover):
                    return None, 0, stats, "", False, model_name, elapsed_ms
                if self.game_start_time is None:
                    self.game_start_time = time.perf_counter()
                    self.game_start_wall = time.time()
                self.board.push(best_move)
                self.move_history_san.append(san)
                self.last_move_uci = best_move.uci()
                self._note_applied_actor_locked(actor)
                self.latest_eval_cp = score if board_copy.turn == chess.WHITE else -score
                self.state_revision += 1
                self._clock_restart_locked()
                if self.board.is_game_over(claim_draw=True):
                    if self.game_end_time is None and self.game_start_time is not None:
                        self.game_end_time = time.perf_counter()
                    if self.game_start_time is not None and self.game_end_time is not None:
                        self.game_duration_sec = round(
                            self.game_end_time - self.game_start_time, 2)
                    self._maybe_archive()
            self.last_error = None
            return (best_move.uci(), score, stats, best_move.uci(),
                    is_capture, model_name, elapsed_ms)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.last_error = {"model": model_name, "error": error}
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            return (None, 0, {"depth": 0, "nodes": 0, "nps": 0,
                              "provider_error": error}, "", False,
                    model_name, elapsed_ms)

    def compute_ai_move(self, depth=5, movetime=100, model_path=None,
                        commit_guard=None, depth_scaled=False,
                        actor="site_opponent"):
        try:
            depth = max(1, min(50, int(depth)))
        except (TypeError, ValueError):
            depth = 5
        if model_path:
            try:
                model_display_name(model_path)
            except Exception:
                return None, 0, {"depth": 0, "nodes": 0, "nps": 0,
                                 "error": "model_not_found"}, "", False, str(model_path), 0.0
        with self.lock:
            if self.board.is_game_over(claim_draw=True) or (commit_guard is not None and not commit_guard()):
                return None, 0, {}, [], False, "", 0.0
            chosen_path = model_path or (self.white_model_path if self.board.turn == chess.WHITE else self.black_model_path)
            start_revision = self.state_revision












            board_copy = self.board.copy(stack=True)
            model_name = model_display_name(chosen_path)

        if depth_scaled and not is_llm_identifier(chosen_path) \
                and not (isinstance(chosen_path, str)
                         and chosen_path.startswith(("hf:", "ollama:"))):
            movetime = search_budget_for_depth(depth, movetime)

        if is_stockfish_identifier(chosen_path):
            cancel_event = threading.Event()
            if not self._begin_analysis(cancel_event, start_revision,
                                         board_copy.fen()):
                return None, 0, {"depth": 0, "nodes": 0, "nps": 0,
                                 "position_changed": True}, "", False, model_name, 0.0
            try:
                return self._compute_stockfish_move(
                    board_copy, start_revision, depth, movetime, model_name,
                    commit_guard, cancel_event=cancel_event, actor=actor)
            finally:
                self._end_analysis(cancel_event)

        if SAFE_STOCKFISH_ONLY:
            return (None, 0, {"depth": 0, "nodes": 0, "nps": 0,
                              "error": "pytorch_blocked_by_application_control"},
                    "", False, model_name, 0.0)

        if isinstance(chosen_path, str) and chosen_path.startswith(("hf:", "ollama:")):
            return self._compute_registry_adapter_move(
                chosen_path, board_copy, start_revision, model_name,
                commit_guard, actor=actor)

        if is_llm_identifier(chosen_path):
            from engine.llm_evaluate import LLMEvaluator
            try:
                evaluator = LLMEvaluator(llm_key_from_identifier(chosen_path))
                t0 = time.perf_counter()
                                                                             
                                                                            
                                                               
                best_move = evaluator.pick_move(
                    board_copy, strict=not self.allow_fallback)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                score = evaluator.last_score_cp
            except Exception as exc:
                print(f"[INFERENCE] Ollama error for {model_name}: {exc}")
                return self._engine_failure(
                    model_name, f"ollama_error:{type(exc).__name__}", board_copy)
            if best_move is None:
                                                                              
                                                                        
                return self._engine_failure(
                    model_name, "llm_no_move:ollama", board_copy)
            from arena.model import assert_legal
            best_move = assert_legal(board_copy, best_move)
            with self.lock:
                if (self.state_revision != start_revision or self.board.fen() != board_copy.fen()
                        or (commit_guard is not None and not commit_guard())):
                    return None, 0, {"depth": 1, "nodes": 1, "nps": 0,
                                    "position_changed": True}, "", False, model_name, round(elapsed_ms, 1)
                san = self.board.san(best_move)
                is_capture = self.board.is_capture(best_move)
                mover = "white" if self.board.turn == chess.WHITE else "black"
                if not self._clock_consume_locked(mover):
                    return None, 0, {"depth": 1, "nodes": 1, "nps": 0}, "", False, model_name, round(elapsed_ms, 1)
                self.board.push(best_move)
                self.move_history_san.append(san)
                self.last_move_uci = best_move.uci()
                self._note_applied_actor_locked(actor)
                self.latest_eval_cp = -score if self.board.turn == chess.BLACK else score
                self.state_revision += 1
                self._clock_restart_locked()
                if self.board.is_game_over(claim_draw=True):
                    if self.game_end_time is None and self.game_start_time is not None:
                        self.game_end_time = time.perf_counter()
                    if self.game_start_time is not None and self.game_end_time is not None:
                        self.game_duration_sec = round(self.game_end_time - self.game_start_time, 2)
            stats = {"depth": 1, "nodes": 1, "nps": 0, "think_time_ms": round(elapsed_ms, 1), "avg_time_ms": round(elapsed_ms, 1)}
            return best_move.uci(), score, stats, best_move.uci(), is_capture, model_name, round(elapsed_ms, 1)

        cancel_event = threading.Event()
        limits = resolve_search_limits(chosen_path, depth, movetime,
                                       depth_scaled=depth_scaled)
        try:
            limits.model_path = chosen_path
            limits.is_v8 = bool(is_deep_model_path(chosen_path))
        except Exception:
            pass
        stats_dict = {"depth": 0, "depth_target": int(limits.depth or depth),
                      "depth_target_reached": False,
                      "search_budget_ms": int(limits.movetime or 0),
                      "nodes": 0, "nps": 0}
        with _NNUE_DEVICE_TRANSITION_LOCK:
            if _NNUE_DEVICE_TRANSITION.is_set():
                stats_dict["position_changed"] = True
                stats_dict["error"] = "nnue_device_transition"
                return None, 0, stats_dict, "", False, model_name, 0.0
            engine = self.get_engine(chosen_path)
            if not is_nnue_engine(engine):
                engine_unavailable = True
            else:
                engine_unavailable = False
                try:
                    engine.searcher.model_path = engine.model_path
                except Exception:
                    pass
                if not self._begin_analysis(
                        cancel_event, start_revision, board_copy.fen(),
                        device_sensitive=True):
                    stats_dict["position_changed"] = True
                    return None, 0, stats_dict, "", False, model_name, 0.0
        if engine_unavailable:
            print(f"[ENGINE] engine unavailable for {model_name} "
                  f"({chosen_path}); refusing to substitute a move")
            return self._engine_failure(
                model_name, "engine_unavailable", board_copy)
        limits.cancel_event = cancel_event
        pv_list = []

        def _progress(info):
            stats_dict["depth"] = info.get("depth", 0)
            stats_dict["nodes"] = info.get("nodes", 0)
            stats_dict["nps"] = info.get("nps", 0)
            stats_dict["tt_hits"] = info.get("tt_hits", 0)
            stats_dict["cutoffs"] = info.get("cutoffs", 0)
            pv_list.clear()
            pv_list.extend(info.get("pv", []))

        t0 = time.perf_counter()
        with self.lock:
            if self.game_start_time is None:
                self.game_start_time = t0
                self.game_start_wall = time.time()

        try:
            try:
                from engine.v8_engine import V8Engine
                with engine.search_lock:
                    analysis = V8Engine(
                        engine.searcher, model_path=chosen_path,
                        log=lambda m: print(f"[compute_ai_move] {m}")).analyze(
                            board_copy, limits, progress_cb=_progress)
            finally:
                self._end_analysis(cancel_event)
            best_move, score, pv = (analysis.best_move, analysis.score,
                                    analysis.pv)
            veto_log = analysis.veto_log
            if analysis.stalled:
                print(f"[compute_ai_move] [SEARCH] SEARCH STALLED "
                      f"— kept best so far ({best_move})")
            for line in veto_log:
                print(f"[compute_ai_move] {line}")
            if is_deep_model_path(chosen_path):
                                                                      
                                                                  
                                                                     
                                                                         
                try:
                    stats_dict["v8"] = True
                    stats_dict["eval_cache_hits"] = int(
                        getattr(engine.searcher, "_eval_cache_hits", 0))
                    stats_dict["best_line"] = " ".join(
                        m.uci() for m in (pv or ([] if best_move is None else [best_move])))
                    for line in veto_log:
                                                                   
                                                              
                        if line.startswith(("thinking:", "v8_thinking:")):
                            stats_dict["v8_thinking"] = line.split(
                                ":", 1)[1].strip()
                            for chunk in stats_dict["v8_thinking"].split(","):
                                if "=" in chunk:
                                    k, v = chunk.strip().split("=", 1)
                                    k = k.strip()
                                    if k in ("candidates", "variations",
                                             "rep_rejected", "blunders_rejected"):
                                        try:
                                            stats_dict[k] = int(v.strip())
                                        except Exception:
                                            pass
                            break
                except Exception:
                    pass
        except Exception as e:
            import traceback as _tb
            print(f"[ERROR] Search error for {model_name}: {e}")
            _tb.print_exc()
            return self._engine_failure(
                model_name, f"search_error:{type(e).__name__}", board_copy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats_dict["think_time_ms"] = round(elapsed_ms, 1)
        stats_dict["avg_time_ms"] = 0.0
        stats_dict["depth_target_reached"] = int(stats_dict.get("depth", 0) or 0) >= int(stats_dict.get("depth_target", 0) or 0)
        if best_move is None or best_move not in board_copy.legal_moves:
                                                                            
            return self._engine_failure(
                model_name, "search_no_legal_move", board_copy)

        with self.lock:
            if (cancel_event.is_set()
                        or self.state_revision != start_revision
                        or self.board.fen() != board_copy.fen()
                        or (commit_guard is not None and not commit_guard())):
                stats_dict["position_changed"] = True
                return None, 0, stats_dict, "", False, model_name, round(elapsed_ms, 1)
            san = self.board.san(best_move)
            is_capture = self.board.is_capture(best_move)
            mover = "white" if self.board.turn == chess.WHITE else "black"
            if not self._clock_consume_locked(mover):
                return None, 0, stats_dict, "", False, model_name, round(elapsed_ms, 1)
            self.board.push(best_move)
            self.move_history_san.append(san)
            self.last_move_uci = best_move.uci()
            self._note_applied_actor_locked(actor)
            self.latest_eval_cp = score if self.board.turn == chess.BLACK else -score
            self.state_revision += 1
            self._clock_restart_locked()
            if self.board.is_game_over(claim_draw=True):
                if self.game_end_time is None and self.game_start_time is not None:
                    self.game_end_time = time.perf_counter()
                if self.game_start_time is not None and self.game_end_time is not None:
                    self.game_duration_sec = round(self.game_end_time - self.game_start_time, 2)
                self._maybe_archive()

        try:
            session_id = get_active_auto_play_session()
            move_stats = stats_tracker.record_move(
                chosen_path, elapsed_ms,
                nodes=stats_dict.get("nodes", 0),
                depth=stats_dict.get("depth", 0),
                nps=stats_dict.get("nps", 0), session_id=session_id)
            stats_dict["avg_time_ms"] = round(
                float(move_stats.get("avg_time_ms", 0.0) or 0.0), 1)
        except Exception:
            pass
        self.last_error = None
        pv_str = " ".join(m.uci() for m in pv) if pv else best_move.uci()
        return best_move.uci(), score, stats_dict, pv_str, is_capture, model_name, round(elapsed_ms, 1)

    def get_hint(self, depth=4, movetime=100, model_path=None):
        with self.lock:
            if self.board.is_game_over(claim_draw=True):
                return None, "", 0, "", ""
            chosen_path = model_path or self.white_model_path
            board_copy = self.board.copy(stack=True)
            try:
                model_name = model_display_name(chosen_path)
            except Exception:
                return None, "", 0, "", str(model_path or chosen_path)
        if is_stockfish_identifier(chosen_path):
            try:
                result = self._stockfish_play(board_copy, depth, movetime)
                best_move = result.move
                info = result.info or {}
                score_obj = info.get("score")
                score = score_obj.pov(board_copy.turn).score(mate_score=100000) if score_obj else 0
                pv = info.get("pv") or ([best_move] if best_move else [])
                pv_str = " ".join(move.uci() for move in pv)
                return (best_move.uci() if best_move else None,
                        board_copy.san(best_move) if best_move else "",
                        score, pv_str, model_name)
            except Exception:
                return None, "", 0, "", model_name
        if is_llm_identifier(chosen_path):
            from engine.llm_evaluate import LLMEvaluator
            try:
                evaluator = LLMEvaluator(llm_key_from_identifier(chosen_path))
                best_move = evaluator.pick_move(board_copy)
                score = evaluator.last_score_cp
            except Exception as exc:
                print(f"[get_hint] Ollama error: {exc}")
                return None, "", 0, "", model_name
            san = board_copy.san(best_move) if best_move else ""
            return (best_move.uci() if best_move else None), san, score, (best_move.uci() if best_move else ""), model_name
        if isinstance(chosen_path, str) and chosen_path.startswith(("hf:", "ollama:")):
            try:
                from arena.model import assert_legal
                from arena.registry import get_registry, resolve_adapter
                adapter = get_registry().get(chosen_path)
                if adapter is None:
                    adapter, _ = resolve_adapter(chosen_path)
                if adapter is None:
                    raise RuntimeError(f"unknown model: {chosen_path}")
                provider = str(getattr(adapter, "provider", "unknown"))
                with _WEB_ADAPTER_LOCKS_LOCK:
                    adapter_lock = _WEB_ADAPTER_LOCKS.setdefault(
                        chosen_path, threading.RLock())
                with adapter_lock:
                    if not getattr(adapter, "ready", False):
                        if provider == "huggingface":
                            adapter.ensure_ready()
                        elif provider == "ollama":
                            if not adapter.is_installed():
                                try:
                                    from config import AUTO_PREPARE_OLLAMA
                                except Exception:
                                    AUTO_PREPARE_OLLAMA = True
                                if not AUTO_PREPARE_OLLAMA:
                                    raise RuntimeError(
                                        f"Ollama model is not installed: {adapter.ollama_model}")
                                adapter.pull()
                            adapter.load()
                        else:
                            raise RuntimeError(f"unsupported game provider: {provider}")
                    best_move = assert_legal(
                        board_copy, adapter.predict_move(board_copy))
                score = int(getattr(adapter, "last_score_cp", 0) or 0)
                return (best_move.uci(), board_copy.san(best_move), score,
                        best_move.uci(), model_name)
            except Exception as exc:
                print(f"[get_hint] model error for {model_name}: {exc}")
                return None, "", 0, "", model_name
        engine = self.get_engine(chosen_path)
        if not is_nnue_engine(engine):
            return None, "", 0, "", model_name
        limits = SearchLimits(depth=depth, movetime=movetime)
        try:
            from engine.v8_engine import V8Engine
            with engine.search_lock:
                analysis = V8Engine(
                    engine.searcher, model_path=chosen_path,
                    log=lambda m: print(f"[get_hint] {m}")).analyze(
                        board_copy, limits)
            best_move, score, pv, veto_log = (
                analysis.best_move, analysis.score, analysis.pv,
                analysis.veto_log)
            for line in veto_log:
                print(f"[get_hint] {line}")
        except Exception as e:
            print(f"[get_hint] Search error: {e}")
            return None, "", 0, "", model_name
        if best_move is None:
            legal = list(board_copy.legal_moves)
            if legal:
                best_move = legal[0]
        san = board_copy.san(best_move) if best_move else ""
        pv_str = " ".join(m.uci() for m in pv) if pv else (best_move.uci() if best_move else "")
        return (best_move.uci() if best_move else None), san, score, pv_str, model_name

    def get_captured_and_material(self):
        starting_counts = {
            chess.PAWN: 8,
            chess.KNIGHT: 2,
            chess.BISHOP: 2,
            chess.ROOK: 2,
            chess.QUEEN: 1,
        }
        white_captured = []
        black_captured = []
        white_mat = 0
        black_mat = 0

        for pt, start_cnt in starting_counts.items():
            w_cnt = len(self.board.pieces(pt, chess.WHITE))
            b_cnt = len(self.board.pieces(pt, chess.BLACK))

            white_mat += w_cnt * PIECE_VALUES[pt]
            black_mat += b_cnt * PIECE_VALUES[pt]

            for _ in range(start_cnt - b_cnt):
                white_captured.append(PIECE_SYMBOLS[(pt, chess.BLACK)])
            for _ in range(start_cnt - w_cnt):
                black_captured.append(PIECE_SYMBOLS[(pt, chess.WHITE)])

        return {
            "white": white_captured,
            "black": black_captured,
        }, (white_mat - black_mat)

    def to_dict(self, include_models=False):
        with self.lock:
            turn_str = "white" if self.board.turn == chess.WHITE else "black"
            timer_view = self._clock_view_locked()
            flagged = timer_view.get("flagged")
            is_over = self.board.is_game_over(claim_draw=True) or bool(flagged)
            termination = None
            winner = None
            winner_title = None
            if flagged:
                winner = "black" if flagged == "white" else "white"
                winner_title = "Победили Чёрные" if winner == "black" else "Победили Белые"
                loser_title = "белых" if flagged == "white" else "чёрных"
                termination = f"Флаг! Время {loser_title} вышло — {winner_title.lower()}"
            elif is_over:
                outcome = self.board.outcome(claim_draw=True)
                if outcome:
                    if outcome.winner == chess.WHITE:
                        winner = "white"
                        winner_title = "Победили Белые"
                    elif outcome.winner == chess.BLACK:
                        winner = "black"
                        winner_title = "Победили Чёрные"
                    else:
                        winner = "draw"
                        winner_title = "Ничья"

                    if outcome.termination == chess.Termination.CHECKMATE:
                        termination = f"Мат! {winner_title}"
                    elif outcome.termination == chess.Termination.STALEMATE:
                        termination = "Пат (Ничья)"
                    elif outcome.termination == chess.Termination.INSUFFICIENT_MATERIAL:
                        termination = "Ничья (Недостаточно материала)"
                    elif outcome.termination == chess.Termination.THREEFOLD_REPETITION:
                        termination = "Ничья (Троекратное повторение позиции)"
                    elif outcome.termination == chess.Termination.FIFTY_MOVES:
                        termination = "Ничья (Правило 50 ходов)"
                    elif outcome.termination == chess.Termination.FIVEFOLD_REPETITION:
                        termination = "Ничья (Пятикратное повторение позиции)"
                    elif outcome.termination == chess.Termination.SEVENTYFIVE_MOVES:
                        termination = "Ничья (Правило 75 ходов)"
                    else:
                        termination = f"Игра окончена: {winner_title}"
                else:
                    termination = "Игра окончена"

            # Live repetition status (§23): informational only. Human
            # games keep standard chess rules (threefold still ends THEM);
            # only benchmark-like loops continue past repetitions.
            try:
                from engine.repetition_manager import occurrence_of
                rep_occurrences = int(occurrence_of(self.board))
            except Exception:
                rep_occurrences = 1
            if rep_occurrences >= 3:
                rep_cycle_risk = "HIGH"
            elif rep_occurrences == 2:
                rep_cycle_risk = "MEDIUM"
            else:
                rep_cycle_risk = "LOW"

            king_sq = None
            if self.board.is_check():
                king_idx = self.board.king(self.board.turn)
                if king_idx is not None:
                    king_sq = chess.square_name(king_idx)

            if is_over:
                if self.game_end_time is None and self.game_start_time is not None:
                    self.game_end_time = time.perf_counter()
                if self.game_start_time is not None and self.game_end_time is not None:
                    self.game_duration_sec = round(self.game_end_time - self.game_start_time, 2)
            elif self.game_start_time is not None:
                self.game_duration_sec = round(time.perf_counter() - self.game_start_time, 2)
            else:
                self.game_duration_sec = 0.0

            dur = self.game_duration_sec
            if dur <= 0:
                duration_text = "0.0 сек"
            elif dur < 60:
                duration_text = f"{dur:.1f} сек"
            else:
                mins = int(dur // 60)
                rem = dur % 60
                duration_text = f"{mins} мин {rem:.1f} сек"

            captured, mat_bal = self.get_captured_and_material()

            white_rel = model_identifier_for_display(self.white_model_path)
            black_rel = model_identifier_for_display(self.black_model_path)

            return {
                "fen": self.board.fen(),
                "turn": turn_str,
                "is_game_over": is_over,
                "winner": winner,
                "winner_title": winner_title,
                "game_duration_sec": self.game_duration_sec,
                "game_duration_text": duration_text,
                # Wall-clock anchors (§13-15, §19): game_start_wall is epoch
                # sec of the first move; reconnect computes elapsed from it.
                "game_start_time": self.game_start_wall,
                "game_start_wall": self.game_start_wall,
                "is_check": self.board.is_check(),
                "is_checkmate": self.board.is_checkmate(),
                "is_stalemate": self.board.is_stalemate(),
                "king_square": king_sq,
                "termination": termination,
                "legal_moves": [m.uci() for m in self.board.legal_moves],
                "move_history": list(self.move_history_san),
                "last_move": self.last_move_uci,
                "last_actor": getattr(self, "last_actor", None),
                "last_move_at": float(getattr(self, "last_move_at", 0.0) or 0.0),
                "captured": captured,
                "material_balance": mat_bal,
                "eval": self.latest_eval_cp,
                "revision": self.state_revision,
                "server_revision": self.state_revision,
                "session_token": getattr(self, "session_token", ""),
                "white_model": white_rel,
                "black_model": black_rel,
                "available_models": list_available_models() if include_models else [],
                "repetition": {
                    "occurrences": rep_occurrences,
                    "cycle_risk": rep_cycle_risk,
                    "anti_repetition": "ACTIVE",
                    "threefold_detected": bool(rep_occurrences >= 3),
                },
                "timer": timer_view,
            }


class GameManager:
    """Manages an unlimited number of independent concurrent chess games."""
    def __init__(self):
        self.lock = threading.Lock()
        self.games = {}
        self.default_game = ChessGameState()
        self.default_game.name = "Игра 1 (Основная)"
        self.games["default"] = self.default_game
        self._counter = 1

    def get_game(self, game_id=None):
        with self.lock:
            if not game_id or game_id == "default":
                return self.games.get("default", self.default_game)
            if game_id not in self.games:
                g = ChessGameState()
                self._counter += 1
                g.name = f"Игра #{self._counter}"
                self.games[game_id] = g
            return self.games[game_id]

    def create_game(self, name=None, white_model=None, black_model=None):
        with self.lock:
            self._counter += 1
            gid = f"game_{self._counter}"
            g = ChessGameState()
            if white_model or black_model:
                g.set_models(white_model=white_model, black_model=black_model)
            g.name = name if name else f"Игра #{self._counter}"
            self.games[gid] = g
            return gid, g

    def delete_game(self, game_id):
        with self.lock:
            if game_id and game_id != "default" and game_id in self.games:
                try:
                    game = self.games.get(game_id)
                    paths = set()
                    try:
                        for key in list(getattr(game, "engines", {}) or {}):
                            try:
                                if isinstance(key, tuple) and len(key) == 2:
                                    paths.add(key[1])
                                elif isinstance(key, str):
                                    paths.add(os.path.normpath(key))
                            except Exception:
                                continue
                    except Exception:
                        pass
                    try:
                        for attr in ("white_model_path", "black_model_path"):
                            p = getattr(game, attr, None)
                            if p and not is_llm_identifier(p):
                                try:
                                    paths.add(os.path.normpath(resolve_model_file(p)))
                                except Exception:
                                    pass
                    except Exception:
                        pass
                    for p in paths:
                        try:
                            ENGINE_POOL.release(p, owner=game_id)
                        except Exception:
                            continue
                    try:
                        ENGINE_POOL.release(owner=game_id)
                    except Exception:
                        pass
                except Exception:
                    pass
                del self.games[game_id]
                return True
            return False

    def clear_non_default_games(self):
        with self.lock:
            ids = [gid for gid in self.games if gid != "default"]
            for gid in ids:
                del self.games[gid]
            return len(ids)

    def clear_all_games(self):
        """Reset the main game and remove every secondary game atomically."""
        with self.lock:
            removed = max(0, len(self.games) - 1)
            default = self.default_game
            with default.lock:
                default.board = chess.Board()
                default.move_history_san.clear()
                default.last_move_uci = None
                default.game_start_time = None
                default.game_start_wall = None
                default.game_end_time = None
                default.game_duration_sec = 0.0
                default.state_revision += 1
                default._cancel_stale_analysis()
                default.latest_eval_cp = 0
                default.engines.clear()
                default.critics.clear()
                default.local_engines.clear()
            self.games = {"default": default}
            try:
                ENGINE_POOL.release()
            except Exception:
                pass
            return removed

    def list_games(self):
        with self.lock:
            items = []
            for gid, g in list(self.games.items()):
                w_rel = model_identifier_for_display(g.white_model_path)
                b_rel = model_identifier_for_display(g.black_model_path)
                items.append({
                    "id": gid,
                    "name": getattr(g, "name", "Игра 1 (Основная)" if gid == "default" else gid),
                    "moves": len(g.move_history_san),
                    "is_game_over": g.board.is_game_over(claim_draw=True),
                    "turn": "white" if g.board.turn == chess.WHITE else "black",
                    "white_model": w_rel,
                    "black_model": b_rel,
                    "duration_text": getattr(g, "game_duration_text", "0.0 сек") if hasattr(g, "game_duration_text") else "0.0 сек",
                    "revision": getattr(g, "state_revision", 0),
                    "server_revision": getattr(g, "state_revision", 0),
                    "session_token": getattr(g, "session_token", ""),
                    "running": GLOBAL_BACKGROUND_RUNNER.is_running(gid) if "GLOBAL_BACKGROUND_RUNNER" in globals() else False,
                })
            return items


GLOBAL_GAME_MANAGER = GameManager()


def _device_switch_target(game_id, games):
    if game_id is not None:
        for gid, game in games:
            if str(gid) == str(game_id):
                return game
    for gid, game in games:
        if gid == "default":
            return game
    return games[0][1] if games else None


def _nnue_model_for_game(game):
    if game is None:
        return None
    with game.lock:
        return (game.white_model_path if game.board.turn == chess.WHITE
                else game.black_model_path)


def _is_nnue_model_path(path):
    if not path or SAFE_STOCKFISH_ONLY or is_stockfish_identifier(path):
        return False
    if is_llm_identifier(path):
        return False
    if isinstance(path, str) and path.startswith(("hf:", "ollama:")):
        return False
    return True


def switch_nnue_device(mode, game_id=None, timeout_s=None):
    """Switch the shared NNUE backend after fencing active V15 searches."""
    global _NNUE_DEVICE_TRANSITION_PHASE
    requested = str(mode or "").strip().lower()
    resolve_device(requested)
    timeout = (_NNUE_DEVICE_TRANSITION_TIMEOUT_S if timeout_s is None
               else max(0.0, float(timeout_s)))

    with _NNUE_DEVICE_TRANSITION_LOCK:
        if _NNUE_DEVICE_TRANSITION.is_set():
            raise RuntimeError("another NNUE device transition is in progress")
        previous = get_device_mode()
        if requested == previous:
            return {"mode": previous, "device": str(resolve_device())}
        _NNUE_DEVICE_TRANSITION_PHASE = "cancelling_active_searches"
        _NNUE_DEVICE_TRANSITION.set()

    games = []
    target_game = None
    target_model = None
    backend_cleared = False
    try:
        with GLOBAL_GAME_MANAGER.lock:
            games = list(GLOBAL_GAME_MANAGER.games.items())
        target_game = _device_switch_target(game_id, games)
        target_model = _nnue_model_for_game(target_game)
        for _gid, game in games:
            game._cancel_device_sensitive_analyses()

        deadline = time.monotonic() + timeout
        while any(game._device_sensitive_analyses_active()
                  for _gid, game in games):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "V15 search did not stop before the device-switch timeout")
            time.sleep(0.025)

        with _NNUE_DEVICE_TRANSITION_LOCK:
            _NNUE_DEVICE_TRANSITION_PHASE = "releasing_old_backend"
            for _gid, game in games:
                game._clear_private_nnue_engines()
            ENGINE_POOL.clear()
            backend_cleared = True
            _NNUE_DEVICE_TRANSITION_PHASE = "initializing_new_backend"
            selected = set_device_mode(requested)

        if _is_nnue_model_path(target_model):
            evaluator = ENGINE_POOL.get_evaluator(target_model)
            if evaluator is None:
                raise RuntimeError(
                    f"selected NNUE backend could not load {model_display_name(target_model)}")
            expected = str(resolve_device(requested)).lower()
            actual = str(getattr(evaluator, "actual_device", "unknown")).lower()
            if expected == "cuda" and not actual.startswith("cuda"):
                raise RuntimeError(
                    f"CUDA was requested but evaluator initialized on {actual}")
            if expected == "cpu" and actual != "cpu":
                raise RuntimeError(
                    f"CPU was requested but evaluator initialized on {actual}")
            if target_game is not None:
                with _NNUE_DEVICE_TRANSITION_LOCK:
                    engine = target_game._get_engine_for_current_device(
                        target_model)
                if not is_nnue_engine(engine):
                    raise RuntimeError(
                        "backend evaluator loaded but its per-game engine did not initialize")

        with _NNUE_DEVICE_TRANSITION_LOCK:
            _NNUE_DEVICE_TRANSITION_PHASE = None
            _NNUE_DEVICE_TRANSITION.clear()
        return {"mode": selected["mode"], "device": selected["device"]}
    except Exception as exc:
        restore_error = None
        if backend_cleared:
            try:
                with _NNUE_DEVICE_TRANSITION_LOCK:
                    for _gid, game in games:
                        game._clear_private_nnue_engines()
                    ENGINE_POOL.clear()
                    set_device_mode(previous)
                if _is_nnue_model_path(target_model):
                    restored = ENGINE_POOL.get_evaluator(target_model)
                    if restored is None:
                        raise RuntimeError("previous NNUE backend failed to reload")
                    if target_game is not None:
                        with _NNUE_DEVICE_TRANSITION_LOCK:
                            engine = target_game._get_engine_for_current_device(
                                target_model)
                        if not is_nnue_engine(engine):
                            raise RuntimeError(
                                "previous per-game engine failed to reload")
            except Exception as exc:
                restore_error = f"; previous backend restore failed: {exc}"
        if restore_error:
            raise RuntimeError(
                f"{type(exc).__name__}: {exc}{restore_error}") from exc
        raise
    finally:
        with _NNUE_DEVICE_TRANSITION_LOCK:
            _NNUE_DEVICE_TRANSITION_PHASE = None
            _NNUE_DEVICE_TRANSITION.clear()

class BackgroundGameRunner:
    def __init__(self, max_workers=MAX_PARALLEL_GAMES):
        self.max_workers = max(1, int(max_workers))
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="chess-game")
        self.lock = threading.Lock()
        self.running = set()
        self.futures = {}
        self.stop_event = threading.Event()

    def start(self, game_ids, depth=4, movetime=70):
        started = []
        with self.lock:
            self.stop_event.clear()
            for gid in game_ids:
                if gid == "default" or gid in self.running:
                    continue
                game = GLOBAL_GAME_MANAGER.get_game(gid)
                if game.is_game_over():
                    continue
                self.running.add(gid)
                started.append(gid)
                self.futures[gid] = self.executor.submit(self._worker, gid, depth, movetime)
        return started

    def _worker(self, gid, depth, movetime):
        try:
            game = GLOBAL_GAME_MANAGER.get_game(gid)
            consecutive_errors = 0
            while not self.stop_event.is_set():
                with self.lock:
                    if gid not in self.running:
                        break
                if game.is_game_over():
                    break
                try:
                    game.compute_ai_move(depth=depth, movetime=movetime,
                                         depth_scaled=True)
                    consecutive_errors = 0
                except Exception as e:
                                                                  
                                                                        
                                                                          
                                                                        
                                                                       
                                                                       
                                                 
                    consecutive_errors += 1
                    print(f"[BackgroundGameRunner] game {gid} move error "
                          f"({consecutive_errors}): {e}")
                    if consecutive_errors >= 5:
                        print(f"[BackgroundGameRunner] game {gid} stopped "
                              f"after {consecutive_errors} consecutive errors.")
                        break
        finally:
            with self.lock:
                self.running.discard(gid)
                self.futures.pop(gid, None)

    def stop(self, game_ids=None):
        with self.lock:
            self.stop_event.set()
            ids = list(self.running) if game_ids is None else [gid for gid in game_ids if gid]
            futures = [self.futures.get(gid) for gid in ids]
            for gid in ids:
                self.running.discard(gid)
                                                                              
                                                                            
                                               
        deadline = time.perf_counter() + 2.0
        for future in futures:
            if future is None:
                continue
            remaining = max(0.0, deadline - time.perf_counter())
            try:
                future.result(timeout=remaining)
            except Exception:
                pass

    def clear(self):
        self.stop()

    def is_running(self, gid):
        with self.lock:
            return gid in self.running

    def clear(self):
        self.stop()


GLOBAL_BACKGROUND_RUNNER = BackgroundGameRunner()


class OpponentTurnScheduler:
    def __init__(self, watchdog_interval=1.0):
        self._lock = threading.Lock()
        self._armed = {}
        self._tasks = {}
        self._done_keys = set()
        self._last_failure = {}
        self._queue = queue.Queue()
        self._watchdog_interval = max(0.5, float(watchdog_interval or 1.0))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="opponent-scheduler")
        self._thread.start()
        self._sweep_thread = threading.Thread(target=self._sweep_loop,
                                              daemon=True,
                                              name="opponent-watchdog")
        self._sweep_thread.start()

    def arm(self, game_id, color, depth=5, movetime=100, model=None):
        try:
            gid = str(game_id or "default")
            color = str(color or "").lower()
            if color not in ("white", "black"):
                return False
            try:
                depth = max(1, min(30, int(depth or 5)))
            except Exception:
                depth = 5
            try:
                movetime = max(1, min(30000, int(movetime or 100)))
            except Exception:
                movetime = 100
            game = GLOBAL_GAME_MANAGER.get_game(gid)
            with game.lock:
                with self._lock:
                    self._armed[gid] = {"color": color,
                                        "depth": depth,
                                        "movetime": movetime,
                                        "model": model,
                                        "armed_at": time.monotonic()}
        except Exception:
            return False
        try:
            self.after_move(gid)
        except Exception:
            pass
        return True

    def disarm(self, game_id=None):
        try:
            with self._lock:
                if game_id is None:
                    self._armed.clear()
                else:
                    self._armed.pop(str(game_id or "default"), None)
            return True
        except Exception:
            return False

    def status(self, game_id=None):
        try:
            with self._lock:
                if game_id is not None:
                    gid = str(game_id)
                    armed = dict(self._armed.get(gid, {}))
                    if armed:
                        armed["armed_game_id"] = gid
                    tasks = []
                    for k, t in self._tasks.items():
                        if k[0] == gid:
                            row = dict(t)
                            row["job_id"] = "%s:%s:%s" % (k[0], k[1], k[2])
                            row["job_status"] = row.get("state")
                            row["trigger_revision"] = k[1]
                            tasks.append(row)
                    first = tasks[0] if tasks else {}
                    out = {"game_id": gid, "armed": armed, "tasks": tasks,
                           "opponent_scheduler_armed": bool(armed),
                           "armed_game_id": gid if armed else None,
                           "armed_color": armed.get("color") if armed else None,
                           "trigger_revision": first.get("trigger_revision"),
                           "job_id": first.get("job_id"),
                           "job_status": first.get("job_status", first.get("state")),
                           "model_ready": first.get("model_ready"),
                           "compute_started": first.get("compute_started"),
                           "compute_finished": first.get("compute_finished"),
                           "move_committed": first.get("move_committed", False),
                           "failure_reason": first.get("failure_reason", first.get("error")),
                           "last_failure": dict(self._last_failure.get(gid) or {})}
                    return out
                return {"armed": {k: dict(v) for k, v in self._armed.items()},
                        "tasks": [dict(t) for t in self._tasks.values()]}
        except Exception:
            return {}

    def after_move(self, game_id):
        try:
            gid = str(game_id or "default")
            game = GLOBAL_GAME_MANAGER.get_game(gid)
            with game.lock:
                if game.board.is_game_over(claim_draw=True):
                    return False
                revision = int(game.state_revision)
                turn = "white" if game.board.turn == chess.WHITE else "black"
                live = True
            with self._lock:
                armed = self._armed.get(gid)
                if armed is None or armed.get("color") != turn:
                    return False
                key = (gid, revision, turn)
                if key in self._tasks or key in self._done_keys:
                    return False
                self._tasks[key] = {"game_id": gid, "revision": revision,
                                    "color": turn,
                                    "depth": armed.get("depth", 5),
                                    "movetime": armed.get("movetime", 100),
                                    "model": armed.get("model"),
                                    "state": "queued", "retries": 0,
                                    "queued_at": time.monotonic(),
                                    "started_at": None, "error": None,
                                    "elapsed_ms": None, "move": None,
                                    "model_ready": None,
                                    "compute_started": None,
                                    "compute_finished": None,
                                    "move_committed": False,
                                    "failure_reason": None}
                while len(self._done_keys) > 256:
                    try:
                        self._done_keys.pop()
                    except Exception:
                        break
            try:
                self._queue.put_nowait(key)
            except Exception:
                with self._lock:
                    self._tasks.pop(key, None)
                return False
            try:
                print(f"[opponent-scheduler] scheduled game={gid} "
                      f"rev={revision} color={turn}", flush=True)
            except Exception:
                pass
            return True
        except Exception:
            return False

    def _loop(self):
        while not self._stop.is_set():
            try:
                key = self._queue.get(timeout=0.5)
            except Exception:
                continue
            try:
                self._run_task(key)
            except Exception as exc:
                try:
                    with self._lock:
                        task = self._tasks.get(key)
                        if task is not None:
                            task["state"] = "error"
                            task["error"] = f"{type(exc).__name__}: {exc}"
                except Exception:
                    pass
            finally:
                try:
                    self._queue.task_done()
                except Exception:
                    pass

    def _model_state(self, model_path):
        try:
            if model_path is None:
                return "default"
            if is_llm_identifier(model_path):
                return "ready"
            if is_stockfish_identifier(model_path):
                return "ready" if stockfish_binary() else "FAILED"
            resolved = resolve_model_file(model_path)
            norm = ENGINE_POOL._pool_key(resolved)
            states = ENGINE_POOL.lifecycle()
            return str((states.get(norm) or {}).get("state") or "NOT_LOADED")
        except Exception as exc:
            return f"unknown:{type(exc).__name__}"

    def _run_task(self, key):
        gid, revision, color = key
        try:
            with self._lock:
                task = self._tasks.get(key)
                if task is None or task.get("state") not in ("queued", "retry"):
                    return
                task["state"] = "running"
                task["started_at"] = time.monotonic()
                depth = int(task.get("depth", 5) or 5)
                movetime = int(task.get("movetime", 100) or 100)
                model = task.get("model")
            game = GLOBAL_GAME_MANAGER.get_game(gid)
            with game.lock:
                if game.board.is_game_over(claim_draw=True):
                    raise RuntimeError("game-over")
                if int(game.state_revision) != int(revision):
                    raise RuntimeError("stale-revision")
                current = "white" if game.board.turn == chess.WHITE else "black"
                if current != color:
                    raise RuntimeError("turn-changed")
                if model is None:
                    model = (game.white_model_path if current == "white"
                             else game.black_model_path)
            state = self._model_state(model)
            with self._lock:
                task = self._tasks.get(key)
                if task is not None:
                    task["model_ready"] = state
            if state == "FAILED":
                raise RuntimeError(f"model-failed:{model}")
            t0 = time.perf_counter()
            with self._lock:
                task = self._tasks.get(key)
                if task is not None:
                    task["compute_started"] = time.monotonic()
            try:
                move, score, stats, pv, is_capture, model_name, think_ms = (
                    game.compute_ai_move(depth=depth, movetime=movetime,
                                         model_path=model, depth_scaled=True))
            except Exception as exc:
                raise RuntimeError(f"compute:{type(exc).__name__}:{exc}")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not move:
                raise RuntimeError("engine-no-move")
            with self._lock:
                task = self._tasks.get(key)
                if task is not None:
                    task["state"] = "done"
                    task["elapsed_ms"] = round(elapsed_ms, 1)
                    task["move"] = move
                    task["compute_finished"] = time.monotonic()
                    task["move_committed"] = True
                self._done_keys.add(key)
                self._tasks.pop(key, None)
            try:
                print(f"[opponent-scheduler] reply game={gid} rev={revision} "
                      f"color={color} move={move} ms={elapsed_ms:.0f}",
                      flush=True)
            except Exception:
                pass
            try:
                self.after_move(gid)
            except Exception:
                pass
        except Exception as exc:
            message = str(exc)
            heal_after_unlock = False
            with self._lock:
                task = self._tasks.get(key)
                if task is None:
                    return
                if message in ("game-over", "turn-changed"):
                    self._tasks.pop(key, None)
                    self._done_keys.add(key)
                    return
                if message == "stale-revision":
                    self._tasks.pop(key, None)
                    self._done_keys.add(key)
                    heal_after_unlock = True
            if heal_after_unlock:
                try:
                    print(f"[opponent-scheduler] stale game={gid} "
                          f"rev={revision} color={color}: re-evaluating",
                          flush=True)
                except Exception:
                    pass
                healed = False
                try:
                    healed = self.after_move(gid)
                except Exception:
                    healed = False
                if not healed:
                    try:
                        with self._lock:
                            self._last_failure[gid] = {
                                "reason": "stale-no-reschedule",
                                "revision": revision, "color": color,
                                "at": time.monotonic()}
                    except Exception:
                        pass
                return
            with self._lock:
                task = self._tasks.get(key)
                if task is None:
                    return
                tries = int(task.get("retries", 0) or 0)
                if tries < 2:
                    task["retries"] = tries + 1
                    task["state"] = "retry"
                    task["started_at"] = None
                    task["error"] = message[:160]
                    task["failure_reason"] = message[:160]
                    try:
                        self._queue.put_nowait(key)
                    except Exception:
                        pass
                    try:
                        print(f"[opponent-scheduler] retry {tries + 1}/3 "
                              f"game={gid} rev={revision} color={color}: "
                              f"{message[:120]}", flush=True)
                    except Exception:
                        pass
                    return
                task["state"] = "error"
                task["error"] = message[:160]
                task["failure_reason"] = message[:160]
                try:
                    print(f"[opponent-scheduler] failed game={gid} "
                          f"rev={revision} color={color}: {message[:120]}",
                          flush=True)
                except Exception:
                    pass
                self._tasks.pop(key, None)
                self._done_keys.add(key)
                try:
                    self._last_failure[gid] = {
                        "reason": message[:160],
                        "revision": revision, "color": color,
                        "at": time.monotonic()}
                except Exception:
                    pass

    def _sweep_loop(self):
        while not self._stop.is_set():
            try:
                self._stop.wait(self._watchdog_interval)
            except Exception:
                break
            if self._stop.is_set():
                break
            try:
                self._sweep_once()
            except Exception:
                pass

    def _sweep_once(self):
        try:
            with self._lock:
                items = list(self._tasks.items())
        except Exception:
            return
        now = time.monotonic()
        for key, task in items:
            try:
                if task.get("state") not in ("queued", "running"):
                    continue
                if int(task.get("retries", 0) or 0) >= 1:
                    continue
                started = task.get("started_at") or task.get("queued_at") or now
                budget = max(15.0, float(task.get("movetime", 100) or 100) / 1000.0 * 3.0 + 10.0)
                if now - float(started) < budget:
                    continue
                gid, revision, color = key
                try:
                    game = GLOBAL_GAME_MANAGER.get_game(gid)
                    with game.lock:
                        if game.board.is_game_over(claim_draw=True):
                            raise RuntimeError("game-over")
                        if int(game.state_revision) != int(revision):
                            raise RuntimeError("stale")
                        current = "white" if game.board.turn == chess.WHITE else "black"
                        if current != color:
                            raise RuntimeError("turn-changed")
                except RuntimeError:
                    with self._lock:
                        self._tasks.pop(key, None)
                        self._done_keys.add(key)
                    continue
                except Exception:
                    continue
                with self._lock:
                    task = self._tasks.get(key)
                    if task is None:
                        continue
                    task["retries"] = int(task.get("retries", 0) or 0) + 1
                    task["state"] = "retry"
                    task["started_at"] = None
                try:
                    self._queue.put_nowait(key)
                except Exception:
                    pass
                try:
                    print(f"[opponent-scheduler] watchdog retry game={gid} "
                          f"rev={revision} color={color}")
                except Exception:
                    pass
            except Exception:
                continue


GLOBAL_OPPONENT_SCHEDULER = OpponentTurnScheduler()

class MatchSeriesManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.series = {}
        self.counter = 0

    def start(self, model_a, model_b, count, depth=4, movetime=70):
        count = max(1, min(10000, int(count)))
        depth = max(1, int(depth))
        movetime = max(1, int(movetime))
        with self.lock:
            self.counter += 1
            sid = f"series_{self.counter}_{int(time.time()*1000)}"
            now = time.time()
            state = {
                "id": sid,
                "status": "running",
                "model_a": model_a,
                "model_b": model_b,
                "target": count,
                "completed": 0,
                "model_a_wins": 0,
                "model_b_wins": 0,
                "draws": 0,
                "games": [],
                "game_ids": [],
                "created_at": now,
                # Wall-clock anchors (§12-15): frontend MUST use these,
                # never Date.now() at page load, to survive reload/reconnect.
                "started_at": now,
                "match_start_time": now,
                "finished_at": None,
                "depth": depth,
                "movetime": movetime,
                "total_time_sec": 0.0,
            }
            self.series[sid] = state
        for number in range(1, count + 1):
            white = model_a if number % 2 == 1 else model_b
            black = model_b if number % 2 == 1 else model_a
            gid, game = GLOBAL_GAME_MANAGER.create_game(
                name=f"Серия {sid[-8:]} · Партия {number}",
                white_model=white["path"],
                black_model=black["path"],
            )
            game.parallel_mode = True
            with self.lock:
                self.series[sid]["game_ids"].append(gid)
                game.series_id = sid
                game.series_number = number
                game.series_model_a = dict(model_a)
                game.series_model_b = dict(model_b)
            t = threading.Thread(target=self._run_game, args=(sid, number, gid, depth, movetime), daemon=True)
            t.start()
        return self.get(sid)

    def _run_game(self, sid, number, gid, depth, movetime):
        game = GLOBAL_GAME_MANAGER.get_game(gid)
        started = time.perf_counter()
        game_started_at = time.time()
        try:
            with self.lock:
                s = self.series.get(sid)
                if s is not None:
                    for item in s["games"]:
                        if item.get("game_id") == gid:
                            item["game_start_time"] = game_started_at
                            break
        except Exception:
            pass
        while True:
            with self.lock:
                s = self.series.get(sid)
                if not s or s["status"] != "running":
                    return
            if game.is_game_over():
                break
            game.compute_ai_move(depth=depth, movetime=movetime,
                                 depth_scaled=True)
            if not game.is_game_over():
                time.sleep(0.001)
        duration = round(time.perf_counter() - started, 3)
        state = game.to_dict()
        winner = state.get("winner")
        if winner == "white":
            winner_model = game.series_model_a["name"] if number % 2 == 1 else game.series_model_b["name"]
            result = f"Победа {winner_model}"
            result_key = "a" if number % 2 == 1 else "b"
        elif winner == "black":
            winner_model = game.series_model_b["name"] if number % 2 == 1 else game.series_model_a["name"]
            result = f"Победа {winner_model}"
            result_key = "b" if number % 2 == 1 else "a"
        else:
            winner_model = None
            result = "Ничья"
            result_key = "draw"
        item = {
            "number": number,
            "game_id": gid,
            "white": game.series_model_a["name"] if number % 2 == 1 else game.series_model_b["name"],
            "black": game.series_model_b["name"] if number % 2 == 1 else game.series_model_a["name"],
            "winner": winner_model,
            "result": result,
            "moves": len(state.get("move_history", [])),
            "duration_sec": duration,
            # Per-game wall anchors (§19): game_start_time is epoch sec,
            # game_elapsed recomputed from it on reconnect.
            "game_start_time": game_started_at,
            "game_end_time": time.time(),
            "game_elapsed_sec": duration,
            "termination": state.get("termination", "Ничья"),
        }
        with self.lock:
            s = self.series.get(sid)
            if not s:
                return
            s["games"].append(item)
            s["completed"] += 1
            s["total_time_sec"] += duration
            if result_key == "a": s["model_a_wins"] += 1
            elif result_key == "b": s["model_b_wins"] += 1
            else: s["draws"] += 1
            if s["completed"] >= s["target"]:
                s["status"] = "finished"
                s["finished_at"] = time.time()
            s["games"].sort(key=lambda x: x["number"])

    def get(self, sid):
        with self.lock:
            s = self.series.get(sid)
            if s is None:
                return None
            out = json.loads(json.dumps(s))
        # Wall vs compute (§16-18): wall = match_end/start (or now if
        # running); compute = sum of per-game durations (stacks in parallel).
        try:
            start = out.get("started_at") or out.get("created_at")
            end = out.get("finished_at") or time.time()
            out["wall_time_sec"] = round(max(0.0, end - start), 1) if start else 0.0
            out["compute_time_sec"] = round(out.get("total_time_sec", 0.0), 1)
            done = max(1, out.get("completed", 0))
            out["avg_game_time_sec"] = round(out.get("total_time_sec", 0.0) / done, 2)
            out["elapsed_sec"] = out["wall_time_sec"]
        except Exception:
            pass
        return out

    def stop(self, sid):
        with self.lock:
            s = self.series.get(sid)
            if not s:
                return None
            if s["status"] == "running":
                s["status"] = "stopped"
                s["finished_at"] = time.time()
            return json.loads(json.dumps(s))


GLOBAL_MATCH_SERIES = MatchSeriesManager()

_auto_play_session_id = None
_auto_play_session_lock = threading.Lock()


def get_or_start_auto_play_session():
    global _auto_play_session_id
    with _auto_play_session_lock:
        if _auto_play_session_id is None:
            _auto_play_session_id = stats_tracker.start_auto_play_session()
        return _auto_play_session_id


def stop_auto_play_session():
    global _auto_play_session_id
    with _auto_play_session_lock:
        _auto_play_session_id = None


def get_active_auto_play_session():
    return stats_tracker.get_active_session_stats()


def _read_scale_gate() -> dict:
    """Scale gate report for the dashboard (§81-82): BLOCKED with reason
    or AUTHORIZED. Missing report = UNKNOWN, never invented PASS."""
    try:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # Newest gate first (v14_v15), fallback to v13_v14. Missing = UNKNOWN.
        import glob as _gg
        cands = sorted(_gg.glob(os.path.join(
            base, "reports", "scale_gate_v*.json")))
        out = {"verdict": "UNKNOWN", "v14": "UNKNOWN", "reasons": []}
        for p in cands:
            try:
                with open(p, encoding="utf-8") as f:
                    d = json.load(f)
                out["verdict"] = d.get("verdict", out["verdict"])
                for k in ("v14", "v15", "attempt"):
                    if d.get(k) is not None:
                        out[k] = d[k]
                out["reasons"] = d.get("reasons", out["reasons"])
                out["gate_file"] = os.path.basename(p)
            except Exception:
                continue
        return out
    except Exception:
        pass
    return {"verdict": "UNKNOWN", "v14": "UNKNOWN", "reasons": []}


class ChessRequestHandler(BaseHTTPRequestHandler):
    game_state = None

    def log_message(self, format, *args):
        pass

    def _send_json(self, data, status=200, timing=None):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        if timing:
            try:
                self.send_header(
                    "Server-Timing",
                    ", ".join(f"{k};dur={v:.1f}" for k, v in timing.items()))
            except Exception:
                pass
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            return

    def _log_slow(self, endpoint, ms, threshold_ms=1000.0):
        try:
            if ms >= threshold_ms:
                print(f"[SLOW API] {endpoint} took {ms:.0f}ms "
                      f"(>{threshold_ms:.0f}ms budget)", flush=True)
        except Exception:
            pass

    def _send_html(self, html_content):
        body = html_content.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            return

    def get_game(self, data=None, query=None):
        gid = None
        if data and isinstance(data, dict):
            gid = data.get("game_id")
        if not gid and query:
            gid = query.get("game_id", [None])[0]
        if not gid or gid == "default":
            return self.game_state if self.game_state is not None else GLOBAL_GAME_MANAGER.get_game("default")
        return GLOBAL_GAME_MANAGER.get_game(gid)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            with open(HTML_PATH, "r", encoding="utf-8") as f:
                content = f.read()
            self._send_html(content)
        elif path == "/api/device":
            self._send_json({"success": True, **_device_status()})
        elif path in ("/lab", "/model_lab", "/model_lab.html"):
            try:
                lab_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "model_lab.html")
                with open(lab_path, "r", encoding="utf-8") as f:
                    self._send_html(f.read())
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/model_lab/card":
            try:
                from arena.model_lab import load_card
                ver = query.get("version", [None])[0]
                card = load_card(ver) if ver else None
                if card is None:
                    self._send_json(
                        {"success": False, "error": "no card: run Model Lab",
                         "state": "UNRATED"}, status=404)
                else:
                    self._send_json({"success": True, **card})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/model_lab/compare":
            try:
                from arena.model_lab import load_card, compare
                a = load_card(query.get("a", [None])[0] or "")
                b = load_card(query.get("b", [None])[0] or "")
                if a is None or b is None:
                    self._send_json({"success": False,
                                     "error": "both cards required"},
                                    status=404)
                else:
                    self._send_json({"success": True, **compare(a, b)})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/model_lab/val":
            # Posthoc/historical validation loss + calibration (§29-33).
            # Missing heads are N/A (never 0); lost history is UNKNOWN.
            try:
                import glob as _g
                from config import DATA_DIR as _DD
                ver = query.get("version", [None])[0] or ""
                cands = _g.glob(os.path.join(
                    _DD, "model_lab", f"{ver}_val.json")) if ver else []
                if not cands:
                    cands = _g.glob(os.path.join(
                        _DD, "model_lab", f"*{ver}*_val.json")) \
                        if ver else []
                if not cands:
                    self._send_json({"success": False, "error": "no val "
                                     "data: run tools/backfill_val_loss.py",
                                     "state": "UNKNOWN"}, status=404)
                else:
                    with open(sorted(cands)[0], encoding="utf-8") as f:
                        self._send_json({"success": True,
                                         **json.load(f)})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/model_lab/perf":
            try:
                import glob as _g
                from config import DATA_DIR as _DD
                perf = []
                for p in _g.glob(os.path.join(_DD, "perf", "*.json")):
                    try:
                        with open(p, encoding="utf-8") as f:
                            perf.append(json.load(f))
                    except Exception:
                        continue
                self._send_json({"success": True, "entries": perf})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/tokens":
            # LLM token ledger (§36-42): exact vs estimated split, chess
            # compute stays separate (never mixed with NN evals/sec).
            try:
                from arena.store import ArenaStore
                self._send_json({"success": True,
                                 **ArenaStore().token_dashboard()})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/versions":
            # Every subsystem version in one place (§16, §128).
            try:
                from engine.versions import snapshot as _vsnap
                out = _vsnap()
                try:
                    from engine.reasoning_profiles import (
                        REASONING_PROFILE_VERSION, DEFAULT_PROFILE)
                    out["reasoning_profile_version"] = \
                        REASONING_PROFILE_VERSION
                    out["reasoning_profile_default"] = DEFAULT_PROFILE
                except Exception:
                    pass
                try:
                    from arena.model_lab import IMPROVEMENT_INDEX_VERSION
                    out["improvement_index_version"] = \
                        IMPROVEMENT_INDEX_VERSION
                except Exception:
                    pass
                self._send_json({"success": True, "versions": out})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/matches":
            # Match History Store list (§51-52): filters + pagination so a
            # 10000-match history never freezes the UI (§102).
            try:
                from arena.matches import list_matches
                self._send_json({"success": True, "matches": list_matches(
                    model=query.get("model", [None])[0],
                    result=query.get("result", [None])[0],
                    source=query.get("source", [None])[0],
                    gate=query.get("gate", [None])[0],
                    termination=query.get("termination", [None])[0],
                    limit=min(500, max(1, int(
                        query.get("limit", ["100"])[0] or 100))),
                    offset=max(0, int(
                        query.get("offset", ["0"])[0] or 0)))})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/matches/detail":
            # Full replay payload: plies + telemetry (§53-54).
            try:
                from arena.matches import get_match
                m = get_match(query.get("id", [""])[0] or "")
                if m is None:
                    self._send_json({"success": False,
                                     "error": "unknown match"}, status=404)
                else:
                    self._send_json({"success": True, "match": m})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/matches/pgn":
            try:
                from arena.matches import export_pgn
                pgn = export_pgn(query.get("id", [""])[0] or "")
                if not pgn:
                    self._send_json({"success": False,
                                     "error": "unknown match"}, status=404)
                else:
                    self._send_json({"success": True, "pgn": pgn})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/matches/graph":
            # Evaluation graph + event markers (§55-56).
            try:
                from arena.matches import eval_graph
                self._send_json({"success": True, **eval_graph(
                    query.get("id", [""])[0] or "")})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/matches/latency":
            # p50/p95/p99 over recorded think_ms (§13).
            try:
                from arena.matches import latency_stats
                self._send_json({"success": True, **latency_stats(
                    query.get("id", [None])[0])})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/matches/critical":
            # Critical-move markers (§117-118): WIN→DRAW, WIN→LOSS,
            # largest eval drop — from per-move evals (arena.store).
            try:
                import sqlite3 as _sq
                from config import DATA_DIR as _DD
                gid = query.get("id", [""])[0] or ""
                db = os.path.join(_DD, "arena", "arena.sqlite3")
                c = _sq.connect(db)
                c.row_factory = _sq.Row
                row = c.execute(
                    "SELECT moves_uci, result, plies_json FROM games "
                    "WHERE id=? OR series_id=? ORDER BY rowid DESC LIMIT 1",
                    (gid, gid)).fetchone()
                c.close()
                if row is None:
                    self._send_json({"success": False,
                                     "error": "unknown game"}, status=404)
                else:
                    import chess as _ch
                    pl = []
                    try:
                        pl = json.loads(row["plies_json"] or "[]")
                    except Exception:
                        pl = []
                    markers = []
                    if pl:
                        peak = 0
                        peak_side = None
                        peak_ply = 0
                        for i, p in enumerate(pl):
                            try:
                                s = float(p.get("score_stm", 0) or 0)
                            except Exception:
                                continue
                            w = s if p.get("mover") == "white" else -s
                            if abs(w) > abs(peak):
                                peak, peak_side = w, p.get("mover")
                                peak_ply = i + 1
                        res = str(row["result"] or "")
                        if res == "DRAW" and peak >= 150:
                            markers.append({"ply": peak_ply, "kind": "WIN_DRAW",
                                            "peak_cp": round(peak, 1),
                                            "side": peak_side})
                        # largest single-ply drop (mover perspective)
                        drops = []
                        last = {}
                        for i, p in enumerate(pl):
                            try:
                                s = float(p.get("score_stm", 0) or 0)
                            except Exception:
                                continue
                            m = p.get("mover")
                            if m in last:
                                drops.append((last[m] - s, i + 1, m))
                            last[m] = s
                        if drops:
                            d, ply, m = max(drops)
                            if d >= 120:
                                markers.append(
                                    {"ply": ply, "kind": "EVAL_DROP",
                                     "drop_cp": round(d, 1), "side": m})
                    self._send_json({"success": True, "id": gid,
                                     "result": row["result"],
                                     "markers": markers,
                                     "plies": len(pl)})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/strength/curves":
            # Strength-vs-time + conversion curves (§113-114).
            try:
                from config import DATA_DIR as _DD
                out = {}
                for name in ("quality_curves.json",):
                    p = os.path.join(_DD, "..", "reports", name)
                    p = os.path.normpath(p)
                    try:
                        with open(p, encoding="utf-8") as f:
                            out["quality_vs_time"] = json.load(f)
                    except Exception:
                        pass
                conv = {}
                for n in ("postmortem_a04_conv.json",
                          "postmortem_a05_conv.json"):
                    p = os.path.join(
                        os.path.dirname(
                            os.path.dirname(os.path.abspath(__file__))),
                        "reports", n)
                    try:
                        with open(p, encoding="utf-8") as f:
                            d = json.load(f)
                        conv[n] = {
                            "winning_to_draw": d.get("winning_to_draw"),
                            "winning_to_loss": d.get("winning_to_loss"),
                            "advantage_conversion": d.get(
                                "advantage_conversion")}
                    except Exception:
                        pass
                out["conversion_curves"] = conv
                self._send_json({"success": True, **out})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/autoplay/status":
            # Live autoplay snapshot (§58, §83-84): stale file (>10 s) =
            # no active session, never a frozen ghost board.
            try:
                import time as _t
                root = os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__)))
                sp = os.path.join(root, "data", "autoplay", "status.json")
                if not os.path.isfile(sp):
                    self._send_json({"success": True, "active": False})
                else:
                    with open(sp, encoding="utf-8") as f:
                        st = json.load(f)
                    age = _t.time() - float(st.get("at", 0) or 0)
                    st["active"] = bool(age <= 10.0)
                    st["age_s"] = round(age, 1)
                    self._send_json({"success": True, **st})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/state":
            game = self.get_game(query=query)
                                                                         
                                                                          
                                                                           
                                                                 
                                                                  
            full = str(query.get("full", ["0"])[0]).lower() in {"1", "true", "yes"}
            self._send_json(game.to_dict(include_models=full))
        elif path == "/api/games":
            self._send_json({"games": GLOBAL_GAME_MANAGER.list_games()})
        elif path == "/api/auto_opponent":
            try:
                gid = str((query.get("game_id", ["default"])[0]
                           if isinstance(query, dict) else "default")
                          or "default")
            except Exception:
                gid = "default"
            try:
                self._send_json({"success": True,
                                 **GLOBAL_OPPONENT_SCHEDULER.status(gid)})
            except Exception as exc:
                self._send_json({"success": False, "error": str(exc)},
                                status=500)
        elif path == "/api/models":
            try:
                t_api = time.perf_counter()
                models = list_available_models()
                ms = (time.perf_counter() - t_api) * 1000.0
                self._log_slow("/api/models", ms)
                self._send_json({"models": models}, timing={"models": ms})
            except Exception as exc:
                self._send_json({"models": [],
                                 "error": f"models failed: {type(exc).__name__}: {exc}"},
                                status=500)
        elif path == "/api/models/summary":
            # Compact first-render projection: metadata only, never
            # histories/curves/PGN. Details load on click via
            # /api/evaluation/model or /api/model_metrics.
            t_api = time.perf_counter()
            summ = models_summary()
            ms = (time.perf_counter() - t_api) * 1000.0
            self._log_slow("/api/models/summary", ms)
            self._send_json(summ, timing={"summary": ms})
        elif path == "/api/model_stats":
            # Legacy fallback (frontend prefers /api/model_metrics).
            # Still file-metadata based: SLOW-logged, never on first render.
            t_ms = time.perf_counter()
            try:
                report = stats_tracker.get_combined_report()
                ms_ms = (time.perf_counter() - t_ms) * 1000.0
                self._log_slow("/api/model_stats", ms_ms)
                self._send_json(report, timing={"model_stats": ms_ms})
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
        elif path == "/api/model_metrics":
            # Central metrics store (§75-78): one record per model with
            # QUEUED/BENCHMARKING/ERROR instead of silent "—", merged with
            # live match telemetry. New checkpoints auto-enter the queue.
            # discover_models() is incremental (stat-only for known files).
            t_mm = time.perf_counter()
            try:
                from training import model_metrics as _MM
                try:
                    _MM.discover_models()
                except Exception:
                    pass
                store = _MM.get_all()
                # Live telemetry WITHOUT checkpoint reads: the metadata
                # above already carries params/val/size; stats_tracker
                # contributes only moves/timing (never torch.load).
                live = []
                try:
                    live = stats_tracker.live_models()
                except Exception:
                    live = []
                live_by_file = {m.get("filename"): m for m in live
                                if m.get("filename")}
                rows = []
                for key, rec in store.get("models", {}).items():
                    r = dict(rec)
                    lv = live_by_file.get(r.get("filename"), {})
                    # Live telemetry wins for moves/timing when present.
                    if lv.get("total_moves"):
                        for k, lk in (("moves", "total_moves"),
                                      ("avg_ms", "avg_time_ms"),
                                      ("last_ms", "last_move_time_ms"),
                                      ("avg_depth", "avg_depth"),
                                      ("nps", "avg_nps")):
                            if lv.get(lk):
                                r[k] = lv[lk]
                                r[f"{k}_source"] = "matches"
                    if r.get("params") is not None and not r.get(
                            "params_formatted"):
                        try:
                            r["params_formatted"] = \
                                f"{int(r['params']):,}".replace(",", " ")
                        except Exception:
                            pass
                    rows.append(r)
                # Also surface checkpoints the store hasn't seen yet.
                known = {r.get("filename") for r in rows}
                for m in live:
                    if m.get("filename") not in known:
                        try:
                            from config import MODELS_DIR as _MD
                            import os as _os
                            p = _os.path.join(_MD, m["filename"])
                            if _os.path.isfile(p):
                                rows.append(_MM.ensure_model(p))
                        except Exception:
                            pass
                rows.sort(key=lambda r: (
                    -(r.get("params") or 0), r.get("filename") or ""))
                ms_mm = (time.perf_counter() - t_mm) * 1000.0
                self._log_slow("/api/model_metrics", ms_mm)
                self._send_json({"success": True,
                                 "models": rows,
                                 "metrics_revision": _MM.metrics_revision(),
                                 "coverage": _MM.coverage_report(),
                                 "updated_at": store.get("updated_at")},
                                timing={"metrics": ms_mm})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/scale_dashboard":
            # Scaling dashboard (§94-104): generations, knowledge density,
            # exposure, milestone progress. ETA only from rolling real
            # unique/sec (§105-106), else UNKNOWN.
            try:
                from training.version_policy import (
                    MAJOR_PARAM_CLASS, PARAM_TARGETS)
                from training import model_metrics as _MM
                from training import data_scaling_policy as _DSP
                store = _MM.get_all().get("models", {})
                by_ver: dict[str, dict] = {}
                for r in store.values():
                    v = str(r.get("version") or "")
                    if v and (v not in by_ver or (r.get("params") or 0) >=
                             (by_ver[v].get("params") or 0)):
                        by_ver[v] = r
                # Current corpus unique (manifest if present, else estimate).
                corpus_unique = None
                try:
                    import glob as _g
                    _base = os.path.dirname(os.path.dirname(
                        os.path.abspath(__file__)))
                    _cands = sorted(_g.glob(os.path.join(
                        _base, "data", "factory",
                        "combined-v*.manifest.json")))
                    mp = _cands[-1] if _cands else os.path.join(
                        _base, "data", "factory",
                        "combined-v1.manifest.json")
                    if os.path.isfile(mp):
                        with open(mp, encoding="utf-8") as _f:
                            corpus_unique = int(
                                json.load(_f).get("unique_positions") or 0)
                except Exception:
                    pass
                gens = []
                for major in (10, 11, 12, 13, 14, 15, 16, 17):
                    pc = MAJOR_PARAM_CLASS.get(major)
                    rec = None
                    for v, r in by_ver.items():
                        try:
                            if int(str(v).split(".")[0]) == major and \
                                    (rec is None or (r.get("params") or 0) >
                                     (rec.get("params") or 0)):
                                rec = r
                        except Exception:
                            continue
                    trained = rec is not None and rec.get("params")
                    uniq = int(rec.get("training_positions") or 0) \
                        if rec else 0
                    params = (int(rec["params"]) if rec and rec.get("params")
                              else PARAM_TARGETS.get(pc or ""))
                    density = (round(uniq / (params / 1e6), 1)
                               if uniq and params else None)
                    exposure = (round((rec.get("processed_positions") or 0) /
                                      params, 4)
                                if rec and rec.get("processed_positions")
                                and params else None)
                    rd = None
                    if corpus_unique:
                        try:
                            rd = _DSP.readiness(
                                major, corpus_unique)["readiness"] \
                                if major >= 11 else None
                        except Exception:
                            rd = None
                    gens.append({
                        "generation": f"V{major}",
                        "param_class": pc,
                        "target_params": PARAM_TARGETS.get(pc or ""),
                        "actual_params": int(rec["params"])
                        if rec and rec.get("params") else None,
                        "knowledge_positions": uniq or None,
                        "knowledge_density_per_million": density,
                        "training_exposure": exposure,
                        "readiness": rd,
                        "status": ("READY" if trained else "NOT_STARTED"),
                        "val_loss": rec.get("val_loss") if rec else None,
                        "val_loss_type": rec.get("val_loss_type")
                        if rec else None,
                        "nn_pos_per_sec": rec.get("nn_pos_per_sec")
                        if rec else None,
                        "nps": rec.get("nps") if rec else None,
                        "vram_mb": rec.get("vram_mb") if rec else None,
                        "moves": rec.get("moves") if rec else None,
                    })
                milestone = {"target": 500000,
                             "current": corpus_unique,
                             "progress_pct":
                             round(100.0 * corpus_unique / 500000, 1)
                             if corpus_unique else None,
                             "eta": "UNKNOWN"}
                try:
                    sp = os.path.join(
                        os.path.dirname(os.path.dirname(
                            os.path.abspath(__file__))),
                        "data", "factory", "state.json")
                    if os.path.isfile(sp):
                        with open(sp, encoding="utf-8") as _f:
                            st = json.load(_f)
                        # ETA only if state is fresh (<1h) and rate > 0.
                        import time as _t
                        age = _t.time() - float(st.get("at", 0) or 0)
                        # Rolling rate must come from a live run; state
                        # stores totals — recompute only if fresh.
                        if age < 3600 and corpus_unique:
                            # Use last measured unique/sec persisted
                            # separately when the factory prints it.
                            pass
                        milestone["factory_state"] = {
                            "unique_added": st.get("unique_added"),
                            "age_s": round(age, 0),
                        }
                except Exception:
                    pass
                self._send_json({"success": True, "generations": gens,
                                 "milestone_500k": milestone,
                                 "corpus_unique": corpus_unique,
                                 "scale_gate": _read_scale_gate()})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/model_metrics/stream":
            # SSE live updates (§59-60): backend publishes
            # model_metrics_updated, frontend refreshes the row, no F5.
            try:
                from gui import bench_queue as _BQ
                last = int(query.get("cursor", ["0"])[0] or 0)
                import time as _t
                cur = _BQ.current_version()
                if cur <= last:
                    deadline = _t.time() + 25.0
                    while _t.time() < deadline:
                        _t.sleep(0.5)
                        if _BQ.current_version() != cur:
                            break
                cur = _BQ.current_version()
                body = (f"event: model_metrics_updated\n"
                        f"data: {json.dumps({'version': cur})}\n\n")
                raw = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionAbortedError,
                        ConnectionResetError, OSError):
                    pass
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/tokens/ledger":
            # Split ledger (§67-74): LLM USAGE vs CHESS TRAINING COMPUTE.
            # Chess positions/samples/GPU-hours are NEVER called tokens.
            try:
                from arena.store import ArenaStore as _AS
                dash = {}
                try:
                    dash = _AS().token_dashboard()
                except Exception:
                    dash = {}
                train_compute = {"note": "chess NN training compute "
                                 "(positions/samples/FLOPs, not tokens)"}
                try:
                    from training import model_metrics as _MM2
                    store = _MM2.get_all().get("models", {})
                    tot_pos = sum(int(r.get("training_positions") or 0)
                                  for r in store.values())
                    tot_proc = sum(int(r.get("processed_positions") or 0)
                                   for r in store.values())
                    tot_gpu = sum(float(r.get("gpu_hours") or 0)
                                  for r in store.values())
                    train_compute.update({
                        "models_tracked": len(store),
                        "training_positions": tot_pos,
                        "processed_positions": tot_proc,
                        "gpu_hours": round(tot_gpu, 2)})
                except Exception:
                    pass
                self._send_json({"success": True,
                                 "llm_usage": dash,
                                 "chess_training_compute": train_compute})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)
        elif path == "/api/evaluation/models":
            t_ev = time.perf_counter()
            try:
                mods = get_evaluation_models()
                ms_ev = (time.perf_counter() - t_ev) * 1000.0
                self._log_slow("/api/evaluation/models", ms_ev)
                self._send_json({"success": True, "models": mods},
                                timing={"eval_models": ms_ev})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=500)
        elif path == "/api/evaluation/leaderboard":
            try:
                self._send_json({"success": True, "leaderboard": get_evaluation_leaderboard()})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=500)
        elif path == "/api/evaluation/benchmarks":
            try:
                model_id = query.get("model_id", [None])[0]
                self._send_json({"success": True, "benchmarks": get_evaluation_benchmarks(model_id=model_id, limit=int(query.get("limit", [100])[0]))})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=500)
        elif path == "/api/evaluation/model":
            try:
                model_id = query.get("model_id", [None])[0]
                detail = get_evaluation_model_detail(model_id) if model_id else None
                if detail is None:
                    self._send_json({"success": False, "error": "Модель не найдена"}, status=404)
                else:
                    self._send_json({"success": True, **detail})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=500)
        elif path == "/api/evaluation/jobs":
            with _evaluation_lock:
                self._send_json({"success": True, "jobs": dict(_evaluation_jobs)})
        elif path == "/api/evaluation/ratings":
            try:
                self._send_json({"success": True, "ratings": get_evaluation_ratings()})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=500)
        elif path == "/api/experience_stats":
            try:
                summary = experience_memory.get_memory_summary()
                archive_path = os.path.join(BASE_DIR, "data", "selfplay_archive.jsonl")
                archive_games = 0
                if os.path.exists(archive_path):
                    with open(archive_path, "r", encoding="utf-8") as af:
                        archive_games = sum(1 for _ in af)
                summary["archived_games"] = archive_games
                self._send_json(summary)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
        elif path == "/api/auto_play_sessions":
            sessions = stats_tracker.get_auto_play_sessions()
            self._send_json({"success": True, "sessions": sessions})
        elif path == "/api/active_auto_play_session":
            session = get_active_auto_play_session()
            self._send_json({"success": True, "session": session})
        elif path == "/api/evolution/status":
            try:
                from training.evolution import status_view
                self._send_json({"success": True, "evolution": status_view()})
            except Exception as e:
                import traceback as _tb
                _tb.print_exc()
                self._send_json({"success": False, "error": str(e)}, status=500)
        elif path.startswith("/api/arena/") or path.startswith("/api/registry/"):
            try:
                from arena.api import handle_get
                t_api = time.perf_counter()
                result = handle_get(path, query)
                ms = (time.perf_counter() - t_api) * 1000.0
                self._log_slow(path, ms)
                if result is None:
                    self.send_error(404, "Not found")
                else:
                    self._send_json(result, timing={"api": ms})
            except Exception as e:
                import traceback as _tb
                _tb.print_exc()
                self._send_json({"success": False, "error": str(e)}, status=500)
        else:
            self.send_error(404, "File not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", 0))
        body_bytes = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(body_bytes.decode("utf-8"))
        except Exception:
            data = {}

        if path == "/api/device":
            try:
                switch_nnue_device(
                    data.get("mode"), game_id=data.get("game_id"))
                self._send_json({"success": True, **_device_status()})
            except Exception as exc:
                self._send_json({"success": False,
                                 "error": f"{type(exc).__name__}: {exc}",
                                 **_device_status()},
                                status=(409 if isinstance(
                                    exc, (TimeoutError, RuntimeError)) else 400))
        elif path == "/api/create_game":
            gid, g = GLOBAL_GAME_MANAGER.create_game(
                name=data.get("name"),
                white_model=data.get("white_model"),
                black_model=data.get("black_model")
            )
            self._send_json({
                "success": True,
                "game_id": gid,
                "name": g.name,
                "state": g.to_dict(),
                "games": GLOBAL_GAME_MANAGER.list_games()
            })

        elif path == "/api/delete_game":
            gid = data.get("game_id")
            GLOBAL_BACKGROUND_RUNNER.stop([gid] if gid else None)
            ok = GLOBAL_GAME_MANAGER.delete_game(gid)
            self._send_json({
                "success": ok,
                "game_id": gid,
                "games": GLOBAL_GAME_MANAGER.list_games()
            })

        elif path == "/api/clear_games":
            try:
                GLOBAL_BACKGROUND_RUNNER.stop()
                with GLOBAL_MATCH_SERIES.lock:
                    for sid, series in GLOBAL_MATCH_SERIES.series.items():
                        if series.get("status") == "running":
                            series["status"] = "stopped"
                            series["finished_at"] = time.time()
                    GLOBAL_MATCH_SERIES.series.clear()
                removed = GLOBAL_GAME_MANAGER.clear_all_games()
                ENGINE_POOL.clear()
                self._send_json({
                    "success": True,
                    "removed": removed,
                    "games": GLOBAL_GAME_MANAGER.list_games(),
                    "active_game_id": "default"
                })
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=500)

        elif path == "/api/create_mirror_matches":
            models = list_available_models()
            created_games = []
            skipped_models = []
            for m in models:






                if m.get("llm") and not m.get("available"):
                    skipped_models.append({"name": m["name"], "status": m.get("status")})
                    continue
                m_path = m["id"] if m.get("llm") else m["path"]
                short_title = m["name"].split("(")[0].strip()
                game_name = f"🪞 {short_title} vs {short_title}"
                gid, g = GLOBAL_GAME_MANAGER.create_game(
                    name=game_name,
                    white_model=m_path,
                    black_model=m_path
                )
                created_games.append({
                    "id": gid,
                    "name": game_name,
                    "model_path": m_path,
                    "model_name": short_title
                })







            depth = int(data.get("depth", 4))
            movetime = int(data.get("movetime", 70))
            all_ids = [g["id"] for g in GLOBAL_GAME_MANAGER.list_games() if g["id"] != "default" and not g["is_game_over"]]
            started = GLOBAL_BACKGROUND_RUNNER.start(all_ids, depth=depth, movetime=movetime)
            self._send_json({
                "success": True,
                "created": created_games,
                "skipped": skipped_models,
                "started": started,
                "games": GLOBAL_GAME_MANAGER.list_games()
            })

        elif path == "/api/auto_opponent":
            try:
                gid = str(data.get("game_id") or "default")
            except Exception:
                gid = "default"
            try:
                action = str(data.get("action", "arm") or "arm").lower()
            except Exception:
                action = "arm"
            if action == "disarm":
                GLOBAL_OPPONENT_SCHEDULER.disarm(gid)
                self._send_json({"success": True, "game_id": gid,
                                 "armed": False})
            else:
                try:
                    color = str(data.get("color") or "").lower()
                except Exception:
                    color = ""
                if color not in ("white", "black"):
                    try:
                        game = GLOBAL_GAME_MANAGER.get_game(gid)
                        with game.lock:
                            color = "white" if game.board.turn == chess.WHITE else "black"
                    except Exception:
                        color = "white"
                try:
                    _d = int(data.get("depth", 5))
                except Exception:
                    _d = 5
                try:
                    _m = int(data.get("movetime", 100))
                except Exception:
                    _m = 100
                _d = max(1, min(30, _d))
                _m = max(1, min(30000, _m))
                ok = GLOBAL_OPPONENT_SCHEDULER.arm(
                    gid, color,
                    depth=_d,
                    movetime=_m,
                    model=data.get("model"))
                try:
                    _st = GLOBAL_OPPONENT_SCHEDULER.status(gid)
                except Exception:
                    _st = {}
                self._send_json({"success": bool(ok), "game_id": gid,
                                 "armed": bool(ok), "color": color,
                                 "depth": _d, "movetime": _m,
                                 "opponent_scheduler_armed": bool(_st.get("opponent_scheduler_armed", ok)),
                                 "armed_game_id": _st.get("armed_game_id", gid if ok else None),
                                 "armed_color": _st.get("armed_color", color if ok else None),
                                 "trigger_revision": _st.get("trigger_revision"),
                                 "job_id": _st.get("job_id"),
                                 "job_status": _st.get("job_status")})

        elif path == "/api/move":
            game = self.get_game(data=data)
            uci_move = data.get("move", "")
            try:
                actor = str(data.get("actor") or "human")
            except Exception:
                actor = "human"
            if actor not in ("human", "autoplay"):
                actor = "human"
            ok, res = game.make_move(uci_move, actor=actor)
            if ok:
                try:
                    GLOBAL_OPPONENT_SCHEDULER.after_move(
                        data.get("game_id") or "default")
                except Exception:
                    pass
                self._send_json(
                    {
                        "success": True,
                        "state": game.to_dict(),
                        "is_capture": res.get("is_capture", False),
                    }
                )
            else:
                self._send_json({"success": False, "error": res}, status=400)

        elif path == "/api/ai_move":
            try:
                game = self.get_game(data=data)
                game_id = str(data.get("game_id") or "default")
                scheduler = GLOBAL_OPPONENT_SCHEDULER.status(game_id)
                if scheduler.get("opponent_scheduler_armed"):
                    GLOBAL_OPPONENT_SCHEDULER.after_move(game_id)
                    self._send_json({"success": False, "scheduled": True,
                                     "move": None, "state": game.to_dict(),
                                     "error": "opponent-managed-by-scheduler"})
                    return
                depth = int(data.get("depth", 5))
                movetime = int(data.get("movetime", 100))
                model_param = data.get("model", None)
                best_move, score, stats, pv_str, is_capture, model_name, think_time_ms = (
                    game.compute_ai_move(
                        depth=depth, movetime=movetime, model_path=model_param,
                        depth_scaled=bool(data.get("depth_scaled", False)),
                        commit_guard=lambda: not GLOBAL_OPPONENT_SCHEDULER.status(game_id).get("opponent_scheduler_armed")
                    )
                )
            except Exception as exc:
                self._send_json({"success": False, "move": None,
                                 "error": f"ai_move failed: {type(exc).__name__}: {exc}",
                                 "model": data.get("model", None)}, status=500)
                return
            if best_move is None:
                if stats.get("position_changed"):
                    self._send_json({"success": False, "position_changed": True,
                                     "move": None, "state": game.to_dict(),
                                     "model": model_name}, status=409)
                    return
                self._send_json({"success": False, "move": None, "error": "AI engine could not produce a legal move.", "model": model_name}, status=500)
                return
            try:
                GLOBAL_OPPONENT_SCHEDULER.after_move(
                    data.get("game_id") or "default")
            except Exception:
                pass
            self._send_json(
                {
                    "success": True,
                    "move": best_move,
                    "score": score,
                    "depth": stats.get("depth", depth),
                    "depth_target": stats.get("depth_target"),
                    "depth_target_reached": stats.get("depth_target_reached"),
                    "nodes": stats.get("nodes", 0),
                    "nps": stats.get("nps", 0),
                    "search_budget_ms": stats.get("search_budget_ms"),
                    "pv": pv_str,
                    "is_capture": is_capture,
                    "model": model_name,
                    "think_time_ms": think_time_ms,
                    "avg_time_ms": stats.get("avg_time_ms", 0.0),
                    "state": game.to_dict(include_models=bool(data.get("include_models", False))),
                }
            )

        elif path == "/api/set_models":
            game = self.get_game(data=data)
            w_mod = data.get("white_model")
            b_mod = data.get("black_model")
            try:
                game.set_models(white_model=w_mod, black_model=b_mod)
            except Exception as exc:
                self._send_json({"success": False,
                                 "error": f"set_models failed: {type(exc).__name__}: {exc}"},
                                status=400)
                return
            self._send_json({
                "success": True,
                "state": game.to_dict()
            })

        elif path == "/api/hint":
            game = self.get_game(data=data)
            depth = int(data.get("depth", 4))
            movetime = int(data.get("movetime", 100))
            model_param = data.get("model", None)
            uci_move, san_move, score, pv_str, model_name = game.get_hint(
                depth=depth, movetime=movetime, model_path=model_param
            )
            if uci_move is None:
                self._send_json({
                    "success": False, "move": None,
                    "error": "Hint engine could not produce a legal move.",
                    "model": model_name,
                }, status=500)
                return
            self._send_json({
                "success": True,
                "move": uci_move,
                "san": san_move,
                "score": score,
                "pv": pv_str,
                "model": model_name,
            })

        elif path == "/api/critique_move":
            game = self.get_game(data=data)
            model_param = data.get("model", None)
            report = game.critique_current_move(model_path=model_param)
            self._send_json({"success": True, "report": report})

        elif path == "/api/critique_game":
            game = self.get_game(data=data)
            model_param = data.get("model", None)
            report = game.critique_full_game(model_path=model_param)
            self._send_json({"success": True, "report": report})

        elif path == "/api/new_game":
            game = self.get_game(data=data)
            fen = data.get("fen", None)
            try:
                tc = int(data.get("time_control_ms", 0) or 0)
            except Exception:
                tc = 0
            if tc not in (0, 60000, 180000):
                tc = 0
            try:
                try:
                    _ng_gid = str((data.get("game_id") if isinstance(data, dict) else None) or "default")
                except Exception:
                    _ng_gid = "default"
                try:
                    GLOBAL_OPPONENT_SCHEDULER.disarm(_ng_gid)
                except Exception:
                    pass
                game.new_game(fen, time_control_ms=tc)
                self._send_json(
                    {"success": True, "state": game.to_dict()}
                )
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=400)

        elif path == "/api/undo":
            game = self.get_game(data=data)
            plies = int(data.get("plies", 2))
            game.undo_move(plies=plies)
            self._send_json(
                {"success": True, "state": game.to_dict()}
            )

        elif path == "/api/reset_stats":
            model_param = data.get("model", None)
            stats_tracker.reset_stats(model_param)
            self._send_json({"success": True})

        elif path == "/api/run_quick_selfplay":
            global _selfplay_running
            with _selfplay_lock:
                if _selfplay_running:
                    self._send_json({"success": False, "error": "Self-play уже выполняется"}, status=409)
                    return
                _selfplay_running = True

            num_games = int(data.get("num_games", 5))

            def _run_sp():
                global _selfplay_running
                try:
                    from training.fast_selfplay import run_fast_selfplay
                    run_fast_selfplay(num_games=num_games)
                except Exception as e:
                    print(f"Self-play error: {e}")
                finally:
                    with _selfplay_lock:
                        _selfplay_running = False

            threading.Thread(target=_run_sp, daemon=True).start()
            self._send_json({"success": True, "message": f"Запущено {num_games} партий Self-Play"})

        elif path == "/api/start_auto_play_session":
            session_id = get_or_start_auto_play_session()
            self._send_json({"success": True, "session_id": session_id})

        elif path == "/api/stop_auto_play_session":
            session = get_active_auto_play_session()
            stop_auto_play_session()
            self._send_json({"success": True, "session": session})

        elif path == "/api/auto_play_sessions":
            sessions = stats_tracker.get_auto_play_sessions()
            self._send_json({"success": True, "sessions": sessions})

        elif path == "/api/active_auto_play_session":
            session = get_active_auto_play_session()
            self._send_json({"success": True, "session": session})

        elif path == "/api/all_games/start":
            try:
                depth = int(data.get("depth", 4))
                movetime = int(data.get("movetime", 70))
                ids = [g["id"] for g in GLOBAL_GAME_MANAGER.list_games() if g["id"] != "default" and not g["is_game_over"]]
                started = GLOBAL_BACKGROUND_RUNNER.start(ids, depth=depth, movetime=movetime)
                self._send_json({"success": True, "started": started, "running": [x["id"] for x in GLOBAL_GAME_MANAGER.list_games() if GLOBAL_BACKGROUND_RUNNER.is_running(x["id"])]})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=500)

        elif path == "/api/all_games/stop":
            GLOBAL_BACKGROUND_RUNNER.stop()
            self._send_json({"success": True})

        elif path == "/api/match_series/start":
            try:
                model_a_path = model_path_for_storage(data.get("model_a"))
                model_b_path = model_path_for_storage(data.get("model_b"))
                model_a = {"path": model_a_path, "name": model_display_name(model_a_path)}
                model_b = {"path": model_b_path, "name": model_display_name(model_b_path)}
                result = GLOBAL_MATCH_SERIES.start(
                    model_a, model_b,
                    int(data.get("games", 1)),
                    int(data.get("depth", 4)),
                    int(data.get("movetime", 70)),
                )
                self._send_json({"success": True, "series": result})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=500)

        elif path == "/api/match_series/status":
            sid = data.get("series_id")
            result = GLOBAL_MATCH_SERIES.get(sid)
            if result is None:
                self._send_json({"success": False, "error": "Серия не найдена"}, status=404)
            else:
                self._send_json({"success": True, "series": result})

        elif path == "/api/match_series/stop":
            sid = data.get("series_id")
            result = GLOBAL_MATCH_SERIES.stop(sid)
            if result is None:
                self._send_json({"success": False, "error": "Серия не найдена"}, status=404)
            else:
                self._send_json({"success": True, "series": result})

        elif path == "/api/evaluation/match":
            try:
                model_a = str(data.get("model_a", ""))
                model_b = str(data.get("model_b", ""))
                games = max(2, min(int(data.get("games", 100)), 100000))
                movetime = max(1, int(data.get("movetime", 100)))
                depth = max(1, int(data.get("depth", 8)))
                result = run_model_match(model_a, model_b, games=games, time_control_ms=movetime, depth=depth, seed=int(data.get("seed", 20260914)))
                self._send_json({"success": True, "result": result})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=400)

        elif path == "/api/evaluation/start":
            try:
                model_id = str(data.get("model_id", ""))
                positions = max(1, min(int(data.get("positions", 100000)), 10000000))
                teacher_path = data.get("teacher_path") or os.environ.get("STOCKFISH_PATH")
                if not model_id:
                    raise ValueError("model_id обязателен")
                job_id = f"eval-{int(time.time()*1000)}"
                with _evaluation_lock:
                    _evaluation_jobs[job_id] = {"job_id": job_id, "status": "queued", "model_id": model_id, "positions": positions, "started_at": time.time()}
                def _job():
                    with _evaluation_lock:
                        _evaluation_jobs[job_id]["status"] = "running"
                    try:
                        result = run_position_benchmark(model_id, BenchmarkConfig(positions=positions), teacher_path=teacher_path)
                        with _evaluation_lock:
                            _evaluation_jobs[job_id].update({"status": "completed", "result": result, "finished_at": time.time()})
                    except Exception as exc:
                        with _evaluation_lock:
                            _evaluation_jobs[job_id].update({"status": "failed", "error": str(exc), "finished_at": time.time()})
                threading.Thread(target=_job, daemon=True, name="deep-evaluation").start()
                self._send_json({"success": True, "job_id": job_id, "message": "Глубокий тест запущен в фоне"})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=400)

        elif path == "/api/training/start":
                                                                     
                                                                     
                                                                  
            try:
                from training import web_training as _WT
                with _training_lock:
                    running_gens = {
                        j["spec"]["generation"] for j in
                        _training_jobs.values()
                        if j.get("status") in ("QUEUED", "RUNNING", "PAUSED")}
                chk = _WT.validate_request(
                    BASE_DIR, data.get("generation"),
                    data.get("preset", "NORMAL"), running_gens,
                    epochs=data.get("epochs"), lr=data.get("lr"),
                    batch_size=data.get("batch_size"),
                    workers=data.get("workers", 4),
                    device=data.get("device"))
                if not chk.get("ok"):
                    code = 409 if "already" in str(
                        chk.get("error", "")) else 400
                    self._send_json({"success": False,
                                     "error": chk.get("error")}, status=code)
                else:
                    spec = chk["spec"]
                    job_id = spec["job_id"]
                    with _training_lock:
                        _training_jobs[job_id] = {
                            "job_id": job_id, "status": "QUEUED",
                            "spec": spec, "created_at": time.time(),
                            "error": None}

                    def _train_job():
                        with _training_lock:
                            _training_jobs[job_id]["status"] = "RUNNING"
                            _training_jobs[job_id]["started_at"] = \
                                time.time()
                        try:
                            from training import train_scale as _TS
                            argv = ["--config", spec["config"],
                                    "--version", spec["version"],
                                    "--attempt", spec["attempt"],
                                    "--data", spec["dataset"],
                                    "--out", spec["out"],
                                    "--epochs", str(spec["epochs"]),
                                    "--batch-size",
                                    str(spec["batch_size"]),
                                    "--lr", str(spec["lr"]),
                                    "--workers", str(spec["workers"]),
                                    "--job-id", job_id]
                            if spec.get("parent"):
                                argv += ["--parent", spec["parent"]]
                            if spec.get("device"):
                                argv += ["--device", spec["device"]]
                            rc = _TS.main(argv)
                            if rc != 0:
                                raise RuntimeError(
                                    f"trainer exited rc={rc}")
                            with _training_lock:
                                _training_jobs[job_id]["status"] = \
                                    "COMPLETED"
                                _training_jobs[job_id]["finished_at"] = \
                                    time.time()
                        except Exception as exc:
                            with _training_lock:
                                _training_jobs[job_id]["status"] = "FAILED"
                                _training_jobs[job_id]["error"] = str(exc)
                                _training_jobs[job_id]["finished_at"] = \
                                    time.time()
                    threading.Thread(
                        target=_train_job, daemon=True,
                        name=f"web-train-{job_id}").start()
                    self._send_json({"success": True, "job_id": job_id,
                                     "spec": spec})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)

        elif path == "/api/training/jobs":
                                                                    
                                                                     
            try:
                from training import web_training as _WT
                out = {}
                with _training_lock:
                    jobs = dict(_training_jobs)
                for jid, j in jobs.items():
                    rec = {"job_id": jid, "status": j.get("status"),
                           "error": j.get("error"),
                           "spec": j.get("spec", {}),
                           "created_at": j.get("created_at"),
                           "started_at": j.get("started_at"),
                           "finished_at": j.get("finished_at")}
                    try:
                        pp = _WT.progress_path(BASE_DIR, jid)
                        if os.path.isfile(pp):
                            with open(pp, encoding="utf-8") as _f:
                                rec["progress"] = json.load(_f)
                    except Exception:
                        pass
                    out[jid] = rec
                self._send_json({"success": True, "jobs": out})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)

        elif path in ("/api/training/pause", "/api/training/resume",
                      "/api/training/stop"):
                                                                  
            try:
                from training import web_training as _WT
                job_id = str(data.get("job_id", ""))
                with _training_lock:
                    job = _training_jobs.get(job_id)
                if not job:
                    self._send_json({"success": False,
                                     "error": "unknown job_id"}, status=404)
                elif job.get("status") not in ("QUEUED", "RUNNING",
                                               "PAUSED"):
                    self._send_json({"success": False,
                                     "error": "job not active"}, status=409)
                else:
                    ctl = {"pause": False, "stop": False}
                    try:
                        with open(_WT.control_path(BASE_DIR, job_id),
                                  encoding="utf-8") as _f:
                            ctl.update(json.load(_f))
                    except Exception:
                        pass
                    action = path.rsplit("/", 1)[-1]
                    if action == "pause":
                        ctl.update({"pause": True, "stop": False})
                        new_status = "PAUSED"
                    elif action == "resume":
                        ctl.update({"pause": False, "stop": False})
                        new_status = "RUNNING"
                    else:
                        ctl.update({"stop": True, "pause": False})
                        new_status = "CANCELLED"
                    with open(_WT.control_path(BASE_DIR, job_id) + ".tmp",
                              "w", encoding="utf-8") as _f:
                        json.dump(ctl, _f)
                    os.replace(_WT.control_path(BASE_DIR, job_id) + ".tmp",
                               _WT.control_path(BASE_DIR, job_id))
                    if action == "stop":
                        with _training_lock:
                            _training_jobs[job_id]["status"] = "CANCELLED"
                            _training_jobs[job_id]["finished_at"] = \
                                time.time()
                    else:
                        with _training_lock:
                            if _training_jobs[job_id]["status"] in (
                                    "RUNNING", "PAUSED"):
                                _training_jobs[job_id]["status"] = new_status
                    self._send_json({"success": True, "job_id": job_id,
                                     "action": action})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)},
                                status=500)

        elif path == "/api/compare_models":
            try:
                from training.tournament import run_comparison, MODEL_PRESETS, MODEL_INFO
                model_configs = {}
                for size, info in MODEL_INFO.items():
                    model_configs[info["name"]] = {
                        "model_size": size,
                        "cautious": info["cautious"],
                        "name": info["name"],
                    }
                summary = run_comparison(model_configs, games=10, time_limit_ms=500, depth_cap=8)
                self._send_json({"success": True, "comparison": summary})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=500)

        elif path == "/api/model_presets":
            try:
                from model.network import MODEL_PRESETS
                from config import MODEL_INFO
                presets = {}
                for name, cfg in MODEL_PRESETS.items():
                    presets[name] = {
                        "model_size": cfg["model_size"],
                        "cautious": cfg["cautious"],
                        "info": MODEL_INFO.get(cfg["model_size"], {}),
                    }
                self._send_json({"success": True, "presets": presets})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)}, status=500)

        elif path.startswith("/api/arena/"):
            try:
                from arena.api import handle_post
                result = handle_post(path, data)
                if result is None:
                    self.send_error(404, "Not found")
                else:
                    self._send_json(result)
            except Exception as e:
                import traceback as _tb
                _tb.print_exc()
                self._send_json({"success": False, "error": str(e)}, status=500)

        else:
            self.send_error(404, "Not found")


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def find_free_port(start_port=5000, max_port=5050):
    for port in range(start_port, max_port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start_port


def _bind_default_serving_state(state):
    try:
        ChessRequestHandler.game_state = state
    except Exception:
        pass
    try:
        with GLOBAL_GAME_MANAGER.lock:
            GLOBAL_GAME_MANAGER.games["default"] = state
            GLOBAL_GAME_MANAGER.default_game = state
    except Exception:
        try:
            GLOBAL_GAME_MANAGER.games["default"] = state
            GLOBAL_GAME_MANAGER.default_game = state
        except Exception:
            pass
    return state


def run_web_gui(
    host="127.0.0.1",
    port=None,
    model_path=None,
    open_browser=True,
):
    model_path = (STOCKFISH_MODEL_ID if SAFE_STOCKFISH_ONLY
                  else model_path or get_default_model_path())
    if port is None:
        port = find_free_port(5000)

    print(f"\n==========================================")
    print(f"      ♞ Chess AI - Web Interface         ")
    print(f"==========================================")
    if not SAFE_STOCKFISH_ONLY and not SCREEN_ONLY:
        init_registry()
        try:
            get_evaluation_models()
        except Exception as exc:
            print(f" Evaluation registry warning: {exc}")
    print(f" Доступные модели: {len(list_available_models())}")
    device = resolve_device()
    if SAFE_STOCKFISH_ONLY:
        gpu_name = "отключена — безопасный режим Stockfish"
    elif SCREEN_ONLY:
        gpu_name = "отложена до выбора NNUE-модели"
    else:
        import torch
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "недоступна — установлен CPU-only PyTorch"
    print(f" Устройство: {device.upper()}")
    print(f" GPU: {gpu_name}")
    resolved_default = resolve_model_file(model_path)
    print(f" Модель: {os.path.basename(resolved_default)}")
    print(f" Адрес доски: http://{host}:{port}")
    print(f"==========================================")
    print(" Нажмите Ctrl+C для выхода из сервера.\n")

    if not SAFE_STOCKFISH_ONLY and not SCREEN_ONLY:
        try:
            from gui.bench_queue import start_background_bench_queue
            start_background_bench_queue()
        except Exception as exc:
            print(f" bench-queue warning: {exc}")

    state = ChessGameState(model_path=model_path)
    _bind_default_serving_state(state)

    server = ThreadingHTTPServer((host, port), ChessRequestHandler)

    url = f"http://{host}:{port}"
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nСервер остановлен пользователем.")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_web_gui()
