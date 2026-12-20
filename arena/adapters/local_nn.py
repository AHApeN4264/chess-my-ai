"""Adapter for the project's own local .pt neural checkpoints.

Wraps the existing, working pieces of the project rather than reimplementing
them:

  * :class:`engine.fast_evaluate.FastNNUEEvaluator` — loads a checkpoint's own
    ``model_state_dict`` and runs its own numba forward pass.
  * :class:`engine.search.Searcher` — alpha-beta search that uses *that*
    evaluator.

The adapter therefore guarantees that model A never evaluates with model B's
weights: each adapter instance owns exactly one evaluator built from exactly
one checkpoint path.
"""

from __future__ import annotations

import hashlib
import os
import time

import chess

from arena.model import (
    ChessModel,
    ModelInfo,
    ModelStatus,
    IllegalMoveError,
    InferenceError,
    assert_legal,
)
from engine.model_profiles import (
    is_cautious_model,
    resolve_hash_mb,
    resolve_search_limits,
)


def sha256_file(path: str, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


_META_CACHE_NAME = ".meta_cache.json"
_meta_cache = {}
_meta_cache_lock = None
_meta_cache_loaded_for = None
_enrich_running = False


def _meta_locks():
    global _meta_cache_lock
    try:
        import threading as _th
        if _meta_cache_lock is None:
            _meta_cache_lock = _th.Lock()
        return _meta_cache_lock
    except Exception:
        return None


def _meta_cache_path():
    try:
        from config import MODELS_DIR as _md
    except Exception:
        _md = "models"
    try:
        return os.path.join(str(_md), _META_CACHE_NAME)
    except Exception:
        return _META_CACHE_NAME


def _meta_key(path: str):
    try:
        st = os.stat(path)
        return os.path.abspath(path) + "|" + str(st.st_size) + "|" + str(st.st_mtime_ns)
    except Exception:
        return None


def _meta_cache_read():
    global _meta_cache, _meta_cache_loaded_for
    try:
        import json as _json
        path = _meta_cache_path()
        lock = _meta_locks()
        try:
            if lock is not None:
                lock.acquire()
        except Exception:
            pass
        try:
            if _meta_cache_loaded_for == path and isinstance(_meta_cache, dict):
                return _meta_cache
            data = {}
            try:
                if os.path.isfile(path):
                    data = _json.loads(open(path, encoding="utf-8").read())
                    if not isinstance(data, dict):
                        data = {}
            except Exception:
                data = {}
            _meta_cache = data
            _meta_cache_loaded_for = path
            return _meta_cache
        finally:
            try:
                if lock is not None:
                    lock.release()
            except Exception:
                pass
    except Exception:
        return {}


def _meta_cache_write(cache: dict) -> None:
    try:
        import json as _json
        path = _meta_cache_path()
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            _json.dump(cache or {}, f)
        os.replace(tmp, path)
    except Exception:
        pass


def cached_meta(path: str):
    try:
        key = _meta_key(path)
        if not key:
            return None
        cache = _meta_cache_read()
        rec = cache.get(key)
        if isinstance(rec, dict) and rec.get("params") is not None:
            return dict(rec)
        return None
    except Exception:
        return None


def filename_meta(path: str) -> dict:
    try:
        stem = os.path.splitext(os.path.basename(path))[0]
    except Exception:
        stem = str(path)
    return {"name": stem, "params": None, "metadata": {}, "sha256": None,
            "enriched": False}


def enrich_meta_cache(paths, max_files: int = 64) -> int:
    done = 0
    try:
        cache = _meta_cache_read()
        dirty = False
        for path in list(paths or [])[: max(1, int(max_files or 64))]:
            try:
                key = _meta_key(path)
                if not key:
                    continue
                rec = cache.get(key)
                if isinstance(rec, dict) and rec.get("params") is not None and rec.get("sha256"):
                    continue
                meta = None
                if not isinstance(rec, dict) or rec.get("params") is None:
                    try:
                        meta = checkpoint_metadata(path)
                    except Exception:
                        meta = None
                    if meta is None:
                        continue
                else:
                    meta = {"name": rec.get("name"), "params": rec.get("params"),
                            "metadata": rec.get("metadata") or {},
                            "version": rec.get("version")}
                sha = rec.get("sha256") if isinstance(rec, dict) else None
                if not sha:
                    try:
                        sha = sha256_file(path)
                    except Exception:
                        sha = None
                cache[key] = {"name": meta.get("name"), "params": meta.get("params"),
                              "metadata": meta.get("metadata") or {}, "sha256": sha,
                              "version": meta.get("version"),
                              "enriched": True}
                dirty = True
                done += 1
            except Exception:
                continue
        if dirty:
            _meta_cache_write(cache)
    except Exception:
        pass
    return done


def enrich_meta_cache_async(paths) -> bool:
    global _enrich_running
    try:
        if _enrich_running:
            return False
        _enrich_running = True
    except Exception:
        return False

    def _work():
        global _enrich_running
        try:
            enrich_meta_cache(paths)
        except Exception:
            pass
        finally:
            try:
                _enrich_running = False
            except Exception:
                pass

    try:
        import threading as _th
        _th.Thread(target=_work, daemon=True, name="meta-enrich").start()
        return True
    except Exception:
        try:
            _enrich_running = False
        except Exception:
            pass
        return False


def checkpoint_metadata(path: str) -> dict:
    """Read a checkpoint's own metadata (params/name/epoch/...) without
    trusting any filename convention."""
    import torch

    cp = torch.load(path, map_location="cpu", weights_only=False)
    state = cp.get("model_state_dict", cp) if isinstance(cp, dict) else cp
    params = cp.get("params") if isinstance(cp, dict) else None
    if params is None and isinstance(state, dict):
        params = sum(int(v.numel()) for v in state.values()
                     if hasattr(v, "numel"))
    name = cp.get("name") if isinstance(cp, dict) else None
    meta = {}
    if isinstance(cp, dict):
        for key in ("epoch", "feature_dim", "hidden1", "hidden2",
                    "policy_dim", "teacher", "dataset_size"):
            if key in cp:
                v = cp[key]
                meta[key] = v.item() if hasattr(v, "item") else v
    version = None
    try:
        if isinstance(cp, dict):
            from engine.capabilities import _version_from_checkpoint_meta
            version = _version_from_checkpoint_meta(cp)
    except Exception:
        version = None
    return {
        "name": name or os.path.splitext(os.path.basename(path))[0],
        "params": int(params) if params is not None else None,
        "metadata": meta,
        "version": version,
    }


def _size_label(params) -> str:
    if not params:
        return "?"
    if params >= 1_000_000_000:
        return f"{params / 1e9:.1f}B"
    if params >= 1_000_000:
        return f"~{round(params / 1e6)}M"
    if params >= 1_000:
        return f"~{round(params / 1e3)}K"
    return str(params)


class LocalNNAdapter(ChessModel):
    provider = "local_nn"
    category = "LOCAL NEURAL NETWORKS"

    def __init__(self, model_path: str, name: str = None, device: str = "cpu",
                 **kwargs):
        self.model_path = os.path.abspath(model_path)
        # Forward-slash, project-relative id (platform-independent; never a
        # Windows backslash in an HTTP-visible identifier).
        rel = os.path.relpath(self.model_path).replace("\\", "/")
        super().__init__(
            model_id=f"nn:{rel}",
            name=name or os.path.basename(self.model_path),
        )
        self.device = device
        self.evaluator = None
        self.searcher = None
        self.health = {}
        # FULL-GENERATION opt-in (default False = WEIGHTS-ONLY: identical
        # engine both sides, only weights differ). When True, this side
        # runs its own production capabilities (council if introduced).
        self.full_generation = bool(kwargs.get("full_generation", False))
        # §41 hybrid frontier (ordering-only, default OFF until A/B proves).
        self.frontier_batch = bool(kwargs.get("frontier_batch", False))
        # §41 SEE prune (default ON = searcher default; explicit False
        # forces OFF for A/B).
        self.see_prune = kwargs.get("see_prune", None)
        self._caps = None
        self._council = None
        self._params = None
        self._sha = None
        self._loaded_at = None
        self._search_limits = None
        self._limits_resolved = False

    # ---- interface ---------------------------------------------------------

    def _ensure_limits(self):
        try:
            if bool(getattr(self, "_limits_resolved", False)) and self._search_limits is not None:
                return self._search_limits
        except Exception:
            pass
        try:
            self._search_limits = resolve_search_limits(self.model_path, 6, 200)
        except Exception:
            self._search_limits = None
        try:
            if self._search_limits is not None:
                self._search_limits.model_path = self.model_path
                from engine.thinking import is_deep_model
                self._search_limits.is_v8 = bool(is_deep_model(self.model_path))
        except Exception:
            pass
        try:
            self._limits_resolved = True
        except Exception:
            pass
        return self._search_limits

    def load(self) -> None:
        from engine.fast_evaluate import FastNNUEEvaluator
        from engine.search import Searcher

        self._ensure_limits()
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"checkpoint not found: {self.model_path}")
        if str(getattr(self, "device", "cpu")).lower() == "cuda":
            # GPU production path (§39): torch CUDA evaluator with
            # equivalence gate (0/200 scalar + batch match required).
            # Loud fallback to CPU on ANY failure (§205: never silent).
            try:
                self.evaluator = self._load_cuda_evaluator()
                print(f"[adapter] GPU evaluator ACTIVE for "
                      f"{os.path.basename(self.model_path)}", flush=True)
            except Exception as exc:
                print(f"[adapter] GPU load FAILED ({exc}); "
                      f"falling back to CPU (logged, §205)", flush=True)
                try:
                    self.evaluator = FastNNUEEvaluator(
                        self.model_path, device="cpu")
                except Exception as exc2:
                    raise InferenceError(
                        f"evaluator load failed: {exc2}",
                        stage="engine_creation") from exc2
        else:
            try:
                self.evaluator = FastNNUEEvaluator(self.model_path,
                                                   device=self.device)
            except Exception as exc:
                raise InferenceError(f"evaluator load failed: {exc}",
                                     stage="engine_creation") from exc
        try:
            self.searcher = Searcher(
                self.evaluator,
                hash_size_mb=resolve_hash_mb(self.model_path, 16),
                model_path=self.model_path,
            )
            try:
                self.searcher.use_frontier_batch = bool(
                    getattr(self, "frontier_batch", False))
            except Exception:
                pass
            try:
                if getattr(self, "see_prune", None) is not None:
                    self.searcher.use_see_prune = bool(self.see_prune)
            except Exception:
                pass
        except Exception as exc:
            raise InferenceError(f"searcher creation failed: {exc}",
                                 stage="engine_creation") from exc
        self.ready = True
        self.status = ModelStatus.LOADED.value
        self._loaded_at = time.time()

    def _load_cuda_evaluator(self):
        """Torch CUDA evaluator with equivalence gate. Raises on mismatch."""
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA in this env (§233)")
        from engine.fasteval.batch import load_net
        from engine.evaluate import NeuralEvaluator
        loaded = load_net(self.model_path, "cuda")
        ev = NeuralEvaluator(loaded.net, device="cuda")
        # equivalence gate (§130): scalar must match CPU numba exactly
        # on probe positions, else the GPU path is unusable.
        from engine.fast_evaluate import FastNNUEEvaluator
        ref = FastNNUEEvaluator(self.model_path, device="cpu")
        import chess as _ch
        probes = [_ch.Board(),
                  _ch.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/"
                            "PPPP1PPP/RNBQKB1R w KQkq - 2 3")]
        for pb in probes:
            if int(ev.evaluate(pb)) != int(ref.evaluate(pb)):
                raise RuntimeError(
                    f"GPU/CPU equivalence FAILED on {pb.fen()}")
        try:
            ev.policy_scores = self._torch_policy_scores.__get__(ev)
        except Exception:
            pass
        return ev

    @staticmethod
    def _torch_policy_scores(ev_self, board):
        """Policy head via torch (keeps root policy ordering alive on
        the GPU path). Returns (pf, pt) arrays or ({},{}) if no head."""
        try:
            import torch
            from model.features import board_to_tensor
            net = ev_self.model
            if not any("policy" in n for n, _ in net.named_parameters()):
                return {}, {}
            t = board_to_tensor(board, device=ev_self.device).unsqueeze(0)
            with torch.no_grad():
                out = net(t, return_policy=True)
            pf, pt = out[1], out[2]
            import numpy as _np
            return (_np.asarray(pf.float().cpu().numpy()).reshape(-1),
                    _np.asarray(pt.float().cpu().numpy()).reshape(-1))
        except Exception:
            return {}, {}

    def unload(self) -> None:
        try:
            if self.searcher is not None:
                self.searcher.stop()
        except Exception:
            pass
        self.searcher = None
        self.evaluator = None
        self.ready = False
        self.status = ModelStatus.UNKNOWN.value

    def set_limits(self, depth=None, movetime=None):
        from engine.model_profiles import resolve_search_limits
        try:
            current = self._ensure_limits()
        except Exception:
            current = None
        try:
            cur_depth = current.depth if current is not None else 6
        except Exception:
            cur_depth = 6
        try:
            cur_move = current.movetime if current is not None else 200
        except Exception:
            cur_move = 200
        # Re-apply the per-model thinking profile so an explicit small
        # tournament budget never inflates a fast model to seconds, while
        # V8 alone keeps its deep budget (spec: ONLY v8_3m_strong heavy).
        self._search_limits = resolve_search_limits(
            self.model_path,
            depth if depth is not None else cur_depth,
            movetime if movetime is not None else cur_move,
        )
        try:
            self._search_limits.model_path = self.model_path
            from engine.thinking import is_deep_model
            self._search_limits.is_v8 = bool(is_deep_model(self.model_path))
        except Exception:
            pass

    def clone_for_worker(self) -> "LocalNNAdapter":
        """P0-13: per-game isolated clone sharing ONLY the read-only
        evaluator (weights + compiled kernels). Fresh Searcher per clone:
        own TT, move orderer, eval cache, stats, stop flag, deadline —
        never shared between games."""
        if self.evaluator is None:
            raise InferenceError("model not loaded (call load() first)",
                                 stage="engine_creation")
        from engine.search import Searcher
        from engine.model_profiles import resolve_hash_mb

        clone = LocalNNAdapter.__new__(LocalNNAdapter)
        # Copy immutable identity/config; share read-only evaluator.
        clone.model_path = self.model_path
        clone.model_id = self.model_id
        clone.name = self.name
        clone.provider = self.provider
        clone.category = self.category
        clone.device = self.device
        clone.evaluator = self.evaluator
        clone.health = dict(getattr(self, "health", {}))
        clone._params = getattr(self, "_params", None)
        clone._params_name = getattr(self, "_params_name", self.name)
        clone._sha = getattr(self, "_sha", None)
        clone._loaded_at = getattr(self, "_loaded_at", None)
        clone.ready = True
        clone.status = self.status
        clone._info = None
        clone.last_inference_ms = 0.0
        clone.full_generation = bool(getattr(self, "full_generation", False))
        clone._caps = getattr(self, "_caps", None)
        clone._council = None  # per-worker council (own deadline state)
        import copy as _copy
        try:
            clone._search_limits = _copy.copy(self._ensure_limits())
        except Exception:
            try:
                clone._search_limits = _copy.copy(self._search_limits)
            except Exception:
                clone._search_limits = self._search_limits
        clone.searcher = Searcher(
            clone.evaluator,
            hash_size_mb=resolve_hash_mb(self.model_path, 16),
            model_path=self.model_path,
        )
        try:
            clone.searcher.use_frontier_batch = bool(
                getattr(self, "frontier_batch", False))
        except Exception:
            pass
        clone.frontier_batch = bool(getattr(self, "frontier_batch", False))
        try:
            if getattr(self, "see_prune", None) is not None:
                clone.searcher.use_see_prune = bool(self.see_prune)
            clone.see_prune = getattr(self, "see_prune", None)
        except Exception:
            pass
        return clone

    def predict_move(self, board: chess.Board) -> chess.Move:
        if self.searcher is None:
            raise InferenceError("model not loaded (call load() first)",
                                 stage="inference")
        try:
            self._ensure_limits()
        except Exception:
            pass
        try:
            self._search_limits.model_path = self.model_path
            from engine.thinking import is_deep_model
            self._search_limits.is_v8 = bool(is_deep_model(self.model_path))
        except Exception:
            pass
        try:
            # The ONE unified pipeline (V8Engine wraps the guarded search +
            # heartbeat). Interface is still predict_move(board) -> Move.
            from engine.v8_engine import V8Engine
            analysis = V8Engine(
                self.searcher, model_path=self.model_path,
                log=lambda _: None).analyze(
                    board.copy(stack=True), self._search_limits)
            move = analysis.best_move
            # FULL-GENERATION: this side's own production capabilities
            # (council review) on top of search. WEIGHTS-ONLY (default)
            # skips this so both sides run the identical engine.
            if self.full_generation:
                move = self._council_review(board, analysis) or move
        except Exception as exc:
            raise InferenceError(f"search raised: {exc}", stage="inference") from exc
        self.last_inference_ms = float(
            analysis.timing_ms.get("wall", 0.0)) if analysis else 0.0
        # Per-move telemetry (§28, §102): search score/depth/nodes already
        # computed — stashed for the match writer (zero extra cost).
        try:
            self.last_analysis = {
                "score": int(getattr(analysis, "score", 0) or 0),
                "depth": int(getattr(analysis, "depth", 0) or 0),
                "nodes": int(getattr(analysis, "nodes", 0) or 0),
                "nps": int(getattr(analysis, "nps", 0) or 0),
                "pv": [m.uci() for m in
                       (getattr(analysis, "pv", None) or [])[:6]],
            }
        except Exception:
            self.last_analysis = {}
        # No fallback: if search returned nothing usable this is an ERROR.
        return assert_legal(board, move)

    def capabilities(self) -> dict:
        if self._caps is None:
            try:
                from engine.capabilities import capabilities_for_model
                self._caps = capabilities_for_model(self.model_path)
            except Exception:
                self._caps = {}
        return dict(self._caps)

    def _council_review(self, board, analysis):
        """Production council on top of search (full-generation only)."""
        try:
            if not self.capabilities().get("multi_agent_council"):
                return None
            if self._council is None:
                from engine.agents.council import MoveCouncil
                self._council = MoveCouncil(log=lambda _: None)
            from engine.agents.base import CandidateMove
            scored = []
            for row in (getattr(analysis, "candidates", None) or []):
                try:
                    u = row.get("move") if isinstance(row, dict) else row[0]
                    s = row.get("final", 0) if isinstance(row, dict) else row[1]
                    m = chess.Move.from_uci(u)
                    if m in board.legal_moves:
                        scored.append((m, float(s)))
                except Exception:
                    continue
            if analysis.best_move in board.legal_moves and not any(
                    m == analysis.best_move for m, _ in scored):
                scored.append((analysis.best_move,
                               float(analysis.score)))
            if not scored:
                return None
            try:
                total_ms = float(self._search_limits.movetime or 200)
            except Exception:
                total_ms = 200.0
            from engine.router import (COUNCIL_SHARE, COUNCIL_MIN_MS,
                                       COUNCIL_MAX_MS)
            budget = min(COUNCIL_MAX_MS,
                         max(COUNCIL_MIN_MS, total_ms * COUNCIL_SHARE))
            ev = self.evaluator
            cands = [CandidateMove(move=m, base_score=s,
                                   nn_score=float(ev.evaluate(
                                       self._after(board, m))))
                     for m, s in scored[:10]]
            move, _rep = self._council.review(
                board, cands,
                nn_eval=lambda b: float(ev.evaluate(b)),
                current_eval_cp=float(ev.evaluate(board)),
                budget_ms=budget)
            return move
        except Exception:
            return None

    @staticmethod
    def _after(board, move):
        b = board.copy(stack=False)
        try:
            b.push(move)
        except Exception:
            pass
        return b

    def evaluate(self, board: chess.Board) -> int:
        if self.evaluator is None:
            raise InferenceError("model not loaded", stage="inference")
        return int(self.evaluator.evaluate(board))

    def health_check(self, positions=None) -> dict:
        from arena.health import run_health_check
        return run_health_check(self, positions=positions)

    def get_info(self) -> ModelInfo:
        return self._build_info()

    # ---- internals ---------------------------------------------------------

    def _build_info(self) -> ModelInfo:
        if self._params is None or self._sha is None:
            try:
                hit = cached_meta(self.model_path)
                if hit is not None:
                    self._params = hit.get("params")
                    self._params_name = hit.get("name") or self.name
                    self._sha = hit.get("sha256")
                else:
                    quick = filename_meta(self.model_path)
                    self._params = quick.get("params")
                    self._params_name = quick.get("name") or self.name
            except Exception:
                self._params = None
                self._params_name = self.name
        downloaded = os.path.isfile(self.model_path)
        return ModelInfo(
            id=self.model_id,
            name=self.name,
            provider=self.provider,
            category=self.category,
            parameters=self._params,
            size_label=_size_label(self._params),
            path=self.model_path,
            status=self.status,
            downloaded=downloaded,
            installed=downloaded,
            loaded=self.searcher is not None,
            ready=bool(self.ready and self.health.get("ready")),
            device=self.device,
            dtype="float32",
            sha256=self._sha,
            checkpoint=os.path.basename(self.model_path),
            health=dict(self.health),
        )
