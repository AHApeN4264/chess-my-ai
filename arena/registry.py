"""Model registry: one place that describes every available participant.

Sources:
  * LOCAL NEURAL NETWORKS — every usable ``models/*.pt`` checkpoint
    (built with :class:`LocalNNAdapter`, real params/SHA256/device).
  * OLLAMA — Qwen and other tags actually installed in the local daemon,
    discovered from the REAL Ollama ``/api/tags`` list.
  * HUGGING FACE — local transformer models under ``models/huggingface/`` and
    a curated, clearly-labelled list of "not downloaded" candidates.
  * REFERENCE ENGINES — Stockfish, if a binary is present.

The registry keeps models in memory and persists a lightweight catalog to
``data/arena/registry.json`` so the UI can show what it saw last run.
"""

from __future__ import annotations

import json
import os
import time

from config import MODELS_DIR, DATA_DIR


ARENA_DIR = os.path.join(DATA_DIR, "arena")
HF_DIR = os.path.join(MODELS_DIR, "huggingface")
CATALOG_PATH = os.path.join(ARENA_DIR, "registry.json")


def _ensure_dirs(arena_dir=ARENA_DIR, hf_dir=HF_DIR):
    os.makedirs(arena_dir, exist_ok=True)
    os.makedirs(hf_dir, exist_ok=True)

# Size buckets used by the UI filter (task section 14).
_SIZE_RANGES = {
    "all": (None, None),
    "<50M": (None, 50_000_000),
    "50M-100M": (50_000_000, 100_000_000),
    "100M-500M": (100_000_000, 500_000_000),
    "500M-1B": (500_000_000, 1_000_000_000),
    "1B-2B": (1_000_000_000, 2_000_000_000),
    ">2B": (2_000_000_000, None),
}


# The curated catalog lives in arena/catalog.py (real, public repo_ids).
from arena.catalog import (  # noqa: E402
    HF_CATALOG, OLLAMA_CATALOG, dedupe as _dedupe,
)


_HF_PARAMS_CACHE_NAME = ".hf_params_cache.json"
_hf_params_cache = {}
_hf_params_enrich_running = False


def _hf_params_cache_path():
    try:
        return os.path.join(str(MODELS_DIR), _HF_PARAMS_CACHE_NAME)
    except Exception:
        return _HF_PARAMS_CACHE_NAME


def _hf_params_cache_load():
    global _hf_params_cache
    try:
        import json as _json
        path = _hf_params_cache_path()
        if os.path.isfile(path):
            data = _json.loads(open(path, encoding="utf-8").read())
            if isinstance(data, dict):
                _hf_params_cache = {str(k): v for k, v in data.items()}
    except Exception:
        pass
    return _hf_params_cache


def _hf_params_cache_save() -> None:
    try:
        import json as _json
        path = _hf_params_cache_path()
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            _json.dump(dict(_hf_params_cache or {}), f)
        os.replace(tmp, path)
    except Exception:
        pass


def _hf_params_enrich_async(repo_ids) -> bool:
    global _hf_params_enrich_running
    try:
        if _hf_params_enrich_running:
            return False
        _hf_params_enrich_running = True
    except Exception:
        return False

    def _work():
        global _hf_params_enrich_running
        try:
            _hf_params_cache_load()
            dirty = False
            for rid in list(repo_ids or []):
                try:
                    key = str(rid)
                    if _hf_params_cache.get(key) is not None:
                        continue
                    from huggingface_hub import hf_hub_download
                    import json as _json
                    path = hf_hub_download(key, "config.json")
                    with open(path, encoding="utf-8") as f:
                        cfg = _json.load(f)
                    _hf_params_cache[key] = {"params": _hf_params_from_config_dict(cfg)}
                    dirty = True
                except Exception:
                    continue
            if dirty:
                _hf_params_cache_save()
        except Exception:
            pass
        finally:
            try:
                _hf_params_enrich_running = False
            except Exception:
                pass

    try:
        import threading as _th
        _th.Thread(target=_work, daemon=True, name="hf-params-enrich").start()
        return True
    except Exception:
        try:
            _hf_params_enrich_running = False
        except Exception:
            pass
        return False


def _hf_params_from_config_dict(cfg: dict):
    try:
        v = cfg.get("vocab_size")
        h = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
        layers = (cfg.get("num_hidden_layers") or cfg.get("n_layer")
                  or cfg.get("num_layers"))
        inter = (cfg.get("intermediate_size") or cfg.get("n_inner")
                 or cfg.get("ffn_dim"))
        if not (v and h and layers):
            return None
        if not inter:
            inter = 4 * h
        attn = 4 * h * h + 4 * h
        mlp = 2 * h * inter + inter + h
        per_layer = attn + mlp
        n_heads = cfg.get("num_attention_heads") or 1
        head_dim = h // max(1, n_heads)
        kv_heads = cfg.get("num_key_value_heads") or n_heads
        if kv_heads != n_heads:
            attn = (h * h + 2 * h * (kv_heads * head_dim) + h * h) + 4 * h
            per_layer = attn + mlp
        return int(v * h + layers * per_layer + h)
    except Exception:
        return None


def _hf_config_params(repo_id: str):
    try:
        _hf_params_cache_load()
        hit = _hf_params_cache.get(str(repo_id))
        if isinstance(hit, dict) and hit.get("params") is not None:
            return int(hit["params"])
    except Exception:
        pass
    try:
        from huggingface_hub import hf_hub_download
        import json as _json
        path = hf_hub_download(repo_id, "config.json")
        with open(path, encoding="utf-8") as f:
            cfg = _json.load(f)
    except Exception:
        return None
    total = _hf_params_from_config_dict(cfg if isinstance(cfg, dict) else {})
    try:
        _hf_params_cache[str(repo_id)] = {"params": total}
        _hf_params_cache_save()
    except Exception:
        pass
    return total

# Backwards-compatible aliases (older code imported these names).
HF_CANDIDATES = [{"id": r["id"], "params_label": r["label"]}
                 for r in _dedupe(HF_CATALOG)]
OLLAMA_CANDIDATES = [{"tag": r["tag"], "label": r["label"]}
                     for r in OLLAMA_CATALOG]


class ModelRegistry:
    """Discovers and holds every model the arena can use."""

    def __init__(self, catalog_path=None, *, models_dir=None, hf_dir=None,
                 store=None):
        if catalog_path is None and any(
                value is not None for value in (models_dir, hf_dir, store)):
            raise ValueError(
                "catalog_path is required for custom registry injection")
        self._isolated = catalog_path is not None
        catalog_value = os.fspath(
            CATALOG_PATH if catalog_path is None else catalog_path)
        if not catalog_value:
            raise ValueError("catalog_path must be non-empty")
        self.catalog_path = os.path.abspath(catalog_value)
        catalog_dir = os.path.dirname(os.path.abspath(self.catalog_path))
        self.models_dir = os.fspath(
            models_dir if models_dir is not None else
            (MODELS_DIR if not self._isolated else
             os.path.join(catalog_dir, "models")))
        self.hf_dir = os.fspath(
            hf_dir if hf_dir is not None else
            (HF_DIR if not self._isolated else
             os.path.join(catalog_dir, "huggingface")))
        self.models_dir = os.path.abspath(self.models_dir)
        self.hf_dir = os.path.abspath(self.hf_dir)
        self.store = store
        _ensure_dirs(catalog_dir, self.hf_dir)
        self._models = {}          # model_id -> ChessModel
        self._discovered_at = None
        self._logs = []

    # ---- discovery ---------------------------------------------------------

    def load_persisted(self) -> list:
        try:
            import json as _json
            if not os.path.isfile(self.catalog_path):
                return []
            with open(self.catalog_path, encoding="utf-8") as f:
                data = _json.load(f)
            models = data.get("models") if isinstance(data, dict) else None
            if not isinstance(models, list) or not models:
                return []
            return models
        except Exception:
            return []

    def discover_async(self, include_hf_candidates: bool = True) -> None:
        try:
            import threading as _th
            if getattr(self, "_discover_running", False):
                return
            self._discover_running = True
        except Exception:
            return

        def _work():
            try:
                self.discover(include_hf_candidates=include_hf_candidates,
                              force=True)
            except Exception:
                pass
            finally:
                try:
                    self._discover_running = False
                except Exception:
                    pass
        try:
            _th.Thread(target=_work, daemon=True,
                       name="registry-discover").start()
        except Exception:
            try:
                self._discover_running = False
            except Exception:
                pass

    def discover(self, include_hf_candidates: bool = True,
                 force: bool = False) -> list:
        if self._models and not force:
            return self.list_models()
        self._models = {}
        self._discovered_at = time.time()
        self._discover_local_nn()
        self._discover_ollama()
        self._discover_hf(include_candidates=include_hf_candidates)
        self._discover_stockfish()
        self._persist_catalog()
        if not self._isolated:
            try:
                from arena.adapters.local_nn import enrich_meta_cache_async
                _nn_paths = [m.model_path for m in self._models.values()
                             if getattr(m, "provider", "") == "local_nn"
                             and getattr(m, "model_path", None)]
                if _nn_paths:
                    enrich_meta_cache_async(_nn_paths)
            except Exception:
                pass
            try:
                _hf_ids = [m.repo_id for m in self._models.values()
                           if getattr(m, "provider", "") == "huggingface"
                           and getattr(m, "repo_id", None)]
                if _hf_ids:
                    _hf_params_enrich_async(_hf_ids)
            except Exception:
                pass
        return self.list_models()

    def _log(self, msg: str):
        line = f"[MODELREG] {msg}"
        print(line, flush=True)
        self._logs.append(line)

    def _discover_local_nn(self):
        import glob
        patterns = [os.path.join(self.models_dir, "*.pt"),
                    os.path.join(self.models_dir, "checkpoints", "*.pt")]
        from arena.adapters.local_nn import LocalNNAdapter
        seen = set()
        for pattern in patterns:
            for path in sorted(glob.glob(pattern)):
                base = os.path.basename(path)
                if "int8" in base.lower() or base in seen:
                    continue
                seen.add(base)
                adapt = LocalNNAdapter(path, name=base)
                # Cache cheap metadata (does not run inference).
                try:
                    info = adapt.get_info()
                except Exception as exc:
                    self._log(f"local_nn {base}: {exc}")
                    continue
                self._models[adapt.model_id] = adapt
        self._log(f"local_nn: {len([m for m in self._models.values() if m.provider == 'local_nn'])} found")

    def _discover_ollama(self):
        from arena.adapters.ollama_adapter import OllamaAdapter
        adapter = OllamaAdapter("__probe__")
        reachable = adapter.daemon_reachable()
        installed = adapter.list_installed() if reachable else []
        self._ollama_reachable = reachable
        self._ollama_installed = installed
        self._log(f"ollama reachable={reachable} installed={len(installed)}")
        # Registered candidates (installed or not).
        for cand in OLLAMA_CANDIDATES:
            a = OllamaAdapter(cand["tag"], display_name=cand["label"])
            a._listed_info = {"reachable": reachable}
            self._models[a.model_id] = a
        # Any other installed tags the user has (not just qwen).
        for tag in installed:
            mid = f"ollama:{tag}"
            if mid not in self._models:
                self._models[mid] = OllamaAdapter(tag)
        try:
            import threading as _th

            def _refresh():
                try:
                    probe = OllamaAdapter("__probe__")
                    ok = probe.daemon_reachable()
                    tags = probe.list_installed() if ok else []
                    self._ollama_reachable = ok
                    self._ollama_installed = tags
                    for tag in tags:
                        mid = f"ollama:{tag}"
                        if mid not in self._models:
                            self._models[mid] = OllamaAdapter(tag)
                except Exception:
                    pass

            _th.Thread(target=_refresh, daemon=True, name="ollama-refresh").start()
        except Exception:
            pass

    def _discover_hf(self, include_candidates=True):
        from arena.adapters.huggingface_adapter import HuggingFaceAdapter
        # The full, real catalog (sorted later by the UI/registry by params).
        if include_candidates:
            for cand in _dedupe(HF_CATALOG):
                mid = f"hf:{cand['id']}"
                if mid in self._models:
                    continue
                a = HuggingFaceAdapter(cand["id"],
                                       display_name=cand["id"].split("/")[-1],
                                       params_label=cand.get("label"))
                self._models[mid] = a
        # Any local dir not in the catalog (user-provided).
        if os.path.isdir(self.hf_dir):
            for name in sorted(os.listdir(self.hf_dir)):
                d = os.path.join(self.hf_dir, name)
                if not os.path.isdir(d):
                    continue
                rid = name.replace("__", "/")
                mid = f"hf:{rid}"
                if mid in self._models:
                    continue
                a = HuggingFaceAdapter(rid, local_dir=d, display_name=name)
                self._models[mid] = a
        self._log(f"hf: {len([m for m in self._models.values() if m.provider == 'huggingface'])} entries")

    def _discover_stockfish(self):
        from arena.adapters.stockfish_adapter import StockfishAdapter
        a = StockfishAdapter()
        if a.available():
            self._models[a.model_id] = a
            self._log(f"stockfish: available ({a.path})")
        else:
            self._log("stockfish: not found "
                      "(set STOCKFISH_PATH/CHESS_STOCKFISH_PATH, add to PATH, "
                      "or put the binary in stockfish/ or tools/)")

    # ---- access ------------------------------------------------------------

    def list_models(self) -> list:
        out = []
        for m in self._models.values():
            try:
                out.append(m.get_info().to_dict())
            except Exception as exc:
                self._log(f"get_info failed for {m.model_id}: {exc}")
        return out

    def get(self, model_id: str):
        return self._models.get(model_id)

    def models_by_category(self) -> dict:
        cats = {}
        for m in self._models.values():
            try:
                info = m.get_info()
            except Exception:
                continue
            cats.setdefault(info.category, []).append(info.to_dict())
        return cats
    # ---- dynamic registration --------------------------------------------

    def register(self, adapter, replace: bool = True):
        # Register any ChessModel instance. Nothing else needs to change for
        # it to appear in the catalog, the filters and the ladder.
        mid = getattr(adapter, "model_id", None)
        if not mid:
            raise ValueError("adapter has no model_id")
        if mid in self._models and not replace:
            return self._models[mid]
        self._models[mid] = adapter
        self._persist_catalog()
        return adapter
    def register_hf(self, repo_id: str, display_name: str = None,
                    params_label: str = None, **kw):
        from arena.adapters.huggingface_adapter import HuggingFaceAdapter
        a = HuggingFaceAdapter(repo_id, display_name=display_name,
                               params_label=params_label, **kw)
        return self.register(a)

    def register_ollama(self, tag: str, display_name: str = None, **kw):
        from arena.adapters.ollama_adapter import OllamaAdapter
        a = OllamaAdapter(tag, display_name=display_name, **kw)
        return self.register(a)

    def unregister(self, model_id: str) -> bool:
        return self._models.pop(model_id, None) is not None
    # ---- filtering / sorting ---------------------------------------------

    @property
    def ollama_reachable(self) -> bool:
        return getattr(self, "_ollama_reachable", False)

    @staticmethod
    def _params_value(info: dict):
        p = info.get("parameters")
        if p:
            return int(p)
        label = (info.get("size_label") or "").strip().lstrip("~")
        try:
            if label.endswith("B"):
                return int(float(label[:-1]) * 1e9)
            if label.endswith("M"):
                return int(float(label[:-1]) * 1e6)
            float(label)
            return int(float(label))
        except Exception:
            return None
    def filtered_models(self, provider: str = "all", size_range: str = "all",
                        sort_by: str = "params") -> list:
        # Return the catalog filtered and sorted.
        #   provider   : all | local_nn | ollama | huggingface | stockfish
        #   size_range : all | <50M | 50M-100M | 100M-500M | 500M-1B | 1B-2B | >2B
        #   sort_by    : params | params_desc | elo | win_rate | status | speed
        models = self.list_models()
        if provider and provider != "all":
            models = [m for m in models if m.get("provider") == provider]

        def in_range(m):
            if size_range in (None, "all", ""):
                return True
            p = self._params_value(m)
            if p is None:
                return False
            lo, hi = _SIZE_RANGES[size_range]
            return (lo is None or p >= lo) and (hi is None or p < hi)
        if size_range and size_range != "all":
            models = [m for m in models if in_range(m)]

        if sort_by == "params_desc":
            models.sort(key=lambda m: (self._params_value(m) or float("inf")),
                        reverse=True)
        elif sort_by == "status":
            models.sort(key=lambda m: (m.get("status") or "",
                                       self._params_value(m) or float("inf")))
        elif sort_by in ("elo", "win_rate", "speed"):
            models.sort(key=self._rating_key(sort_by), reverse=True)
        else:  # default: parameters ascending, unknown sizes last
            models.sort(key=lambda m: self._params_value(m) or float("inf"))
        return models
    def _rating_key(self, which: str):
        store = self.store
        if store is None and not self._isolated:
            try:
                from arena.store import ArenaStore
                store = ArenaStore()
            except Exception:
                store = None
        def key(m):
            if store is None:
                return 0.0
            r = store.get_rating(m["id"])
            if which == "elo":
                return float(r.get("elo") or 0.0)
            if which == "win_rate":
                g = r.get("games") or 0
                return (r.get("wins", 0) / g) if g else 0.0
            return 0.0
        return key

    # ---- persistence -------------------------------------------------------

    def _persist_catalog(self):
        try:
            data = {
                "discovered_at": self._discovered_at,
                "models": self.list_models(),
                "ollama_reachable": self.ollama_reachable,
            }
            tmp = self.catalog_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.catalog_path)
        except Exception as exc:
            self._log(f"catalog persist failed: {exc}")


# Module-level singleton used by the web server.
_REGISTRY = ModelRegistry()


def get_registry(catalog_path=None, *, models_dir=None, hf_dir=None,
                 store=None) -> ModelRegistry:
    if catalog_path is None and models_dir is None and hf_dir is None and store is None:
        return _REGISTRY
    return ModelRegistry(catalog_path, models_dir=models_dir, hf_dir=hf_dir,
                         store=store)


def resolve_adapter(model_id: str):
    """Return (adapter, created) for ``model_id``, creating one on demand if
    the registry doesn't know it yet (e.g. an ad-hoc path)."""
    reg = get_registry()
    m = reg.get(model_id)
    if m is not None:
        return m, False
    # The registry may not have been populated yet in this process.
    if not reg.list_models():
        reg.discover()
        m = reg.get(model_id)
        if m is not None:
            return m, False
    # ad-hoc: a .pt path, an nn:/ollama:/hf: identifier
    if model_id.startswith("nn:"):
        rel = model_id.split(":", 1)[1]
        from config import BASE_DIR
        from arena.adapters.local_nn import LocalNNAdapter
        path = os.path.join(BASE_DIR, rel.replace("/", os.sep))
        if os.path.isfile(path):
            a = LocalNNAdapter(path)
            reg._models[a.model_id] = a
            return a, True
        return None, False
    if model_id.endswith(".pt") and os.path.isfile(model_id):
        from arena.adapters.local_nn import LocalNNAdapter
        a = LocalNNAdapter(model_id)
        reg._models[model_id] = a
        return a, True
    if model_id.startswith("ollama:"):
        from arena.adapters.ollama_adapter import OllamaAdapter
        a = OllamaAdapter(model_id.split(":", 1)[1])
        reg._models[model_id] = a
        return a, True
    if model_id.startswith("hf:"):
        from arena.adapters.huggingface_adapter import HuggingFaceAdapter
        hf_id = model_id.split(":", 1)[1]
        from arena.registry import HF_CANDIDATES
        label = next((c["params_label"] for c in HF_CANDIDATES
                      if c["id"] == hf_id), None)
        a = HuggingFaceAdapter(hf_id, display_name=hf_id.split("/")[-1])
        reg._models[model_id] = a
        return a, True
    return None, False
