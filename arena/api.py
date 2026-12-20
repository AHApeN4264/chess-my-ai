"""HTTP API surface for the arena layer.

Kept separate from gui/web_server.py so the arena can be driven by any HTTP
front end. web_server.py delegates ``/api/arena/...`` paths here.

Every endpoint returns ``{"success": bool, ...}`` and NEVER a fabricated
result: statuses come from real checks, and tournament numbers from the store.
"""

from __future__ import annotations

import os
import threading
import time
import traceback
from arena.registry import get_registry, resolve_adapter, HF_CANDIDATES, \
    OLLAMA_CANDIDATES, HF_DIR
from arena.store import ArenaStore
from arena.tournament import get_tournament_manager, build_ladder
from arena.benchmark import MatchConfig
from arena.health import run_health_check
try:
    from training.version_policy import (
        PROMOTION_WIN_RATE_THRESHOLD as _PROMOTION_THRESHOLD,
        STAGES as _VP_STAGES,
    )
except Exception:  # pragma: no cover
    _PROMOTION_THRESHOLD = 0.70
    _VP_STAGES = {"A": 100, "B": 250, "C": 500, "FINAL": 1000}


_STORE = None

def _store():
    # Lazily create the store so merely importing this module does not touch
    # the database file.
    global _STORE
    if _STORE is None:
        _STORE = ArenaStore()
    return _STORE
_manager = get_tournament_manager()
_health_results = {}          # model_id -> report
_health_lock = threading.Lock()
_install_state = {}           # model_id -> status string
_install_jobs = {}            # model_id -> lifecycle status dict
_install_lock = threading.Lock()


def _set_install(model_id: str, **kw):
    with _install_lock:
        job = _install_jobs.setdefault(model_id, {"stage": "idle"})
        job.update(kw)
        job["updated_at"] = time.time()

def _start_hf_download(model_id: str, adapter):
    # Run the full HF lifecycle in a background thread:
    # dependencies -> download (with progress) -> verify -> load -> health
    # check. Never marks the model ready unless every step really succeeded.
    def worker():
        _set_install(model_id, stage="Checking dependencies", status="running",
                     error="")
        try:
            deps = adapter.check_dependencies(auto_install=True)
            if not deps.get("ok"):
                _set_install(model_id, stage="Dependencies missing",
                             status="error",
                             error="missing: " + ", ".join(deps.get("missing", [])))
                return
            _set_install(model_id, stage="Downloading")
            result = adapter.download()
            if not result.get("ok"):
                _set_install(model_id, stage="Download failed", status="error",
                             error=result.get("error") or "download failed")
                return
            _set_install(model_id, stage="Loading")
            adapter.load()
            _set_install(model_id, stage="Health check")
            report = run_health_check(adapter)
            with _health_lock:
                _health_results[model_id] = report
            if report.get("ready"):
                _set_install(model_id, stage="READY", status="ready",
                             ready=True)
            else:
                _set_install(model_id, stage="Not ready", status="error",
                             error=report.get("stage") or "health check failed",
                             ready=False)
        except Exception as exc:
            traceback.print_exc()
            _set_install(model_id, stage="Error", status="error",
                         error=f"{type(exc).__name__}: {exc}")
    t = threading.Thread(target=worker, daemon=True, name="hf-download")
    t.start()
    return t


def _require_ready(model_id: str, auto_download: bool = None):
    """Load + health-check a model; return (adapter, report, error).

    HF AUTO-INSTALL (spec §11): an hf:<repo> that is not downloaded is
    AUTO-PREPARED (CHECK -> DOWNLOAD -> VERIFY -> LOAD -> HEALTH) when
    AUTO_DOWNLOAD_HF is ON (default). Only when auto-download is OFF does
    this return NOT READY with [hf_not_downloaded] (use Download first).
    """
    adapter = get_registry().get(model_id)
    if adapter is None:
        adapter, _created = resolve_adapter(model_id)
    if adapter is None:
        return None, None, f"unknown model: {model_id}"
    with _health_lock:
        cached = _health_results.get(model_id)
    if cached and cached.get("ready") and getattr(adapter, "ready", False):
        return adapter, cached, None
    if auto_download is None:
        try:
            from config import AUTO_DOWNLOAD_HF
        except Exception:
            AUTO_DOWNLOAD_HF = True
        auto_download = bool(AUTO_DOWNLOAD_HF)
    try:
        if getattr(adapter, "provider", "") == "huggingface":
            # Per-model download lock: concurrent selects never fetch twice.
            if not getattr(adapter, "ready", False):
                prep = adapter.prepare(auto_download=auto_download)
                _set_install(model_id, stage="Loading", status="running",
                             error="", detail=str(prep.get("cache", "")))
        elif not getattr(adapter, "ready", False):
            adapter.load()
    except Exception as exc:
        stage = getattr(exc, "stage", None) or type(exc).__name__
        _set_install(model_id, stage="Error", status="error",
                     error=f"[{stage}] {getattr(exc, 'reason', str(exc))}")
        try:
            adapter.status = "not_ready"
        except Exception:
            pass
        return adapter, None, f"[{stage}] {getattr(exc, 'reason', exc)}"
    report = run_health_check(adapter)
    with _health_lock:
        _health_results[model_id] = report
    try:
        adapter.health = report if isinstance(report, dict) else {}
    except Exception:
        pass
    if not report.get("ready"):
        _set_install(model_id, stage="Not ready", status="error",
                     error=report.get("stage") or "health check failed",
                     ready=False)
        return adapter, report, report.get("stage") or "health check failed"
    _set_install(model_id, stage="READY", status="ready", ready=True, error="")
    return adapter, report, None


# ---- GET handlers ----------------------------------------------------------

def handle_get(path: str, query: dict):
    reg = get_registry()

    if path == "/api/arena/models":
        # ensure discovery has run at least once
        if not reg.list_models():
            reg.discover()
        provider = (query.get("provider") or ["all"])[0]
        size_range = (query.get("size") or ["all"])[0]
        sort_by = (query.get("sort") or ["params"])[0]
        models = reg.filtered_models(provider=provider, size_range=size_range,
                                     sort_by=sort_by)
        return {"success": True, "models": models,
                "all_count": len(reg.list_models()),
                "categories": reg.models_by_category(),
                "ollama_reachable": reg.ollama_reachable,
                "filters": {"provider": provider, "size": size_range,
                            "sort": sort_by}}

    if path == "/api/arena/dependencies":
        from arena.deps import check_dependencies, format_dependency_report
        report = check_dependencies()
        return {"success": True, "report": report,
                "text": format_dependency_report(report)}

    if path == "/api/arena/download_progress":
        from arena.hf_manager import all_progress
        model_id = (query.get("model_id") or [None])[0]
        prog = all_progress()
        if model_id:
            adapter = reg.get(model_id)
            rid = getattr(adapter, "repo_id", None) if adapter else None
            return {"success": True,
                    "progress": prog.get(rid) if rid else None}
        return {"success": True, "progress": prog}

    if path == "/api/arena/ollama":
        from arena.adapters.ollama_adapter import OllamaAdapter
        probe = OllamaAdapter("__probe__")
        reachable = probe.daemon_reachable()
        installed = probe.list_installed() if reachable else []
        return {"success": True, "reachable": reachable,
                "installed": installed, "host": probe.host,
                "candidates": OLLAMA_CANDIDATES}

    if path == "/api/arena/hf":
        from arena.adapters.huggingface_adapter import _is_valid_model_dir
        local = []
        if os.path.isdir(HF_DIR):
            for name in sorted(os.listdir(HF_DIR)):
                d = os.path.join(HF_DIR, name)
                if os.path.isdir(d):
                    local.append({"dir": name,
                                  "valid": _is_valid_model_dir(d)})
        try:
            import transformers  # noqa: F401
            hf_available = True
        except Exception:
            hf_available = False
        return {"success": True, "transformers_available": hf_available,
                "local": local, "candidates": HF_CANDIDATES, "dir": HF_DIR}

    if path == "/api/arena/health":
        model_id = (query.get("model_id") or [None])[0]
        with _health_lock:
            if model_id:
                return {"success": True,
                        "report": _health_results.get(model_id)}
            return {"success": True, "reports": dict(_health_results)}

    if path == "/api/arena/leaderboard":
        return {"success": True, "leaderboard": _store().leaderboard(),
                "ratings": _store().all_ratings(),
                "history": _store().match_history(50)}

    if path == "/api/arena/standings":
        model_a = (query.get("model_a") or [None])[0]
        model_b = (query.get("model_b") or [None])[0]
        if not model_a or not model_b:
            return {"success": False, "error": "model_a and model_b required"}
        return {"success": True, "standings": _store().match_summary(model_a, model_b)}

    if path == "/api/arena/tournament/status":
        return {"success": True, "status": _manager.status()}

    if path == "/api/arena/tournament/live":
        return {"success": True, "live": _manager.live()}

    if path == "/api/arena/workers":
        from arena.benchmark import auto_worker_count
        return {"success": True, "auto": auto_worker_count("AUTO"),
                "hint": "Workers: AUTO or 1/2/4/8/..."}

    if path == "/api/arena/measurement":
        model_id = (query.get("model_id") or [None])[0]
        if not model_id:
            return {"success": False, "error": "model_id required"}
        try:
            from arena.measurement import CATEGORIES
            return {"success": True, "categories": list(CATEGORIES.keys())}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    if path == "/api/registry/models":
        if os.environ.get("CHESSNNUE_SAFE_STOCKFISH_ONLY") == "1":
            try:
                from gui.web_server import list_available_models
                safe_models = list_available_models()
                models = []
                for model in safe_models:
                    available = bool(model.get("available"))
                    model_id = model.get("id")
                    models.append({**model,
                                   "game_id": model_id if available else None,
                                   "modes": ["game"] if available else [],
                                   "mark": "✓" if available else "❌",
                                   "safe_mode_blocked": False})
                return {"success": True, "models": models,
                        "count": len(models), "ollama_reachable": False,
                        "stale": False, "safe_stockfish_only": True}
            except Exception as exc:
                return {"success": False, "error": str(exc),
                        "safe_stockfish_only": True}
        cached = reg.list_models()
        stale = False
        if not cached:
            persisted = reg.load_persisted()
            if persisted:
                try:
                    reg.discover_async()
                except Exception:
                    pass
                cached = persisted
                stale = True
            else:
                reg.discover()
                cached = reg.list_models()
        try:
            from config import LLM_MODEL_INFO
        except Exception:
            LLM_MODEL_INFO = {}
        tag_to_llm = {}
        try:
            for _k, _info in (LLM_MODEL_INFO or {}).items():
                tag_to_llm[str(_info.get("ollama_model", ""))] = _k
        except Exception:
            pass
        items = []
        for m in cached:
            try:
                prov = m.get("provider")
                mid = m.get("id")
                game_id, modes = None, ["arena", "measurement"]
                if prov == "local_nn":
                    game_id = mid
                    modes = ["arena", "measurement", "game", "critic",
                             "evaluation"]
                elif prov == "ollama":
                    tag = (m.get("checkpoint") or "").strip()
                    key = tag_to_llm.get(tag)
                    if tag and "embed" not in tag.lower():
                        game_id = f"llm:{key}"
                        if not key:
                            game_id = mid
                        modes = ["arena", "measurement", "game"]
                elif prov == "huggingface" and "embed" not in str(mid or "").lower():
                    game_id = mid
                    modes = ["arena", "measurement", "game"]
                elif prov == "stockfish" and m.get("installed", m.get("downloaded", False)):
                    game_id = "stockfish:bundled"
                    modes = ["arena", "measurement", "game"]
                if m.get("ready"):
                    mark = "✓"
                elif m.get("downloaded") or m.get("installed") or game_id:
                    mark = "⬇"
                else:
                    mark = "❌"
                items.append({**m, "game_id": game_id, "modes": modes,
                              "mark": mark})
            except Exception:
                continue
        items.sort(key=lambda m: (reg._params_value(m)
                                  if hasattr(reg, "_params_value")
                                  else None) or float("inf"))
        return {"success": True, "models": items,
                "count": len(items),
                "ollama_reachable": reg.ollama_reachable,
                "stale": stale}

    if path == "/api/arena/tokens":
        # §58-64 TOKEN USAGE dashboard (periods; local NN = N/A by design).
        return {"success": True, "tokens": _store().token_dashboard(),
                "note": "Local NNUE models: tokens N/A (not a compute unit). "
                        "Local LLM cost = 0; compute time tracked separately."}

    if path == "/api/arena/measurements":
        model_id = (query.get("model_id") or [None])[0]
        limit = int((query.get("limit") or [50])[0])
        return {"success": True,
                "measurements": _store().measurement_history(model_id, limit)}

    if path == "/api/arena/gui_history":
        limit = int((query.get("limit") or [100])[0])
        return {"success": True, "games": _store().gui_history(limit)}

    if path == "/api/arena/tournaments":
        return {"success": True, "tournaments": _store().list_tournaments()}

    if path == "/api/arena/ladder":
        model_id = (query.get("model_id") or [None])[0]
        models = reg.list_models()
        return {"success": True, "ladder": build_ladder(models),
                "baseline": model_id}

    return None


# ---- POST handlers ---------------------------------------------------------

def handle_post(path: str, data: dict):
    if path == "/api/arena/discover":
        models = get_registry().discover()
        return {"success": True, "count": len(models), "models": models}

    if path == "/api/arena/health_check":
        model_id = data.get("model_id")
        if not model_id:
            return {"success": False, "error": "model_id required"}
        adapter = get_registry().get(model_id)
        if adapter is None:
            adapter, _ = resolve_adapter(model_id)
        if adapter is None:
            return {"success": False, "error": f"unknown model {model_id}"}
        try:
            report = run_health_check(adapter)
        except Exception as exc:
            traceback.print_exc()
            return {"success": False, "error": f"{type(exc).__name__}: {exc}"}
        with _health_lock:
            _health_results[model_id] = report
        return {"success": True, "report": report,
                "ready": report.get("ready", False)}

    if path == "/api/arena/install":
        # Pull an Ollama model, or download a HF model. Only on explicit ask.
        model_id = data.get("model_id")
        if not model_id:
            return {"success": False, "error": "model_id required"}
        adapter = get_registry().get(model_id)
        if adapter is None:
            adapter, _ = resolve_adapter(model_id)
        if adapter is None:
            return {"success": False, "error": f"unknown model {model_id}"}
        try:
            if adapter.provider == "ollama":
                if adapter.is_installed():
                    return {"success": True, "already_installed": True,
                            "status": "installed"}
                adapter.pull()
                return {"success": True, "status": "installed"}
            if adapter.provider == "huggingface":
                if adapter.downloaded():
                    return {"success": True, "already_downloaded": True,
                            "status": "downloaded",
                            "path": adapter.local_dir}
                # Run the download in the background so the UI can poll
                # progress; the response returns immediately.
                _start_hf_download(model_id, adapter)
                return {"success": True, "status": "downloading",
                        "model_id": model_id,
                        "message": "Download started - poll /api/arena/install_status"}
            return {"success": False, "error": "model is not installable"}
        except Exception as exc:
            traceback.print_exc()
            return {"success": False, "error": f"{type(exc).__name__}: {exc}"}

    if path == "/api/arena/install_status":
        model_id = data.get("model_id")
        job = _install_jobs.get(model_id)
        if job is None:
            return {"success": True, "job": None}
        return {"success": True, "job": dict(job)}

    if path == "/api/arena/check_dependencies":
        from arena.deps import ensure_dependencies
        auto = bool(data.get("auto_install", True))
        report = ensure_dependencies(auto_install=auto)
        return {"success": report.get("ok", False), "report": report,
                "summary": ("all HF dependencies ready" if report.get("ok")
                            else "missing: " + ", ".join(report.get("missing", [])))}

    if path == "/api/arena/delete":
        model_id = data.get("model_id")
        adapter = get_registry().get(model_id)
        if adapter is None or not hasattr(adapter, "delete"):
            return {"success": False, "error": "model is not deletable"}
        res = adapter.delete()
        get_registry().discover(force=True)
        return {"success": bool(res.get("ok")), **(res or {})}

    if path == "/api/arena/tournament/start":
        model_a = data.get("model_a")
        model_b = data.get("model_b")
        if not model_a or not model_b:
            return {"success": False, "error": "model_a and model_b required"}
        if model_a == model_b:
            return {"success": False, "error": "model_a and model_b must differ"}
        allow_fallback = bool(data.get("allow_fallback", False))
        # Official rule: fallback OFF unless the user explicitly turns it on,
        # and even then those games are excluded from the honest stats.
        if allow_fallback:
            return {"success": False,
                    "error": "fallback moves are not allowed in an official "
                             "benchmark; leave 'allow_fallback' off"}
        a, ra, ea = _require_ready(model_a)
        if ea:
            return {"success": False, "error": f"{model_a} NOT READY: {ea}",
                    "report": ra, "which": "model_a"}
        b, rb, eb = _require_ready(model_b)
        if eb:
            return {"success": False, "error": f"{model_b} NOT READY: {eb}",
                    "report": rb, "which": "model_b"}
        cfg = MatchConfig(
            games=int(data.get("games", 100)),
            max_plies=int(data.get("max_plies", 300)),
            threshold=float(data.get("threshold", _PROMOTION_THRESHOLD)),
            min_games=int(data.get("min_games", 100)),
            allow_fallback=False,
            movetime_ms=int(data.get("movetime_ms", 200)),
            depth=int(data.get("depth", 8)),
            seed=int(data.get("seed", 20260914)),
        )
        workers = data.get("workers", "AUTO")
        parallel = bool(data.get("parallel", True))
        try:
            status = _manager.start_match(a, b, cfg, workers=workers,
                                          parallel=parallel)
        except Exception as exc:
            return {"success": False, "error": str(exc)}
        return {"success": True, "status": status}

    if path == "/api/arena/measurement/run":
        model_id = data.get("model_id")
        if not model_id:
            return {"success": False, "error": "model_id required"}
        adapter = get_registry().get(model_id)
        if adapter is None:
            adapter, _ = resolve_adapter(model_id)
        if adapter is None:
            return {"success": False, "error": f"unknown model {model_id}"}
        try:
            from arena.measurement import measure_model
            result = measure_model(
                adapter,
                movetime_ms=int(data.get("movetime_ms", 120)),
                depth=int(data.get("depth", 6)))
        except Exception as exc:
            traceback.print_exc()
            return {"success": False, "error": f"{type(exc).__name__}: {exc}"}
        # §64: persist so measurements survive restarts.
        try:
            _store().record_measurement(
                model_id=result.get("model_id", model_id),
                model_name=result.get("model", ""),
                overall=result.get("overall", 0.0),
                scores=result.get("scores", {}),
                avg_inference_ms=result.get("avg_inference_ms", 0.0))
        except Exception:
            pass
        return {"success": True, "measurement": result}

    if path == "/api/arena/measurement/compare":
        ids = data.get("model_ids") or []
        if len(ids) < 2:
            return {"success": False, "error": "need >=2 model_ids"}
        try:
            from arena.measurement import measure_model, compare_models
            results = []
            for mid in ids:
                ad = get_registry().get(mid)
                if ad is None:
                    ad, _ = resolve_adapter(mid)
                if ad is None:
                    continue
                results.append(measure_model(ad))
            return {"success": True, **compare_models(results)}
        except Exception as exc:
            traceback.print_exc()
            return {"success": False, "error": f"{type(exc).__name__}: {exc}"}

    if path == "/api/arena/tournament/auto":
        model_a = data.get("model_a")
        if not model_a:
            return {"success": False, "error": "model_a (baseline) required"}
        models = get_registry().list_models()
        ladder = build_ladder(models)
        opponents = [m for m in ladder
                     if m["id"] != model_a and m["provider"] != "stockfish"]
        max_opp = int(data.get("max_opponents", 10))
        opponents = opponents[:max_opp]
        base, rb, eb = _require_ready(model_a)
        if eb:
            return {"success": False, "error": f"{model_a} NOT READY: {eb}",
                    "report": rb}
        opp_adapters = []
        for o in opponents:
            ad = get_registry().get(o["id"])
            if ad is not None:
                opp_adapters.append(ad)
        cfg = MatchConfig(
            games=int(data.get("games", 100)),
            max_plies=int(data.get("max_plies", 300)),
            threshold=float(data.get("threshold", _PROMOTION_THRESHOLD)),
            min_games=int(data.get("min_games", 100)),
            movetime_ms=int(data.get("movetime_ms", 200)),
            depth=int(data.get("depth", 8)),
        )
        prepare = bool(data.get("prepare", True))
        res = _manager.start_auto(base, opp_adapters, cfg, prepare=prepare)
        return {"success": True, **res}

    if path == "/api/arena/tournament/pause":
        return {"success": True, "status": _manager.pause()}

    if path == "/api/arena/tournament/resume":
        return {"success": True, "status": _manager.resume()}

    if path == "/api/arena/tournament/stop":
        return {"success": True, "status": _manager.stop()}

    if path == "/api/arena/tournament/resume_saved":
        series_id = data.get("series_id")
        if not series_id:
            return {"success": False, "error": "series_id required"}
        saved = _store().load_tournament(series_id)
        if not saved:
            return {"success": False, "error": "no saved tournament"}
        return {"success": True, "saved": saved}

    return None
