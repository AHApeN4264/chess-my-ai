import os
import json
import time
import glob
import datetime
import threading
torch = None
if (os.environ.get("CHESSNNUE_SAFE_STOCKFISH_ONLY") != "1"
        and os.environ.get("CHESSNNUE_SCREEN_ONLY") != "1"):
    try:
        import torch
    except (ImportError, OSError):
        pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_STATS_FILE = os.path.join(DATA_DIR, "model_stats.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")


class ModelStatsTracker:
    """
    Tracks and persists live inference performance and thinking time
    for chess AI models, combining runtime telemetry with checkpoint metadata.
    """
    def __init__(self, stats_file=None):
        self.stats_file = stats_file or DEFAULT_STATS_FILE
        self.lock = threading.Lock()
        self._ensure_dir()
        self.stats = self._load()
        self._metadata_cache = {}

    def _ensure_dir(self):
        os.makedirs(os.path.dirname(self.stats_file), exist_ok=True)

    def _load(self):
        if os.path.exists(self.stats_file):
            try:
                with open(self.stats_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save(self):
        try:
            temp_file = self.stats_file + ".tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(self.stats, f, indent=2, ensure_ascii=False)
            if os.path.exists(self.stats_file):
                os.replace(temp_file, self.stats_file)
            else:
                os.rename(temp_file, self.stats_file)
        except Exception:
            try:
                with open(self.stats_file, "w", encoding="utf-8") as f:
                    json.dump(self.stats, f, indent=2, ensure_ascii=False)
            except Exception:
                pass

    def _normalize_key(self, model_name_or_path):
        if not model_name_or_path:
            return "unknown"
        return os.path.basename(str(model_name_or_path))

    def record_move(self, model_name_or_path, elapsed_ms, nodes=0, depth=0, nps=0, session_id=None):
        """
        Records a single move's thinking time and search metrics.
        Thread-safe and persists immediately to JSON.
        session_id: if provided, also records into auto-play session tracking.
        """
        key = self._normalize_key(model_name_or_path)
        now_iso = datetime.datetime.now().isoformat(timespec="seconds")
        elapsed_ms = max(0.0, float(elapsed_ms))
        nodes = max(0, int(nodes))
        depth = max(0, int(depth))
        nps = max(0, int(nps))

        with self.lock:
            if key not in self.stats:
                self.stats[key] = {
                    "total_moves": 0,
                    "total_time_ms": 0.0,
                    "avg_time_ms": 0.0,
                    "last_move_time_ms": 0.0,
                    "min_time_ms": elapsed_ms,
                    "max_time_ms": elapsed_ms,
                    "total_nodes": 0,
                    "avg_nodes": 0.0,
                    "total_depth": 0,
                    "avg_depth": 0.0,
                    "avg_nps": 0.0,
                    "last_played_at": now_iso,
                }

            s = self.stats[key]
            s["total_moves"] += 1
            s["total_time_ms"] += elapsed_ms
            s["avg_time_ms"] = round(s["total_time_ms"] / s["total_moves"], 1)
            s["last_move_time_ms"] = round(elapsed_ms, 1)

            if elapsed_ms < s.get("min_time_ms", float("inf")):
                s["min_time_ms"] = round(elapsed_ms, 1)
            if elapsed_ms > s.get("max_time_ms", 0.0):
                s["max_time_ms"] = round(elapsed_ms, 1)

            s["total_nodes"] = s.get("total_nodes", 0) + nodes
            s["avg_nodes"] = round(s["total_nodes"] / s["total_moves"], 1)

            s["total_depth"] = s.get("total_depth", 0) + depth
            s["avg_depth"] = round(s["total_depth"] / s["total_moves"], 1)

            if nps > 0:
                prev_nps = s.get("avg_nps", 0.0)
                if prev_nps == 0.0:
                    s["avg_nps"] = round(float(nps), 0)
                else:
                    s["avg_nps"] = round((prev_nps * (s["total_moves"] - 1) + nps) / s["total_moves"], 0)

            s["last_played_at"] = now_iso
            self._save()

                              
            if session_id:
                self._record_session_move(session_id, key, elapsed_ms, nodes, depth, nps)

            return dict(s)

    def _record_session_move(self, session_id, model_key, elapsed_ms, nodes, depth, nps):
        """Records move into auto-play session tracking."""
        session_file = os.path.join(DATA_DIR, "auto_play_sessions.json")
        try:
            with open(session_file, "r", encoding="utf-8") as f:
                sessions = json.load(f)
        except Exception:
            sessions = {}

        if session_id not in sessions:
            sessions[session_id] = {
                "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "total_moves": 0,
                "total_time_ms": 0.0,
                "models": {},
            }

        session = sessions[session_id]
        session["total_moves"] += 1
        session["total_time_ms"] += elapsed_ms

        if model_key not in session["models"]:
            session["models"][model_key] = {
                "total_moves": 0,
                "total_time_ms": 0.0,
                "avg_time_ms": 0.0,
            }
        m = session["models"][model_key]
        m["total_moves"] += 1
        m["total_time_ms"] += elapsed_ms
        m["avg_time_ms"] = round(m["total_time_ms"] / m["total_moves"], 1)

        try:
            with open(session_file, "w", encoding="utf-8") as f:
                json.dump(sessions, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def start_auto_play_session(self):
        """Starts a new auto-play session and returns its ID."""
        session_file = os.path.join(DATA_DIR, "auto_play_sessions.json")
        try:
            with open(session_file, "r", encoding="utf-8") as f:
                sessions = json.load(f)
        except Exception:
            sessions = {}
        now = datetime.datetime.now().isoformat(timespec="seconds")
        session_id = f"auto_{now.replace(':', '-').replace('.', '-')}"
        sessions[session_id] = {
            "created_at": now,
            "total_moves": 0,
            "total_time_ms": 0.0,
            "models": {},
        }
        try:
            with open(session_file, "w", encoding="utf-8") as f:
                json.dump(sessions, f, indent=2, ensure_ascii=False)
        except Exception:
            pass
        return session_id

    def get_auto_play_sessions(self):
        """Returns all auto-play sessions."""
        session_file = os.path.join(DATA_DIR, "auto_play_sessions.json")
        try:
            with open(session_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def get_active_session_stats(self):
        """Returns stats for the current/most recent auto-play session."""
        sessions = self.get_auto_play_sessions()
        if not sessions:
            return None
        latest_id = max(sessions.keys(), key=lambda x: sessions[x]["created_at"])
        return {**sessions[latest_id], "session_id": latest_id}

    def get_model_stats(self, model_name_or_path):
        key = self._normalize_key(model_name_or_path)
        with self.lock:
            return dict(self.stats.get(key, {
                "total_moves": 0,
                "total_time_ms": 0.0,
                "avg_time_ms": 0.0,
                "last_move_time_ms": 0.0,
                "min_time_ms": 0.0,
                "max_time_ms": 0.0,
                "total_nodes": 0,
                "avg_nodes": 0.0,
                "avg_depth": 0.0,
                "avg_nps": 0.0,
                "last_played_at": None,
            }))

    def reset_stats(self, model_name_or_path=None):
        with self.lock:
            if model_name_or_path is None:
                self.stats.clear()
            else:
                key = self._normalize_key(model_name_or_path)
                self.stats.pop(key, None)
            self._save()

    def _get_file_metadata(self, fpath, labels):
        fname = os.path.basename(fpath)
        try:
            mtime = os.path.getmtime(fpath)
        except Exception:
            mtime = 0

        cached = self._metadata_cache.get(fpath)
        if cached and cached.get("_mtime") == mtime:
            return dict(cached)

        meta = {
            "_mtime": mtime,
            "filename": fname,
            "path": fpath,
            "title": labels.get(fname, (f"Модель {fname}", "Пользовательский чекпоинт", 99))[0],
            "description": labels.get(fname, ("", "", 99))[1],
            "priority": labels.get(fname, ("", "", 99))[2],
            "file_size_kb": 0.0,
            "file_size_mb": 0.0,
            "val_loss": None,
            "loss_formatted": "-",
            "params": 0,
            "params_formatted": "-",
            "architecture": "-",
            "quantized": False,
            "epoch": None,
        }

        try:
            st = os.stat(fpath)
            meta["file_size_kb"] = round(st.st_size / 1024, 1)
            meta["file_size_mb"] = round(st.st_size / (1024 * 1024), 2)
        except Exception:
            pass

        try:
            ckpt = torch.load(fpath, map_location="cpu")
            loss = ckpt.get("loss")
            if loss is not None:
                meta["val_loss"] = float(loss)
                meta["loss_formatted"] = f"{float(loss):.5f}"

            meta["quantized"] = bool(ckpt.get("quantized", False) or "quantized" in fname.lower())
            meta["epoch"] = ckpt.get("epoch")

            h1 = ckpt.get("hidden1")
            h2 = ckpt.get("hidden2")
            fdim = ckpt.get("feature_dim", 838)
            if h1 and h2:
                meta["architecture"] = f"{fdim} → {h1} → {h2} → 1"

            params = ckpt.get("params")
            if params is None and "model_state_dict" in ckpt:
                params = sum(v.numel() for v in ckpt["model_state_dict"].values())
            if params:
                meta["params"] = int(params)
                meta["params_formatted"] = f"{int(params):,}".replace(",", " ")
        except Exception:
            pass

        self._metadata_cache[fpath] = meta
        return dict(meta)

    def live_models(self) -> list:
        """Lightweight live telemetry only (no checkpoint reads).

        For dashboard handlers that already have metadata from the
        registry/metrics store: returns per-model moves/timing WITHOUT
        touching .pt files. Never torch.loads."""
        with self.lock:
            live_stats = dict(self.stats)
        out = []
        for fname, s in live_stats.items():
            out.append({
                "filename": fname,
                "total_moves": s.get("total_moves", 0),
                "avg_time_ms": s.get("avg_time_ms", 0.0),
                "last_move_time_ms": s.get("last_move_time_ms", 0.0),
                "avg_depth": s.get("avg_depth", 0.0),
                "avg_nps": s.get("avg_nps", 0.0),
            })
        return out

    def get_combined_report(self, models_dir=None, checkpoint_dir=None):
        """
        Combines checkpoint physical data (val loss, parameters count,
        layers, file size) with live thinking time and usage statistics.
        """
        m_dir = models_dir or MODELS_DIR
        c_dir = checkpoint_dir or CHECKPOINT_DIR

                                                                    
                                                         
        labels = {
            "v4_master.pt": ("👑 Модель v4 Master", "~1.03M весов (измерено) с глубоким расчётом", 1),
            "v3_strong.pt": ("⚡ Модель v3 Strong", "~499k весов с Self-Play дистилляцией", 2),
            "v3_distilled.pt": ("🧠 v3 Distilled", "Дистиллированная через самообучение, ~499k", 3),
            "v2_enhanced.pt": ("Модель v2 Продвинутая", "~230k параметров, 40+ шахматных эвристик", 4),
            "best.pt": ("🥇 Модель v1 Чемпион", "Лучший зафиксированный чекпоинт (~100k весов)", 5),
            "current.pt": ("🔄 Модель v1 Обучаемая", "Активный тренировочный чекпоинт (~100k весов)", 6),
        }

        pt_files = {}
        for pattern in [os.path.join(m_dir, "*.pt"), os.path.join(c_dir, "*.pt")]:
            for p in glob.glob(pattern):
                fname = os.path.basename(p)
                if fname not in pt_files:
                    pt_files[fname] = p

        with self.lock:
            live_stats = dict(self.stats)

        models_list = []
        total_global_moves = 0
        total_global_time_ms = 0.0

        for fname, fpath in pt_files.items():
            meta = self._get_file_metadata(fpath, labels)
            meta.pop("_mtime", None)

            s = live_stats.get(fname, {})
            moves = s.get("total_moves", 0)
            avg_time = s.get("avg_time_ms", 0.0)
            last_time = s.get("last_move_time_ms", 0.0)
            min_time = s.get("min_time_ms", 0.0)
            max_time = s.get("max_time_ms", 0.0)
            avg_nodes = s.get("avg_nodes", 0.0)
            avg_depth = s.get("avg_depth", 0.0)
            avg_nps = s.get("avg_nps", 0.0)
            last_played = s.get("last_played_at")

            meta.update({
                "total_moves": moves,
                "avg_time_ms": avg_time,
                "last_move_time_ms": last_time,
                "min_time_ms": min_time,
                "max_time_ms": max_time,
                "avg_nodes": avg_nodes,
                "avg_depth": avg_depth,
                "avg_nps": avg_nps,
                "last_played_at": last_played,
            })

            total_global_moves += moves
            total_global_time_ms += s.get("total_time_ms", 0.0)
            models_list.append(meta)

        models_list.sort(key=lambda x: (x["priority"], -x["params"]))

        active_models_with_moves = [m for m in models_list if m["total_moves"] > 0]
        fastest_model = None
        if active_models_with_moves:
            fastest_model = min(active_models_with_moves, key=lambda m: m["avg_time_ms"])

        best_loss_model = None
        models_with_loss = [m for m in models_list if m["val_loss"] is not None]
        if models_with_loss:
            best_loss_model = min(models_with_loss, key=lambda m: m["val_loss"])

        global_avg_time_ms = 0.0
        if total_global_moves > 0:
            global_avg_time_ms = round(total_global_time_ms / total_global_moves, 1)

        return {
            "models": models_list,
            "summary": {
                "total_models_count": len(models_list),
                "total_moves_played": total_global_moves,
                "global_avg_time_ms": global_avg_time_ms,
                "fastest_model_name": fastest_model["title"] if fastest_model else "—",
                "fastest_model_time_ms": fastest_model["avg_time_ms"] if fastest_model else 0.0,
                "best_loss_name": best_loss_model["title"] if best_loss_model else "—",
                "best_loss_val": best_loss_model["loss_formatted"] if best_loss_model else "—",
            }
        }


stats_tracker = ModelStatsTracker()
