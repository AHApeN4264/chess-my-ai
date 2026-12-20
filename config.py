import os

MODEL_SIZE = 5000000
FEATURE_DIM = 909
MODEL_SIZE_PRESETS = {
    100000: {"feature_dim": FEATURE_DIM, "hidden1": 106, "hidden2": 32},
    500000: {"feature_dim": FEATURE_DIM, "hidden1": 512, "hidden2": 64},
    1000000: {"feature_dim": FEATURE_DIM, "hidden1": 1024, "hidden2": 96},
    3000000: {"feature_dim": FEATURE_DIM, "hidden1": 1700, "hidden2": 460, "policy_dim": 64},
    5000000: {"feature_dim": FEATURE_DIM, "hidden1": 3519, "hidden2": 444, "policy_dim": 64},
    3003925: {"feature_dim": FEATURE_DIM, "hidden1": 1700, "hidden2": 460, "policy_dim": 64},
}
MODEL_INFO = {
    99983: {"name": "Базовая NNUE", "path": "current.pt"},
    230017: {"name": "v2 NNUE", "path": "v2_enhanced.pt"},
    498817: {"name": "v3 NNUE", "path": "v3_strong.pt"},
    1030337: {"name": "v4 Master NNUE", "path": "v4_master.pt"},
    3210000: {"name": "v4 Master Turbo NNUE", "path": "v4_master.pt"},
    3016871: {"name": "v6 3M Strong NNUE", "path": "v6_3m_strong.pt"},
    4999995: {"name": "v7 5M Strong NNUE", "path": "v7_5m_strong.pt"},
    3003925: {"name": "v8 3M Strong NNUE", "path": "v8_3m_strong.pt"},
}


def get_model_info(param_count):
    return MODEL_INFO.get(param_count, {"name": "Неизвестная", "path": None})


def resolve_model_dims(model_size=None):
    size = MODEL_SIZE if model_size is None else model_size
    return MODEL_SIZE_PRESETS[min(MODEL_SIZE_PRESETS, key=lambda x: abs(x - size))]


PYTORCH_IMPORT_ERROR = None
DEVICE_MODE = os.environ.get(
    "CHESSNNUE_DEVICE_MODE",
    os.environ.get("CHESS_AI_DEVICE_MODE", "auto")).strip().lower()
DEVICE_MODE_WARNING = None
if DEVICE_MODE not in {"auto", "cpu", "cuda"}:
    DEVICE_MODE_WARNING = f"invalid device mode: {DEVICE_MODE}"
    DEVICE_MODE = "auto"


def get_device_mode():
    return DEVICE_MODE


def resolve_device(mode=None):
    global PYTORCH_IMPORT_ERROR
    requested = DEVICE_MODE if mode is None else str(mode).strip().lower()
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device mode must be auto, cpu, or cuda")
    if (os.environ.get("CHESSNNUE_SAFE_STOCKFISH_ONLY") == "1"
            or os.environ.get("CHESSNNUE_SCREEN_ONLY") == "1"):
        if requested == "cuda":
            raise RuntimeError("CUDA is disabled by the active safe mode")
        return "cpu"
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except (ImportError, OSError) as exc:
        PYTORCH_IMPORT_ERROR = exc
        if requested == "cuda":
            raise RuntimeError(f"CUDA was requested but PyTorch is unavailable: {exc}") from exc
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_device_mode(mode):
    global DEVICE_MODE
    requested = str(mode or "").strip().lower()
    actual = resolve_device(requested)
    DEVICE_MODE = requested
    return {"mode": DEVICE_MODE, "device": str(actual)}


def __getattr__(name):
    # Preserve the historical string API, but probe only for a caller that
    # explicitly asks for DEVICE. Startup paths use the configured mode.
    if name == "DEVICE":
        return resolve_device()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


BATCH_SIZE = 4096
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-5
VALIDATION_SPLIT = 0.1
TRAINING_EPOCHS = 30
GRADIENT_CLIP_NORM = 1.0
SEARCH_DEPTH = 64
TIME_LIMIT_MS = 5000
THREADS = 1
HASH_SIZE_MB = 128
TT_ENTRY_BYTES = 24
USE_GPU = True
# Blend of the NNUE leaf score with the cheap classical material/mobility
# correction. This is a CRUTCH for a weak/partially-trained network: it
# keeps the engine sane while the value head is still unreliable, but it
# also caps the ceiling of a good network. Once the value head is reliable
# set CHESSNNUE_NNUE_WEIGHT=1.0 and CHESSNNUE_CLASSICAL_WEIGHT=0.0.
NNUE_LEAF_WEIGHT = float(os.environ.get("CHESSNNUE_NNUE_WEIGHT", "0.82"))
CLASSICAL_LEAF_WEIGHT = float(os.environ.get("CHESSNNUE_CLASSICAL_WEIGHT", "0.18"))
USE_QUIESCENCE = True
USE_NULL_MOVE = True
USE_LMR = True
USE_ASPIRATION = True
USE_KILLER_MOVES = True
USE_HISTORY_HEURISTIC = True
NULL_MOVE_REDUCTION = 3
LMR_MIN_DEPTH = 3
LMR_MIN_MOVE_INDEX = 4
LMR_REDUCTION = 1
ASPIRATION_WINDOW = 50
MAX_QUIESCENCE_DEPTH = 16
KILLER_SLOTS = 2
MATE_SCORE = 1000000
MATE_THRESHOLD = 999000
DRAW_SCORE = 0
SELFPLAY_GAMES = 200
SELFPLAY_MAX_PLIES = 220
SELFPLAY_TEMPERATURE_MOVES = 10
SELFPLAY_TEMPERATURE = 0.7
SELFPLAY_TIME_LIMIT_MS = 200
SELFPLAY_DEPTH_CAP = 8
TOURNAMENT_GAMES = 500
TOURNAMENT_TIME_LIMIT_MS = 1000
TOURNAMENT_DEPTH_CAP = 64
TOURNAMENT_WIN_THRESHOLD = 0.55
TOURNAMENT_TIME_LIMIT_MS_FAIR_FAST = 1000
TOURNAMENT_DEPTH_CAP_FAIR = 64

DEEP_BENCHMARK_DEFAULT_POSITIONS = 100000
ULTRA_BENCHMARK_DEFAULT_POSITIONS = 1000000
BENCHMARK_VERSION = "deep-v1"
BENCHMARK_SEED = 20260914
BENCHMARK_MODEL_TIME_MS = 30
BENCHMARK_TEACHER_TIME_MS = 250
BENCHMARK_TEACHER_DEPTH = 12

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
GAMES_DIR = os.path.join(BASE_DIR, "games")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
CHECKPOINT_DIR = os.path.join(MODELS_DIR, "checkpoints")
for d in (MODELS_DIR, DATA_DIR, GAMES_DIR, REPORTS_DIR, CHECKPOINT_DIR):
    os.makedirs(d, exist_ok=True)

                                                                            
                                                                            
                                                           
MODEL_TARGET_PATH = os.path.join(MODELS_DIR, "v8_3m_strong.pt")

# P0-17: the project is V8-oriented. There is NO automatic substitution of
# V8 with an older model: if v8_3m_strong.pt is absent the default path
# resolution raises MODEL NOT FOUND instead of silently playing another net.
V8_MODEL_NAME = "v8_3m_strong.pt"
V8_MODEL_PATH = os.path.join(MODELS_DIR, V8_MODEL_NAME)


def resolve_default_model_path():
    if os.path.isfile(V8_MODEL_PATH) and os.path.getsize(V8_MODEL_PATH) > 0:
        return V8_MODEL_PATH
    raise FileNotFoundError(
        "MODEL NOT FOUND: models/v8_3m_strong.pt is required. "
        "No automatic substitution with older models.")


BEST_MODEL_PATH = V8_MODEL_PATH  # A path, not a requirement for non-NNUE modes.
CURRENT_MODEL_PATH = os.path.join(MODELS_DIR, "current.pt")


# P0-18: checkpoint metadata (actual stored params/arch) is authoritative —
# the global MODEL_SIZE=5M preset is NOT the source of truth for V8.
def checkpoint_metadata(model_path):
    """Read real architecture metadata from a checkpoint file.

    Returns dict(params, feature_dim, hidden1, hidden2, policy_dim, name).
    params is counted from the stored tensors when not recorded.
    """
    import torch
    cp = torch.load(str(model_path), map_location="cpu", weights_only=False)
    sd = cp.get("model_state_dict", cp) if isinstance(cp, dict) else {}
    try:
        params = cp.get("params") if isinstance(cp, dict) else None
        if params is None:
            params = sum(int(v.numel()) for v in sd.values()
                         if hasattr(v, "numel"))
        params = int(params)
    except Exception:
        params = None
    try:
        feature_dim = int(sd["input_layer.weight"].shape[1])
    except Exception:
        feature_dim = FEATURE_DIM
    try:
        hidden1 = int(sd["input_layer.weight"].shape[0])
    except Exception:
        hidden1 = None
    try:
        hidden2 = int(sd["hidden_layer.weight"].shape[0])
    except Exception:
        hidden2 = None
    try:
        policy_dim = int(sd["policy_from.weight"].shape[0])
    except Exception:
        policy_dim = None
    name = None
    try:
        name = cp.get("name") if isinstance(cp, dict) else None
    except Exception:
        pass
    return {"params": params, "feature_dim": feature_dim,
            "hidden1": hidden1, "hidden2": hidden2,
            "policy_dim": policy_dim, "name": name}


def resolve_model_dims_from_checkpoint(model_path):
    """Authoritative dims for a checkpoint (P0-18)."""
    meta = checkpoint_metadata(model_path)
    dims = {"feature_dim": meta["feature_dim"] or FEATURE_DIM}
    if meta["hidden1"]:
        dims["hidden1"] = meta["hidden1"]
    if meta["hidden2"]:
        dims["hidden2"] = meta["hidden2"]
    if meta["policy_dim"]:
        dims["policy_dim"] = meta["policy_dim"]
    if "hidden1" not in dims or "hidden2" not in dims:
        # Unknown arch: nearest preset by real param count (not MODEL_SIZE).
        size = meta["params"] or MODEL_SIZE
        dims = resolve_model_dims(size)
    return dims

LLM_MODEL_INFO = {
    "qwen2.5-1.5b": {"name": "Qwen2.5-1.5B", "ollama_model": "qwen2.5:1.5b"},
    "qwen2.5-3b": {"name": "Qwen2.5-3B", "ollama_model": "qwen2.5:3b"},
}
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


def get_llm_model_info(model_key):
    return LLM_MODEL_INFO.get(model_key)

MAX_PARALLEL_GAMES = max(1, min(24, os.cpu_count() or 4))
GAMES_POLL_MS = 700
ACTIVE_STATE_POLL_MS = 250

                                                                            
AUTO_PREPARE_OLLAMA = os.environ.get("CHESSNNUE_AUTO_PREPARE_OLLAMA", "1") != "0"
AUTO_TRAIN_3M = os.environ.get("CHESSNNUE_AUTO_TRAIN_3M", "0") != "0"

# HF auto-install on model select (spec §11): default ON. When ON, selecting
# an hf:<repo> model auto-runs CHECK -> DOWNLOAD -> VERIFY -> LOAD ->
# HEALTH_CHECK instead of returning NOT READY. Set to "0" to require an
# explicit Download click first (then NOT READY is honest).
AUTO_DOWNLOAD_HF = os.environ.get("CHESSNNUE_AUTO_DOWNLOAD_HF", "1") != "0"
AUTO_PREPARE_HF = os.environ.get("CHESSNNUE_AUTO_PREPARE_HF", "1") != "0"
OLLAMA_MODEL_KEYS = tuple(LLM_MODEL_INFO.keys())

# ---------------- Knowledge layer (§46) ----------------
# Canonical defaults live in engine.knowledge.config.KnowledgeConfig;
# these flat overrides keep launcher/.bat integration simple.
KNOWLEDGE_DB_PATH = os.path.join(DATA_DIR, "chess_knowledge.sqlite3")
KNOWLEDGE_NOVELTY_THRESHOLD = 0.55
KNOWLEDGE_HARD_THRESHOLD = 0.55
KNOWLEDGE_SURPRISE_THRESHOLD = 1.5
KNOWLEDGE_TEACHER_DEEP_THRESHOLD = 0.65
KNOWLEDGE_GOLD_THRESHOLD = 0.75
KNOWLEDGE_MAX_GOLD_SIZE = 200000
KNOWLEDGE_MAX_HARD_SIZE = 500000
KNOWLEDGE_MAX_NOVEL_SIZE = 500000
KNOWLEDGE_REPLAY_WEIGHTS = {
    "normal": 0.40, "hard": 0.15, "novel": 0.10, "gold": 0.10,
    "tactical": 0.10, "model_error": 0.10, "contrastive": 0.05,
}
KNOWLEDGE_PATTERN_WEIGHTS = {
    "KING_ATTACK": 3.5, "SACRIFICE": 4.0, "TACTICAL": 3.0, "HARD": 3.0,
    "NOVEL": 2.0, "MATE": 5.0, "FORCED_WIN": 5.0, "MODEL_ERROR": 5.0,
}
KNOWLEDGE_NEIGHBOR_COUNT = 4
KNOWLEDGE_CONTRASTIVE_COUNT = 2
KNOWLEDGE_SYNTHETIC_VARIANT_COUNT = 3
KNOWLEDGE_REGRESSION_WEIGHT = 2.0
KNOWLEDGE_REPEAT_ERROR_WEIGHT = 6.0
KNOWLEDGE_DEFAULT_WORKERS = 8
