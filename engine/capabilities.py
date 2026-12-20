"""VERSION/CAPABILITY POLICY — the ONE source of truth for engine features.

Replaces every `if filename == "v8_3m_strong.pt"` routing check. Callers ask:

    capabilities_for_version("10.4")      # version string
    capabilities_for_model(model_path)    # checkpoint path (-> version)

Feature inheritance: a feature appears ONLY in the newest model at
introduction time (`introduced_in`) and is inherited automatically by ALL
descendants (`inheritance = "descendants"`). No manual per-version lists.

Example: multi_agent_council introduced_in="10.4" means 10.3 and older get
False, 10.4/10.5/.../11.x/.../15.x get True.
"""

from __future__ import annotations

import os
import re

# Feature -> version that first introduces it. Everything newer inherits.
FEATURE_INTRODUCED_IN: dict[str, str] = {
    "deep_search": "8.0",            # V8 generation deep pipeline
    "strong_repetition_guard": "8.0",
    "adaptive_depth": "8.0",
    "batched_leaf_eval": "10.0",
    "multi_agent_council": "10.4",   # newest at implementation time
    "conversion_mode": "10.4",
    "speculative_reply_search": "10.4",
    # Reasoning Engine V2 pipeline (newest only, descendants inherit).
    "reasoning_v2": "10.4",
    "ponder": "10.4",
    "batched_search": "10.4",
    # FutureLinePlanner: multi-horizon planning on top of search.
    # EXPERIMENTAL until bench + arena prove net value (§239).
    "future_planning": "10.4",
}


def hardware_flags() -> dict:
    """Performance flags resolved from REAL hardware, never assumed."""
    flags: dict = {"cuda": False, "bf16": False, "cuda_graphs": False,
                   "device": "cpu"}
    try:
        import torch
        if torch.cuda.is_available():
            flags["cuda"] = True
            flags["device"] = "cuda"
            try:
                flags["bf16"] = bool(torch.cuda.is_bf16_supported())
            except Exception:
                flags["bf16"] = False
    except Exception:
        pass
    return flags

FEATURE_INHERITANCE: dict[str, str] = {
    name: "descendants" for name in FEATURE_INTRODUCED_IN
}

ALL_FEATURES: tuple[str, ...] = tuple(FEATURE_INTRODUCED_IN)

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)$")


def parse_version(v: str) -> tuple[int, int]:
    m = _VERSION_RE.match(str(v).strip())
    if not m:
        raise ValueError(f"bad version {v!r}")
    return int(m.group(1)), int(m.group(2))


def _gte(a: str, b: str) -> bool:
    return parse_version(a) >= parse_version(b)


def features_for_version(version: str) -> dict[str, bool]:
    """All capabilities for a version (descendants inherit automatically)."""
    out: dict[str, bool] = {}
    for feat, intro in FEATURE_INTRODUCED_IN.items():
        try:
            out[feat] = _gte(str(version), str(intro))
        except ValueError:
            out[feat] = False
    return out


def introduced_features(version: str) -> list[str]:
    """Features whose introduced_in == version (the 'new' of this release)."""
    return [f for f, i in FEATURE_INTRODUCED_IN.items()
            if str(i).strip() == str(version).strip()]


def inherited_features(version: str) -> list[str]:
    """Features inherited from ancestors (introduced earlier, still active)."""
    out = []
    for f, intro in FEATURE_INTRODUCED_IN.items():
        try:
            if _gte(str(version), str(intro)) and str(intro).strip() != str(version).strip():
                out.append(f)
        except ValueError:
            pass
    return sorted(out)


def feature_manifest(version: str) -> dict:
    return {
        "version": str(version),
        "introduced_features": sorted(introduced_features(version)),
        "inherited_features": sorted(inherited_features(version)),
        "capabilities": features_for_version(version),
        "inheritance": "descendants",
    }


# ---- checkpoint path -> version -------------------------------------------
#
# Resolution priority (never rewrite immutable checkpoint weights):
#   1. registry explicit metadata, matched by checkpoint SHA256
#      (Model Registry sidecar — authoritative for known files);
#   2. checkpoint's own explicit "version" key;
#   3. safe parser (model_name / generation / filename);
#   4. UNKNOWN (None) — never silently defaulted to "10.0".

_REGISTRY_CACHE: dict = {}
_FILE_ID_CACHE: dict = {}


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sha_of_file(path: str) -> str | None:
    try:
        import hashlib
        st = os.stat(path)
        key = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
        hit = _FILE_ID_CACHE.get(key)
        if hit:
            return hit
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        digest = h.hexdigest()
        _FILE_ID_CACHE[key] = digest
        if len(_FILE_ID_CACHE) > 64:
            _FILE_ID_CACHE.pop(next(iter(_FILE_ID_CACHE)))
        return digest
    except Exception:
        return None


def _registry_version_for_path(model_path: str) -> str | None:
    """Sidecar lookup: SHA256 -> registered version. Direct JSON read on
    purpose (no model_registry import -> no import cycle)."""
    try:
        sha = _sha_of_file(model_path)
        if not sha:
            return None
        reg_path = os.path.join(_project_root(), "data", "evolution",
                                "registry.json")
        mtime = os.path.getmtime(reg_path)
        cached = _REGISTRY_CACHE.get("entries")
        if cached is None or cached[0] != mtime:
            import json
            with open(reg_path, encoding="utf-8") as f:
                reg = json.load(f)
            entries = reg.get("versions", {}) or {}
            _REGISTRY_CACHE["entries"] = (mtime, entries)
        else:
            entries = cached[1]
        for ver, rec in entries.items():
            try:
                if str(rec.get("checkpoint_hash", "")).lower() == sha.lower():
                    return str(ver)
            except Exception:
                continue
    except Exception:
        pass
    return None


def _version_from_string(s: str) -> str | None:
    """'v10_10m_v10_4' -> 10.4, 'v10' -> 10.0, '10.4' -> 10.4.

    '_10m' is the PARAMETER CLASS (10M), never a version: only dotted
    versions or a trailing vX_Y token count. 'v10_10m_experimental'
    therefore yields None (caller falls through to the next metadata
    key, e.g. generation='v10' -> 10.0).
    """
    s = str(s).strip()
    if s.lower().endswith(".pt"):
        s = s[:-3]
    dots = list(re.finditer(r"(\d+)\.(\d+)", s))
    if dots:
        m = dots[-1]
        return f"{int(m.group(1))}.{int(m.group(2))}"
    m = re.search(r"[vV](\d+)[._](\d+)\s*$", s)
    if m:
        return f"{int(m.group(1))}.{int(m.group(2))}"
    m = re.search(r"[vV](\d+)\s*$", s)
    if m:
        return f"{int(m.group(1))}.0"
    return None


def _version_from_checkpoint_meta(cp: dict) -> str | None:
    # Explicit "version" key first; only then the fuzzy keys.
    try:
        v = cp.get("version")
        if v is not None:
            parsed = _version_from_string(str(v))
            if parsed:
                return parsed
    except Exception:
        pass
    for key in ("model_name", "generation"):
        try:
            v = cp.get(key)
        except Exception:
            continue
        if v is None:
            continue
        parsed = _version_from_string(str(v))
        if parsed:
            return parsed
    return None


_version_memo: dict = {}


def version_for_model_path(model_path: str | None) -> str | None:
    """Best-effort version string for a checkpoint, or None (UNKNOWN).

    Priority: registry sidecar by SHA > checkpoint explicit version >
    safe parser > UNKNOWN. UNKNOWN is returned as None, never silently
    mapped to a default version.

    Results are memoized per (abspath, size, mtime) because resolution
    may deserialize the whole checkpoint via torch.load, which costs
    hundreds of ms on every call otherwise.
    """
    if not model_path:
        return None
    try:
        _ap = os.path.abspath(str(model_path))
        _st = os.stat(_ap)
        _mkey = (_ap, int(_st.st_size), int(_st.st_mtime_ns))
    except Exception:
        _mkey = (str(model_path), -1, -1)
    try:
        if _mkey in _version_memo:
            return _version_memo[_mkey]
    except Exception:
        pass
    _v = _version_for_model_path_uncached(model_path)
    try:
        if len(_version_memo) > 64:
            _version_memo.clear()
        _version_memo[_mkey] = _v
    except Exception:
        pass
    return _v


def _version_for_model_path_uncached(model_path: str | None) -> str | None:
    if not model_path:
        return None
    base = os.path.basename(str(model_path))
    try:
        import json as _json
        try:
            from config import MODELS_DIR as _md
        except Exception:
            _md = "models"
        _cache_path = os.path.join(str(_md), ".meta_cache.json")
        if os.path.isfile(str(model_path)) and os.path.isfile(_cache_path):
            try:
                _st = os.stat(str(model_path))
                _key = (os.path.abspath(str(model_path)) + "|"
                        + str(_st.st_size) + "|" + str(_st.st_mtime_ns))
                with open(_cache_path, encoding="utf-8") as cache_file:
                    _data = _json.load(cache_file)
                _rec = _data.get(_key) if isinstance(_data, dict) else None
                if isinstance(_rec, dict) and _rec.get("version"):
                    return str(_rec["version"])
            except Exception:
                pass
    except Exception:
        pass
    # 1. Registry sidecar (authoritative for known files).
    try:
        if os.path.isfile(str(model_path)):
            v = _registry_version_for_path(str(model_path))
            if v:
                return v
    except Exception:
        pass
    # 2-3. Checkpoint metadata + filename hint (torch loaded lazily).
    try:
        import torch
        if os.path.isfile(str(model_path)):
            cp = torch.load(str(model_path), map_location="cpu",
                            weights_only=False)
            if isinstance(cp, dict):
                v = _version_from_checkpoint_meta(cp)
                if v:
                    return v
    except Exception:
        pass
    parsed = _version_from_string(base)
    if parsed:
        return parsed
    return None


def capabilities_for_version(version: str) -> dict[str, bool]:
    return features_for_version(version)


def capabilities_for_model(model_path: str | None,
                           fallback_legacy: bool = True) -> dict[str, bool]:
    """Capabilities for a checkpoint path.

    Version metadata wins. If the version is unknown and fallback_legacy is
    set, the legacy V8/V9 filename behaviour is preserved (deep on), so old
    models never silently lose their pipeline. Unknown non-V8 models get the
    safe fast subset (no council).
    """
    ver = version_for_model_path(model_path)
    if ver is not None:
        try:
            return features_for_version(ver)
        except Exception:
            pass
    if fallback_legacy:
        base = os.path.basename(str(model_path or "")).lower()
        if base in ("v8_3m_strong.pt", "v9_3m_strong.pt"):
            caps = {f: False for f in ALL_FEATURES}
            caps.update({"deep_search": True,
                         "strong_repetition_guard": True,
                         "adaptive_depth": True})
            return caps
    return {f: False for f in ALL_FEATURES}
