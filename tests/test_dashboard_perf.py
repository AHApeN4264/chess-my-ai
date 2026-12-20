"""Dashboard metadata-only tests (§121-122): page views must never
torch.load checkpoints, SHA-hashing happens only for new/changed files,
summary works with missing files, SSE/revision is delta-based."""
import json
import os
import shutil
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch


def _counting_load():
    calls = {"n": 0}
    real = torch.load

    def wrap(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    torch.load = wrap
    return calls


def test_summary_no_torch_load_warm():
    import gui.web_server as WS
    real = torch.load
    calls = {"n": 0}

    def wrap(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    torch.load = wrap
    try:
        WS.list_available_models()  # warms the describe cache
        calls["n"] = 0
        WS.list_available_models()
        assert calls["n"] == 0, f"warm list loaded {calls['n']} checkpoints"
        s = WS.models_summary()
        assert calls["n"] == 0, f"summary loaded {calls['n']} checkpoints"
        assert s["total"] >= 1 and isinstance(s["models"], list)
    finally:
        torch.load = real


def test_summary_missing_checkpoint_safe():
    import gui.web_server as WS
    name, cautious = WS._describe_checkpoint(
        os.path.join("models", "no_such_model_xyz.pt"))
    assert name is None and cautious is False


def _mm_with_tmp():
    from training import model_metrics as MM
    tmp = tempfile.mkdtemp(prefix="mmtest_")
    MM.STORE_PATH = os.path.join(tmp, "model_metrics.json")
    with MM._lock:
        MM._cache.update({"store": None, "mtime": None,
                          "size": None, "revision": 0})
    return MM, tmp


def test_metrics_second_discover_no_rehash():
    MM, tmp = _mm_with_tmp()
    calls = {"n": 0}
    real_sha = MM.sha256_file
    MM.sha256_file = lambda p: (calls.__setitem__("n", calls["n"] + 1),
                                real_sha(p))[1]
    try:
        f1 = os.path.join(tmp, "a.pt")
        open(f1, "wb").write(b"fake-ckpt-1")
        MM.discover_models(models_dir=tmp)
        first = calls["n"]
        assert first >= 1
        MM.discover_models(models_dir=tmp)
        assert calls["n"] == first, "second discover re-hashed unchanged file"
    finally:
        MM.sha256_file = real_sha
        shutil.rmtree(tmp, ignore_errors=True)


def test_new_model_invalidates_only_itself():
    MM, tmp = _mm_with_tmp()
    calls = {"n": 0}
    real_sha = MM.sha256_file
    MM.sha256_file = lambda p: (calls.__setitem__("n", calls["n"] + 1),
                                real_sha(p))[1]
    try:
        open(os.path.join(tmp, "a.pt"), "wb").write(b"fake-ckpt-1")
        MM.discover_models(models_dir=tmp)
        calls["n"] = 0
        open(os.path.join(tmp, "b.pt"), "wb").write(b"fake-ckpt-2")
        MM.discover_models(models_dir=tmp)
        assert calls["n"] == 1, f"expected 1 hash, got {calls['n']}"
    finally:
        MM.sha256_file = real_sha
        shutil.rmtree(tmp, ignore_errors=True)


def test_metrics_revision_bumps():
    MM, tmp = _mm_with_tmp()
    try:
        r0 = MM.metrics_revision()
        f1 = os.path.join(tmp, "a.pt")
        open(f1, "wb").write(b"fake-ckpt-1")
        MM.ensure_model(f1)
        assert MM.metrics_revision() > r0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_eval_discover_skips_unchanged():
    import evaluation_system as ES
    tmp = tempfile.mkdtemp(prefix="evaltest_")
    old_dir, old_db = ES.MODELS_DIR, ES.REGISTRY_DB
    ES.MODELS_DIR = tmp
    ES.REGISTRY_DB = os.path.join(tmp, "reg.sqlite3")
    try:
        f1 = os.path.join(tmp, "m.pt")
        data = b"x" * 100
        open(f1, "wb").write(data)
        st = os.stat(f1)
        ES.init_registry()
        with ES._db() as conn:
            try:
                conn.execute("ALTER TABLE models ADD COLUMN file_mtime REAL")
            except Exception:
                pass
            eid = os.path.relpath(f1, ES.BASE_DIR).replace("\\", "/")
            conn.execute(
                "INSERT OR REPLACE INTO models(id,path,name,params,"
                "file_size,file_mtime,model_hash,metadata_json,created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (eid, os.path.abspath(f1), "m", 123, st.st_size,
                 st.st_mtime, "deadbeef", "{}", 0.0))
        calls = {"n": 0}
        real_ci = ES.checkpoint_info
        ES.checkpoint_info = lambda p: (calls.__setitem__("n", calls["n"] + 1),
                                        real_ci(p))[1]
        try:
            ES.discover_models()
            assert calls["n"] == 0, "unchanged file re-loaded"
            open(f1, "ab").write(b"y")  # change mtime+size
            ES.discover_models()
            assert calls["n"] == 1, "changed file not re-loaded"
        finally:
            ES.checkpoint_info = real_ci
    finally:
        ES.MODELS_DIR, ES.REGISTRY_DB = old_dir, old_db
        shutil.rmtree(tmp, ignore_errors=True)


def test_summary_100_metadata_models_no_checkpoint_touch():
    import gui.web_server as WS
    real = torch.load
    calls = {"n": 0}

    def wrap(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    torch.load = wrap
    try:
        rows = [{"id": f"models/fake_{i}.pt", "filename": f"fake_{i}.pt",
                 "name": f"fake {i}", "path": None} for i in range(100)]
        real_list = WS.list_available_models
        WS.list_available_models = lambda: rows
        try:
            s = WS.models_summary()
            assert s["total"] == 100 and len(s["models"]) == 100
            assert calls["n"] == 0
        finally:
            WS.list_available_models = real_list
    finally:
        torch.load = real
