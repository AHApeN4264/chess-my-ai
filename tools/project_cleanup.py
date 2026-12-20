"""Safe project cleanup: classify-only by default, delete only with --apply.

Categories: SAFE_DELETE / ARCHIVE / KEEP / UNKNOWN.
Never touches: data/evolution, data/model_lab, data/matches, data/perf,
data/eval, data/knowledge, promotion ledger, model registry, match history,
experiment history, .venv, models/ weights.

Usage:
  python tools/project_cleanup.py            # dry-run audit only
  python tools/project_cleanup.py --apply    # delete SAFE_DELETE + quarantine ARCHIVE
"""
import os, sys, json, shutil, time, fnmatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVE_ROOT = os.path.join(ROOT, "archive", "legacy", time.strftime("%Y%m%d"))

PROTECTED_PREFIXES = (
    "data/evolution", "data/model_lab", "data/matches", "data/perf",
    "data/eval", "data/knowledge", ".venv", "models",
)
PROTECTED_FILES = (
    "data/promotion_ledger.jsonl", "data/model_registry.sqlite3",
    "data/evaluation.sqlite3", "data/chess_knowledge.sqlite3",
)

# Reference check: search these for filename references before acting.
REF_SCOPES = ("*.py", "*.bat", "*.ps1", "*.md", "*.json")


def rel(p):
    return os.path.relpath(p, ROOT).replace(os.sep, "/")


def is_protected(rp):
    rp = rp.replace(os.sep, "/")
    for pre in PROTECTED_PREFIXES:
        if rp == pre or rp.startswith(pre + "/"):
            return True
    if rp in PROTECTED_FILES:
        return True
    return False


def find_candidates():
    cands = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        # never descend into venv / archive / .git
        rp_dir = rel(dirpath)
        if rp_dir.startswith(".venv") or rp_dir.startswith("archive"):
            dirnames[:] = []
            continue
        if ".git" in dirnames:
            dirnames.remove(".git")
        if "__pycache__" in dirnames:
            cands.append((os.path.join(dirpath, "__pycache__"), "pycache-dir"))
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            rp = rel(fp)
            if is_protected(rp):
                continue
            if fn.endswith((".pyc", ".pyo")):
                cands.append((fp, "bytecode"))
            elif fn.endswith(".bak"):
                cands.append((fp, "backup"))
            elif fn.startswith("generate_dbg") or fn.startswith("unittest_resume"):
                cands.append((fp, "debug-artifact"))
    # specific suspects (root)
    for fn in ("test_checkpoint.py", "test_job.py"):
        fp = os.path.join(ROOT, fn)
        if os.path.isfile(fp):
            cands.append((fp, "root-smoke-script"))
    # historical logs in reports (logs only, never JSON evidence)
    rep = os.path.join(ROOT, "reports")
    if os.path.isdir(rep):
        for fn in os.listdir(rep):
            if fn.endswith((".log", ".err")):
                cands.append((os.path.join(rep, fn), "report-log"))
    return cands


def referenced(basename):
    """Grep project (excluding .venv/archive) for references to basename."""
    hits = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        rp_dir = rel(dirpath)
        if rp_dir.startswith((".venv", "archive")):
            dirnames[:] = []
            continue
        if ".git" in dirnames:
            dirnames.remove(".git")
        for fn in filenames:
            if not (fn.endswith((".py", ".bat", ".ps1", ".md", ".json", ".txt"))):
                continue
            fp = os.path.join(dirpath, fn)
            if os.path.basename(fp) == basename:
                continue
            try:
                if os.path.getsize(fp) > 2_000_000:
                    continue
                with open(fp, encoding="utf-8", errors="ignore") as f:
                    txt = f.read()
                if basename in txt:
                    hits.append(rel(fp))
                    if len(hits) >= 5:
                        return hits
            except Exception:
                pass
    return hits


def classify(fp, kind):
    rp = rel(fp)
    if kind in ("pycache-dir", "bytecode"):
        return "SAFE_DELETE", "regenerated interpreter cache"
    if kind == "backup":
        refs = referenced(os.path.basename(fp))
        if refs:
            return "UNKNOWN", "referenced backup: %s" % refs[:2]
        return "ARCHIVE", "backup file, quarantine first"
    if kind == "debug-artifact":
        refs = referenced(os.path.basename(fp))
        if refs:
            return "UNKNOWN", "referenced: %s" % refs[:2]
        return "ARCHIVE", "debug/checkpoint artifact"
    if kind == "root-smoke-script":
        # test_checkpoint.py writes test jobs into the REAL jobs DB on run;
        # tests/test_checkpoint_resume.py is the proper suite.
        return "ARCHIVE", "ad-hoc root smoke script (proper suite lives in tests/)"
    if kind == "report-log":
        return "ARCHIVE", "historical log, evidence JSON stays"
    return "UNKNOWN", "unclassified"


def audit():
    rows = []
    total = 0
    for fp, kind in find_candidates():
        cat, reason = classify(fp, kind)
        try:
            if os.path.isdir(fp):
                sz = sum(os.path.getsize(os.path.join(dp, f))
                         for dp, _, fs in os.walk(fp) for f in fs)
            else:
                sz = os.path.getsize(fp)
        except Exception:
            sz = 0
        total += sz
        rows.append({"path": rel(fp), "kind": kind, "category": cat,
                     "bytes": sz, "reason": reason,
                     "action": ("delete" if cat == "SAFE_DELETE"
                                else "quarantine" if cat == "ARCHIVE"
                                else "retain")})
    return rows, total


def main():
    apply = "--apply" in sys.argv
    rows, total = audit()
    from collections import Counter
    cats = Counter(r["category"] for r in rows)
    print("=== PROJECT CLEANUP %s ===" % ("APPLY" if apply else "DRY-RUN"))
    print("candidates=%d bytes=%.1fMB" % (len(rows), total / 1e6))
    for c in ("SAFE_DELETE", "ARCHIVE", "KEEP", "UNKNOWN"):
        n = cats.get(c, 0)
        b = sum(r["bytes"] for r in rows if r["category"] == c)
        print("  %-11s files=%d bytes=%.2fMB" % (c, n, b / 1e6))
    for r in rows:
        if r["category"] in ("ARCHIVE", "UNKNOWN"):
            print("  [%s] %s (%s)" % (r["category"], r["path"], r["reason"]))
    if not apply:
        print("Dry-run only. Re-run with --apply to delete SAFE_DELETE + quarantine ARCHIVE.")
        return 0
    # apply (dirs first; skip children of already-removed dirs)
    deleted = archived = 0
    db = db0 = 0
    removed_dirs = []
    ordered = sorted(rows, key=lambda r: (r["kind"] not in ("pycache-dir",),
                                          r["path"]))
    for r in ordered:
        fp = os.path.join(ROOT, r["path"])
        if any(fp.startswith(d + os.sep) for d in removed_dirs):
            deleted += 1
            db += r["bytes"]
            continue
        if r["category"] == "SAFE_DELETE":
            try:
                if os.path.isdir(fp):
                    shutil.rmtree(fp, ignore_errors=False)
                    removed_dirs.append(fp)
                else:
                    os.remove(fp)
                deleted += 1
                db += r["bytes"]
            except FileNotFoundError:
                deleted += 1
                db += r["bytes"]
            except Exception as e:
                print("  delete-fail %s: %s" % (r["path"], e))
        elif r["category"] == "ARCHIVE":
            try:
                dst = os.path.join(ARCHIVE_ROOT, r["path"])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(fp, dst)
                archived += 1
                db0 += r["bytes"]
            except Exception as e:
                print("  archive-fail %s: %s" % (r["path"], e))
    print("deleted=%d (%.2fMB) archived=%d (%.2fMB) -> %s" % (
        deleted, db / 1e6, archived, db0 / 1e6, ARCHIVE_ROOT))
    man = {"at": time.time(), "deleted": deleted, "archived": archived,
           "archive_root": ARCHIVE_ROOT}
    os.makedirs(os.path.dirname(os.path.join(ARCHIVE_ROOT, "manifest.json")), exist_ok=True)
    json.dump(man, open(os.path.join(ARCHIVE_ROOT, "manifest.json"), "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
