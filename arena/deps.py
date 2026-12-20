"""Runtime dependency checks and safe in-venv installation.

The HF download path used to fail with "huggingface_hub is required" even
though the package was installed. Root cause: the check conflated *importing
huggingface_hub* with *importing snapshot_download*, inside a single broad
try/except, and reported the wrong stage. This module fixes that properly:

  * it checks each dependency individually and reports exactly which one is
    missing;
  * it installs missing packages into the SAME interpreter that is running the
    app (``sys.executable``), so a project running from ``.venv`` never
    silently installs into a global Python;
  * after installing it re-runs the check and only reports success if the
    import now actually works.

It is deliberately dependency-light: it uses ``importlib`` and
``subprocess`` only.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import threading


# name to import, human label, and the pip requirement string.
HF_DEPENDENCIES = [
    ("huggingface_hub", "huggingface_hub", "huggingface_hub>=0.23"),
    ("transformers", "transformers", "transformers>=4.40"),
    ("safetensors", "safetensors", "safetensors>=0.4"),
    ("torch", "torch", "torch"),
    ("accelerate", "accelerate", "accelerate>=0.30"),
]

_INSTALL_LOCK = threading.Lock()
_LAST_RESULT = {}


def in_venv() -> bool:
    return sys.prefix != sys.base_prefix


def _can_import(module: str, attr: str = None) -> tuple:
    """Return (ok, version_or_error). Checks the MODULE (and optionally an
    attribute of it) in isolation, so a partially-installed package is
    reported honestly rather than as a generic 'required' error."""
    try:
        mod = importlib.import_module(module)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if attr is not None and not hasattr(mod, attr):
        return False, f"missing attribute {attr!r}"
    version = getattr(mod, "__version__", None)
    return True, version or "installed"


def check_dependencies(extra: list = None) -> dict:
    """Check every HF dependency individually. Returns a report dict:

        {
          "ok": bool,
          "python": sys.executable,
          "in_venv": bool,
          "prefix": str,
          "dependencies": [
             {"module","label","import_ok","version","error","requirement"},
             ...
          ],
          "missing": [label, ...],
        }
    """
    deps = list(HF_DEPENDENCIES)
    if extra:
        deps.extend(extra)
    rows = []
    missing = []
    for module, label, req in deps:
        # Attribute checks that matter for the real code paths.
        attr = None
        if module == "huggingface_hub":
            attr = "snapshot_download"
        elif module == "transformers":
            attr = "AutoModelForCausalLM"
        ok, info = _can_import(module, attr)
        rows.append({
            "module": module,
            "label": label,
            "import_ok": ok,
            "version": info if ok else None,
            "error": None if ok else info,
            "requirement": req,
        })
        if not ok:
            missing.append(label)
    return {
        "ok": not missing,
        "python": sys.executable,
        "in_venv": in_venv(),
        "prefix": sys.prefix,
        "dependencies": rows,
        "missing": missing,
    }


def format_dependency_report(report: dict = None) -> str:
    report = report or check_dependencies()
    lines = ["HUGGING FACE DEPENDENCIES", ""]
    for row in report["dependencies"]:
        if row["import_ok"]:
            lines.append(f"  {row['label']:<18} \u2713 {row['version']}")
        else:
            lines.append(f"  {row['label']:<18} \u2717 NOT INSTALLED  ({row['error']})")
    lines.append("")
    lines.append(f"  python:   {report['python']}")
    lines.append(f"  venv:     {report['in_venv']} ({report['prefix']})")
    lines.append("")
    lines.append("STATUS: " + ("READY" if report["ok"]
                               else f"MISSING {report['missing']}"))
    return "\n".join(lines)


def _pip_available() -> bool:
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "--version"],
                           capture_output=True, text=True, timeout=60)
        return r.returncode == 0
    except Exception:
        try:
            import pip  # noqa: F401
            return True
        except Exception:
            return False


def install_dependencies(packages: list = None, log_cb=None,
                         upgrade: bool = False) -> dict:
    """Install the given pip requirements INTO the running interpreter.

    Uses ``sys.executable -m pip install`` so packages land in the exact
    environment the app runs from. Returns the fresh dependency report after
    installation (never a fabricated success)."""
    def _log(msg):
        print(f"[HF-DEPS] {msg}", flush=True)
        if log_cb:
            try:
                log_cb(msg)
            except Exception:
                pass

    with _INSTALL_LOCK:
        before = check_dependencies()
        if before["ok"] and not upgrade:
            return before
        if not _pip_available():
            report = dict(before)
            report["install_error"] = (
                "pip is not available in this interpreter; cannot auto-install. "
                f"Run manually: {sys.executable} -m pip install "
                + " ".join(packages or [d["requirement"] for d in before["dependencies"]]))
            _LAST_RESULT.update(report)
            report["ok"] = False
            return report

        reqs = packages or [d["requirement"] for d in before["dependencies"]
                            if not d["import_ok"]]
        if not reqs:
            reqs = [d["requirement"] for d in before["dependencies"]]
        cmd = [sys.executable, "-m", "pip", "install"]
        if upgrade:
            cmd.append("--upgrade")
        cmd.extend(reqs)
        _log("installing into " + sys.executable)
        _log(" ".join(cmd))
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        except Exception as exc:
            report = dict(before)
            report["install_error"] = f"{type(exc).__name__}: {exc}"
            report["ok"] = False
            _LAST_RESULT.update(report)
            return report
        tail = (proc.stdout or "")[-1500:] + (proc.stderr or "")[-1500:]
        _log(f"pip exit code: {proc.returncode}")
        # invalidate import caches so the re-check sees the new packages
        importlib.invalidate_caches()
        after = check_dependencies()
        after["install_exit_code"] = proc.returncode
        after["install_log_tail"] = tail
        _LAST_RESULT.update(after)
        if not after["ok"]:
            after["install_error"] = (
                "installation did not resolve all imports; still missing: "
                + ", ".join(after["missing"]))
        return after


def ensure_dependencies(auto_install: bool = True, log_cb=None) -> dict:
    """Check; if something is missing and auto-install is allowed, install it
    and re-check. Returns the final report."""
    report = check_dependencies()
    if report["ok"] or not auto_install:
        return report
    return install_dependencies(log_cb=log_cb)
