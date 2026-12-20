"""Minimal stdlib test runner (no pytest dependency).

Runs every tests/test_*.py::test_* function that takes no arguments.
Skips functions requiring fixtures (reports SKIP, not FAIL).

Usage:
  python tools/run_tests.py [substring] [--quiet]
"""
import importlib.util
import inspect
import pathlib
import sys
import traceback

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    filt = ""
    quiet = False
    for a in sys.argv[1:]:
        if a == "--quiet":
            quiet = True
        else:
            filt = a
    files = sorted((ROOT / "tests").glob("test_*.py"))
    ok = fail = skip = skip_env = 0
    fails = []
    for f in files:
        if filt and filt not in f.stem:
            continue
        mod = "t_%s" % f.stem
        try:
            spec = importlib.util.spec_from_file_location(mod, str(f))
            m = importlib.util.module_from_spec(spec)
            sys.modules[mod] = m
            spec.loader.exec_module(m)
        except ModuleNotFoundError as e:
            # Optional screen-control deps (cv2/mss/pyautogui): honest
            # SKIP, not FAIL — the suite must stay green on machines
            # without the screen stack (real training runs use venv).
            missing = getattr(e, "name", "") or ""
            if any(k in missing for k in ("cv2", "mss", "pyautogui",
                                          "numpy")) or any(
                    k in str(e) for k in ("cv2", "mss", "pyautogui")):
                skip_env += 1
                if not quiet:
                    print("SKIPPED %s: optional screen dependency "
                          "unavailable (%s)" % (f.stem, e))
                continue
            fail += 1
            fails.append((f.stem, "<import>", "%s: %s" % (type(e).__name__, e)))
            if not quiet:
                print("IMPORT-FAIL %s: %s" % (f.stem, e))
            continue
        except Exception as e:
            fail += 1
            fails.append((f.stem, "<import>", "%s: %s" % (type(e).__name__, e)))
            if not quiet:
                print("IMPORT-FAIL %s: %s" % (f.stem, e))
            continue
        for n in dir(m):
            if not n.startswith("test_"):
                continue
            fn = getattr(m, n)
            if not callable(fn):
                continue
            try:
                if inspect.signature(fn).parameters:
                    skip += 1
                    continue
            except Exception:
                skip += 1
                continue
            try:
                fn()
                ok += 1
                if not quiet:
                    print("PASS %s.%s" % (f.stem, n))
            except Exception as e:
                fail += 1
                fails.append((f.stem, n, "%s: %s" % (type(e).__name__, e)))
                print("FAIL %s.%s: %s: %s" % (f.stem, n, type(e).__name__, e))
                if not quiet:
                    traceback.print_exc()
    print("TOTAL ok=%d fail=%d skip(fixture)=%d skip(env)=%d"
          % (ok, fail, skip, skip_env))
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
