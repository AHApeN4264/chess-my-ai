"""Unified error reporting (§88-89).

Every critical failure is reported with the same structure::

    component / model / operation / timestamp / exception / traceback / status

Silent ``except: pass`` is only acceptable for provably benign probes
(attribute checks, optional wiring, deadline attaches). Anything that can
change a decision (ordering, search, verification, downloads) must call
:func:`report` so nothing fails quietly.
"""

from __future__ import annotations

import time
import traceback


def report(component: str, operation: str, exc: BaseException,
           model: str = "", action: str = "continue",
           status: str = "error", log=print) -> dict:
    """Log one structured error and return it as a dict."""
    try:
        tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
        tb_tail = "".join(tb[-3:])
    except Exception:
        tb_tail = ""
    rec = {
        "component": component,
        "model": model or "",
        "operation": operation,
        "timestamp": time.time(),
        "exception": f"{type(exc).__name__}: {exc}",
        "traceback": tb_tail,
        "status": status,
        "action": action,
    }
    try:
        log(f"[ERROR] component={component} model={rec['model']} "
            f"operation={operation} exception={rec['exception']} "
            f"action={action}")
    except Exception:
        pass
    return rec
