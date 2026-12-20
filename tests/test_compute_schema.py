"""Compute schema tests (§67-68): FLOP units formatting + stored-total
consistency (total == per-sample * processed, per-sample == 3 * forward).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def format_flops(n) -> str:
    """Auto units: MFLOP/GFLOP/TFLOP/PFLOP (§67)."""
    try:
        n = float(n)
    except Exception:
        return "UNKNOWN"
    for unit, scale in (("PFLOP", 1e15), ("TFLOP", 1e12), ("GFLOP", 1e9),
                        ("MFLOP", 1e6), ("KFLOP", 1e3)):
        if n >= scale:
            return f"{n / scale:.2f} {unit}"
    return f"{n:.0f} FLOP"


def test_format_flops_units():
    assert format_flops(28_204_434_921_600) == "28.20 TFLOP", \
        format_flops(28_204_434_921_600)
    assert format_flops(99_664_632) == "99.66 MFLOP"
    assert format_flops(None) == "UNKNOWN"


def test_training_flops_consistency():
    from training import model_metrics as M
    store = M.get_all().get("models", {})
    checked = 0
    for key, r in store.items():
        ff = r.get("estimated_flops_per_forward")
        ps = r.get("estimated_flops_per_training_sample")
        tot = r.get("estimated_total_training_flops")
        proc = r.get("processed_positions")
        if ff is None or proc is None:
            continue
        assert ps == int(ff) * 3, (key, ps, ff)
        assert tot == int(ps) * int(proc), (key, tot, ps, proc)
        checked += 1
    assert checked >= 4, f"expected >=4 trained models, got {checked}"
