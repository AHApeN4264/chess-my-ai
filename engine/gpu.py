"""GPU fast-path probe: measures each optimization SEPARATELY on the real
hardware and reports latency/throughput. Nothing is auto-enabled: an option
ships only if the benchmark shows better-or-equal p95 latency with matching
outputs (reference PyTorch comparison included).

On a CPU-only box this reports CPU numbers + cuda_available=false —
never invented RTX figures.
"""

from __future__ import annotations

import time


def probe() -> dict:
    out: dict = {"cuda_available": False, "device": "cpu"}
    try:
        import torch
        out["torch_version"] = torch.__version__
        out["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            out["device"] = "cuda"
            try:
                out["device_name"] = torch.cuda.get_device_name(0)
            except Exception:
                pass
            try:
                out["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            except Exception:
                out["bf16_supported"] = False
    except Exception as exc:
        out["error"] = str(exc)
    return out


def benchmark_nn_forward(model, feature_dim: int = 909, batch: int = 64,
                         iters: int = 20, device: str = "cpu",
                         dtype=None) -> dict:
    """Latency/throughput of model forward. Compares outputs vs fp32 CPU
    reference when dtype/device differ (max abs diff reported)."""
    import torch
    dev = torch.device(device)
    m = model.to(dev)
    m.eval()
    x = torch.randn(batch, feature_dim)
    ref = None
    if str(device) != "cpu" or dtype is not None:
        try:
            with torch.no_grad():
                ref = model.to("cpu").float()(
                    x).detach().float().flatten()
        except Exception:
            ref = None
    kw = {}
    if dtype is not None:
        kw["dtype"] = dtype
    lat = []
    with torch.no_grad():
        for _ in range(3):
            try:
                m(x.to(dev))
            except Exception:
                pass
        if str(device).startswith("cuda"):
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        for _ in range(max(1, int(iters))):
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    y = m(x.to(dev, **kw) if kw else x.to(dev))
            except Exception as exc:
                return {"error": str(exc), "device": str(device)}
            if str(device).startswith("cuda"):
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
            lat.append((time.perf_counter() - t0) * 1000.0)
    lat.sort()
    p50 = lat[len(lat) // 2]
    p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))]
    maxdiff = None
    if ref is not None:
        try:
            with torch.no_grad():
                yf = m(x.to(dev)).detach().cpu().float().flatten()
            import torch as _t
            maxdiff = float((yf - ref).abs().max())
        except Exception:
            pass
    return {"device": str(device), "batch": batch,
            "p50_ms": round(p50, 3), "p95_ms": round(p95, 3),
            "pos_per_sec": round(batch / (p50 / 1000.0), 1) if p50 else 0,
            "max_abs_diff_vs_fp32_cpu": maxdiff}
