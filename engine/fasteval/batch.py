"""Batched neural inference with VRAM-safe adaptive batching.

One engine holds up to two models (A/B sides). All forwards run under
torch.inference_mode() with AMP autocast on CUDA, pinned-memory staging and
a single H2D copy per batch. No per-game Python engine instances.
"""
import hashlib
import os

import torch

from model.features import FEATURE_DIM


def _supports_bf16(device):
    if device != "cuda" or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability()
        return major >= 8
    except Exception:
        return False


class LoadedModel:
    def __init__(self, net, path, params, model_hash):
        self.net = net
        self.path = path
        self.params = params
        self.hash = model_hash


def load_net(model_path, device):
    """Load any project checkpoint onto device, eval mode. Returns LoadedModel."""
    from model.network import (
        build_model,
        build_strong_3m_model,
        build_strong_5m_model,
        build_master_model,
    )
    from config import resolve_model_dims

    h = hashlib.sha256()
    with open(model_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    meta = ckpt if isinstance(ckpt, dict) else {}
    fd = int(meta.get("feature_dim", 909))
    h1 = int(meta.get("hidden1", 0) or 0)
    h2 = int(meta.get("hidden2", 0) or 0)
    pd = int(meta.get("policy_dim", 64) or 64)
    if not h1:
        # infer hidden size from weight matrices
        w = state.get("input_layer.weight")
        h1 = int(w.shape[0]) if w is not None else 1700
        w2 = state.get("hidden_layer.weight")
        h2 = int(w2.shape[0]) if w2 is not None else 460
    keys = set(state.keys())
    # pick architecture by residual depth encoded in the checkpoint
    if "residual_layer4.weight" in keys:
        net = build_master_model(feature_dim=fd, hidden1=h1, hidden2=h2,
                                 policy_dim=pd, device="cpu")
    elif "residual_layer2.weight" in keys:
        net = build_strong_3m_model(feature_dim=fd, hidden1=h1, hidden2=h2,
                                    policy_dim=pd, device="cpu")
    elif h1 >= 3000:
        net = build_strong_5m_model(feature_dim=fd, hidden1=h1, hidden2=h2,
                                    policy_dim=pd, device="cpu")
    elif h1 >= 1000:
        net = build_strong_3m_model(feature_dim=fd, hidden1=h1, hidden2=h2,
                                    policy_dim=pd, device="cpu")
    else:
        net = build_model(feature_dim=fd, hidden1=h1, hidden2=h2,
                          policy_dim=pd, device="cpu")
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"Checkpoint {model_path} missing keys: "
                           f"{list(missing)[:5]} (arch mismatch)")
    net.eval()
    net.to(device)
    params = sum(p.numel() for p in net.parameters())
    return LoadedModel(net, os.path.abspath(model_path), params, digest)


class BatchInferenceEngine:
    """Batched value+policy inference for up to 2 models."""

    def __init__(self, device=None, amp=True, vram_headroom_gb=1.0):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.use_amp = bool(amp) and device == "cuda"
        self.amp_dtype = torch.bfloat16 if _supports_bf16(device) else torch.float16
        self.vram_headroom = float(vram_headroom_gb) * (1024 ** 3)
        self.models = {}  # key -> LoadedModel
        self._pin = None
        self.inferences = 0
        self.positions = 0

    def add_model(self, key, model_path):
        self.models[key] = load_net(model_path, self.device)
        if self.use_amp:
            self._verify_amp(key)
        return self.models[key]

    def _verify_amp(self, key, tol=0.05):
        """AMP self-check: bf16/fp16 must match fp32 within tolerance,
        else silently wrong values (e.g. zeros) would poison every game."""
        import numpy as np
        rng = np.random.RandomState(1234)
        x = (rng.randn(32, FEATURE_DIM).astype(np.float32) * 0.35)
        net = self.models[key].net
        ref = self.infer(x, key, dtype=torch.float32)[0]
        test = self.infer(x, key)[0]
        diff = float(np.abs(ref - test).max())
        if not np.all(np.isfinite(test)) or diff > tol:
            print(f"[fasteval] AMP {self.amp_dtype} FAILED verification "
                  f"(maxdiff={diff:.3f}) -> using fp32", flush=True)
            self.use_amp = False
        else:
            print(f"[fasteval] AMP {self.amp_dtype} verified "
                  f"(maxdiff={diff:.4f})", flush=True)

    # -- VRAM guard (§34) --
    def vram_info(self):
        if self.device != "cuda" or not torch.cuda.is_available():
            return {"used_gb": 0.0, "total_gb": 0.0, "free_gb": 0.0}
        free, total = torch.cuda.mem_get_info()
        used = total - free
        return {"used_gb": used / 2**30, "total_gb": total / 2**30,
                "free_gb": free / 2**30}

    def max_safe_batch(self, per_pos_bytes=64 * 1024, hard_cap=4096):
        """Upper bound on batch from free VRAM (conservative per-pos budget)."""
        if self.device != "cuda" or not torch.cuda.is_available():
            return min(hard_cap, 1024)
        info = self.vram_info()
        free_b = max(0, info["free_gb"] * 2**30 - self.vram_headroom)
        return int(max(64, min(hard_cap, free_b // per_pos_bytes)))

    def _stage(self, feats, dtype):
        """Single H2D copy via pinned staging buffer (CUDA) or plain (CPU)."""
        n = feats.shape[0]
        t = torch.from_numpy(feats)
        if self.device == "cuda" and torch.cuda.is_available():
            if (self._pin is None or self._pin.shape[0] < n
                    or self._pin.dtype != dtype):
                try:
                    self._pin = torch.empty((max(n, 1024), FEATURE_DIM),
                                            dtype=dtype, pin_memory=True)
                except Exception:
                    self._pin = None
            if self._pin is not None:
                self._pin[:n].copy_(t)
                return self._pin[:n].to(self.device, non_blocking=True)
        return t.to(self.device)

    @torch.inference_mode()
    def infer(self, feats, model_key, dtype=None):
        """feats: np float32 [N, F]. Returns (values np, from np, to np)."""
        import numpy as np

        net = self.models[model_key].net
        n = int(feats.shape[0])
        if n == 0:
            z = np.zeros((0,), dtype=np.float32)
            return z, np.zeros((0, 64), np.float32), np.zeros((0, 64), np.float32)
        use_dtype = dtype or (self.amp_dtype if self.use_amp else torch.float32)
        x = self._stage(feats.astype(np.float32, copy=False), torch.float32)
        if self.use_amp:
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                value, pf, pt = net(x, return_policy=True)
        else:
            value, pf, pt = net(x, return_policy=True)
        v = value.detach().to("cpu", non_blocking=True).float().numpy()
        f = pf.detach().to("cpu", non_blocking=True).float().numpy()
        t = pt.detach().to("cpu", non_blocking=True).float().numpy()
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.inferences += 1
        self.positions += n
        return v, f, t

    def autotune_batch(self, feat_dim=FEATURE_DIM, candidates=(64, 128, 256, 512, 1024, 2048),
                       iters=3, warmup=1):
        """Pick best positions/sec batch under VRAM cap. Returns (best, table)."""
        import numpy as np
        import time

        cap = self.max_safe_batch()
        cands = [c for c in candidates if c <= cap] or [min(candidates)]
        key = next(iter(self.models))
        table = {}
        # representative input
        for b in cands:
            x = np.random.randn(b, feat_dim).astype(np.float32) * 0.2
            for _ in range(warmup):
                self.infer(x, key)
            t0 = time.perf_counter()
            for _ in range(iters):
                self.infer(x, key)
            dt = (time.perf_counter() - t0) / max(1, iters)
            table[b] = (b / max(dt, 1e-9), dt)
        best = max(table, key=lambda b: table[b][0])
        return best, {b: {"pos_per_sec": round(v[0], 1), "latency_s": round(v[1], 4)}
                     for b, v in table.items()}
