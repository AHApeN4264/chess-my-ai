import os
import math
from collections import deque
import torch
import chess
import numpy as np
from model.features import PIECE_TO_INDEX

CP_SCALE = 600
WHITE_PIECES = tuple((pt, col, p_idx * 64) for (pt, col), p_idx in PIECE_TO_INDEX.items())

try:
    from numba import njit

    @njit(fastmath=True, nogil=True, cache=True)
    def _forward_current(active_indices, w1_t, b1, w2, b2, wr, br, w3, b3, wa, ba, wah, bah):
        h1 = b1.copy()
        for k in range(len(active_indices)):
            row = w1_t[active_indices[k]]
            for j in range(len(h1)):
                h1[j] += row[j]
        for j in range(len(h1)):
            if h1[j] < 0.0:
                h1[j] = 0.0
            elif h1[j] > 1.0:
                h1[j] = 1.0
        h2 = b2.copy()
        for i in range(len(h2)):
            v = b2[i]
            for j in range(len(h1)):
                v += w2[i, j] * h1[j]
            h2[i] = min(1.0, max(0.0, v))
        r = br.copy()
        for i in range(len(r)):
            v = br[i]
            for j in range(len(h2)):
                v += wr[i, j] * h2[j]
            r[i] = min(1.0, max(0.0, v))
        h = np.empty(len(h2), dtype=np.float32)
        for i in range(len(h2)):
            h[i] = min(1.0, max(0.0, h2[i] + r[i]))
        out = b3[0]
        for i in range(len(h)):
            out += w3[0, i] * h[i]
        aux_hidden = np.empty(len(ba), dtype=np.float32)
        for i in range(len(ba)):
            v = ba[i]
            for j in range(len(h)):
                v += wa[i, j] * h[j]
            aux_hidden[i] = min(1.0, max(0.0, v))
        aux = np.empty(len(bah), dtype=np.float32)
        for i in range(len(bah)):
            v = bah[i]
            for j in range(len(aux_hidden)):
                v += wah[i, j] * aux_hidden[j]
            aux[i] = v
        value = out + 0.08 * np.tanh(aux[3]) + 0.05 * np.tanh(aux[4]) + 0.06 * np.tanh(aux[5])
        return int(np.tanh(value) * 600.0)

    @njit(fastmath=True, nogil=True, cache=True)
    def _forward_strong5(active_indices, w1_t, b1, w2, b2, wr, br, w3, b3):
        h1 = b1.copy()
        for k in range(len(active_indices)):
            row = w1_t[active_indices[k]]
            for j in range(len(h1)):
                h1[j] += row[j]
        for j in range(len(h1)):
            if h1[j] < 0.0:
                h1[j] = 0.0
            elif h1[j] > 1.0:
                h1[j] = 1.0
        h2 = b2.copy()
        for i in range(len(h2)):
            v = b2[i]
            for j in range(len(h1)):
                v += w2[i, j] * h1[j]
            h2[i] = min(1.0, max(0.0, v))
        r = br.copy()
        for i in range(len(r)):
            v = br[i]
            for j in range(len(h2)):
                v += wr[i, j] * h2[j]
            r[i] = min(1.0, max(0.0, v))
        h = np.empty(len(h2), dtype=np.float32)
        for i in range(len(h2)):
            h[i] = min(1.0, max(0.0, h2[i] + r[i]))
        out = b3[0]
        for i in range(len(h)):
            out += w3[0, i] * h[i]
        return int(np.tanh(out) * 600.0)


    @njit(fastmath=True, nogil=True, cache=True)
    def _forward_master4(active_indices, w1_t, b1, w2, b2, wr1, br1, wr2, br2, wr3, br3, wr4, br4, w3, b3, wa, ba, wah, bah):
        h1 = b1.copy()
        for k in range(len(active_indices)):
            row = w1_t[active_indices[k]]
            for j in range(len(h1)):
                h1[j] += row[j]
        for j in range(len(h1)):
            if h1[j] < 0.0:
                h1[j] = 0.0
            elif h1[j] > 1.0:
                h1[j] = 1.0
        h = b2.copy()
        for i in range(len(h)):
            v = b2[i]
            for j in range(len(h1)):
                v += w2[i, j] * h1[j]
            h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        for wr, br in ((wr1, br1), (wr2, br2), (wr3, br3), (wr4, br4)):
            r = br.copy()
            for i in range(len(r)):
                v = br[i]
                for j in range(len(h)):
                    v += wr[i, j] * h[j]
                r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
            for i in range(len(h)):
                v = h[i] + r[i]
                h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        out = b3[0]
        for i in range(len(h)):
            out += w3[0, i] * h[i]
        aux_hidden = np.empty(len(ba), dtype=np.float32)
        for i in range(len(ba)):
            v = ba[i]
            for j in range(len(h)):
                v += wa[i, j] * h[j]
            aux_hidden[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        aux = np.empty(len(bah), dtype=np.float32)
        for i in range(len(bah)):
            v = bah[i]
            for j in range(len(aux_hidden)):
                v += wah[i, j] * aux_hidden[j]
            aux[i] = v
        value = out + 0.08 * np.tanh(aux[3]) + 0.05 * np.tanh(aux[4]) + 0.06 * np.tanh(aux[5])
        return int(np.tanh(value) * 600.0)

    @njit(fastmath=True, nogil=True, cache=True)
    def _forward_strong3(active_indices, w1_t, b1, w2, b2, wr1, br1, wr2, br2, wr3, br3, w3, b3):
        h1 = b1.copy()
        for k in range(len(active_indices)):
            row = w1_t[active_indices[k]]
            for j in range(len(h1)):
                h1[j] += row[j]
        for j in range(len(h1)):
            if h1[j] < 0.0:
                h1[j] = 0.0
            elif h1[j] > 1.0:
                h1[j] = 1.0
        h = b2.copy()
        for i in range(len(h)):
            v = b2[i]
            for j in range(len(h1)):
                v += w2[i, j] * h1[j]
            h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        r = br1.copy()
        for i in range(len(r)):
            v = br1[i]
            for j in range(len(h)):
                v += wr1[i, j] * h[j]
            r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        for i in range(len(h)):
            v = h[i] + r[i]
            h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        r = br2.copy()
        for i in range(len(r)):
            v = br2[i]
            for j in range(len(h)):
                v += wr2[i, j] * h[j]
            r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        for i in range(len(h)):
            v = h[i] + r[i]
            h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        r = br3.copy()
        for i in range(len(r)):
            v = br3[i]
            for j in range(len(h)):
                v += wr3[i, j] * h[j]
            r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        for i in range(len(h)):
            v = h[i] + r[i]
            h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        out = b3[0]
        for i in range(len(h)):
            out += w3[0, i] * h[i]
        return int(np.tanh(out) * 600.0)

    @njit(fastmath=True, nogil=True, cache=True)
    def _forward_deep4(active_indices, w1_t, b1, w2, b2, wr1, br1, wr2,
                       br2, wr3, br3, wr4, br4, w3, b3):
        # V11 candidate-B kernel: strong3 topology + 4th residual block.
        # Same clipped-ReLU semantics; shapes are parametric.
        h1 = b1.copy()
        for k in range(len(active_indices)):
            row = w1_t[active_indices[k]]
            for j in range(len(h1)):
                h1[j] += row[j]
        for j in range(len(h1)):
            if h1[j] < 0.0:
                h1[j] = 0.0
            elif h1[j] > 1.0:
                h1[j] = 1.0
        h = b2.copy()
        for i in range(len(h)):
            v = b2[i]
            for j in range(len(h1)):
                v += w2[i, j] * h1[j]
            h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        r = br1.copy()
        for i in range(len(r)):
            v = br1[i]
            for j in range(len(h)):
                v += wr1[i, j] * h[j]
            r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        for i in range(len(h)):
            v = h[i] + r[i]
            h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        r = br2.copy()
        for i in range(len(r)):
            v = br2[i]
            for j in range(len(h)):
                v += wr2[i, j] * h[j]
            r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        for i in range(len(h)):
            v = h[i] + r[i]
            h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        r = br3.copy()
        for i in range(len(r)):
            v = br3[i]
            for j in range(len(h)):
                v += wr3[i, j] * h[j]
            r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        for i in range(len(h)):
            v = h[i] + r[i]
            h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        r = br4.copy()
        for i in range(len(r)):
            v = br4[i]
            for j in range(len(h)):
                v += wr4[i, j] * h[j]
            r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        for i in range(len(h)):
            v = h[i] + r[i]
            h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
        out = b3[0]
        for i in range(len(h)):
            out += w3[0, i] * h[i]
        return int(np.tanh(out) * 600.0)

    @njit(fastmath=True, nogil=True, cache=True)
    def _forward_legacy_bn(active_indices, w1_t, b1, bn1_w, bn1_b, bn1_mean, bn1_var, w2, b2, bn2_w, bn2_b, bn2_mean, bn2_var, w3, b3):
        h1 = b1.copy()
        for k in range(len(active_indices)):
            row = w1_t[active_indices[k]]
            for j in range(len(h1)):
                h1[j] += row[j]
        for j in range(len(h1)):
            h1[j] = (h1[j] - bn1_mean[j]) / np.sqrt(bn1_var[j] + 1e-5) * bn1_w[j] + bn1_b[j]
            if h1[j] < 0.0:
                h1[j] = 0.0
            elif h1[j] > 1.0:
                h1[j] = 1.0
        h2 = b2.copy()
        for i in range(len(h2)):
            v = b2[i]
            for j in range(len(h1)):
                v += w2[i, j] * h1[j]
            h2[i] = (v - bn2_mean[i]) / np.sqrt(bn2_var[i] + 1e-5) * bn2_w[i] + bn2_b[i]
            if h2[i] < 0.0:
                h2[i] = 0.0
            elif h2[i] > 1.0:
                h2[i] = 1.0
        out = b3[0]
        for i in range(len(h2)):
            out += w3[0, i] * h2[i]
        return int(np.tanh(out) * 600.0)

    # P0-4: parallel batched kernel (V8 kind). prange over positions —
    # every core evaluates independent leaves; weights are read-only.
    # Falls back gracefully when parallel jit is unavailable.
    try:
        from numba import prange as _prange

        @njit(fastmath=True, nogil=True, parallel=True, cache=True)
        def _forward_strong3_batch(idx, lengths, w1_t, b1, w2, b2, wr1,
                                   br1, wr2, br2, wr3, br3, w3, b3, out):
            n = idx.shape[0]
            for p in _prange(n):
                h1 = b1.copy()
                for k in range(lengths[p]):
                    row = w1_t[idx[p, k]]
                    for j in range(h1.shape[0]):
                        h1[j] += row[j]
                for j in range(h1.shape[0]):
                    if h1[j] < 0.0:
                        h1[j] = 0.0
                    elif h1[j] > 1.0:
                        h1[j] = 1.0
                h = b2.copy()
                for i in range(h.shape[0]):
                    v = b2[i]
                    for j in range(h1.shape[0]):
                        v += w2[i, j] * h1[j]
                    h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                r = br1.copy()
                for i in range(r.shape[0]):
                    v = br1[i]
                    for j in range(h.shape[0]):
                        v += wr1[i, j] * h[j]
                    r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                for i in range(h.shape[0]):
                    v = h[i] + r[i]
                    h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                r = br2.copy()
                for i in range(r.shape[0]):
                    v = br2[i]
                    for j in range(h.shape[0]):
                        v += wr2[i, j] * h[j]
                    r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                for i in range(h.shape[0]):
                    v = h[i] + r[i]
                    h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                r = br3.copy()
                for i in range(r.shape[0]):
                    v = br3[i]
                    for j in range(h.shape[0]):
                        v += wr3[i, j] * h[j]
                    r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                for i in range(h.shape[0]):
                    v = h[i] + r[i]
                    h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                o = b3[0]
                for i in range(h.shape[0]):
                    o += w3[0, i] * h[i]
                out[p] = np.tanh(o) * 600.0

        @njit(fastmath=True, nogil=True, parallel=True, cache=True)
        def _forward_deep4_batch(idx, lengths, w1_t, b1, w2, b2, wr1,
                                 br1, wr2, br2, wr3, br3, wr4, br4,
                                 w3, b3, out):
            n = idx.shape[0]
            for p in _prange(n):
                h1 = b1.copy()
                for k in range(lengths[p]):
                    row = w1_t[idx[p, k]]
                    for j in range(h1.shape[0]):
                        h1[j] += row[j]
                for j in range(h1.shape[0]):
                    if h1[j] < 0.0:
                        h1[j] = 0.0
                    elif h1[j] > 1.0:
                        h1[j] = 1.0
                h = b2.copy()
                for i in range(h.shape[0]):
                    v = b2[i]
                    for j in range(h1.shape[0]):
                        v += w2[i, j] * h1[j]
                    h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                r = br1.copy()
                for i in range(r.shape[0]):
                    v = br1[i]
                    for j in range(h.shape[0]):
                        v += wr1[i, j] * h[j]
                    r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                for i in range(h.shape[0]):
                    v = h[i] + r[i]
                    h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                r = br2.copy()
                for i in range(r.shape[0]):
                    v = br2[i]
                    for j in range(h.shape[0]):
                        v += wr2[i, j] * h[j]
                    r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                for i in range(h.shape[0]):
                    v = h[i] + r[i]
                    h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                r = br3.copy()
                for i in range(r.shape[0]):
                    v = br3[i]
                    for j in range(h.shape[0]):
                        v += wr3[i, j] * h[j]
                    r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                for i in range(h.shape[0]):
                    v = h[i] + r[i]
                    h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                r = br4.copy()
                for i in range(r.shape[0]):
                    v = br4[i]
                    for j in range(h.shape[0]):
                        v += wr4[i, j] * h[j]
                    r[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                for i in range(h.shape[0]):
                    v = h[i] + r[i]
                    h[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)
                o = b3[0]
                for i in range(h.shape[0]):
                    o += w3[0, i] * h[i]
                out[p] = np.tanh(o) * 600.0

        HAS_BATCH_KERNEL = True
        HAS_DEEP4_KERNEL = True
    except Exception:
        _forward_strong3_batch = None
        _forward_deep4_batch = None
        HAS_BATCH_KERNEL = False
        HAS_DEEP4_KERNEL = False

    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False
    HAS_BATCH_KERNEL = False
    HAS_DEEP4_KERNEL = False
    _forward_current = None
    _forward_strong5 = None
    _forward_legacy_bn = None
    _forward_strong3 = None
    _forward_deep4 = None
    _forward_master4 = None
    _forward_strong3_batch = None
    _forward_deep4_batch = None


class FastNNUEEvaluator:
    def __init__(self, model_or_path, device="cpu"):
        self.device = device
        self._cuda_requested = False
        self._cuda_device = None
        self._cuda_tensors = None
        self.actual_device = "cpu"
        self.kind = "current"
        self._nn_batch_kernel_cost_samples = deque(maxlen=16)
        self._nn_batch_kernel_calls = 0
        self._nn_batch_kernel_positions = 0
        self._nn_batch_kernel_ms = 0.0
        self._nn_batch_fallback_positions = 0
        self.legacy = False
        self.feature_dim = 909
        if isinstance(model_or_path, (str, os.PathLike)):
            model_or_path = os.fspath(model_or_path)
            import time as _t
            _lt0 = _t.perf_counter()
            # mmap=True: lazy deserialize (~2ms vs ~200ms); tensors are
            # copied to numpy below anyway, so this is strictly faster.
            ckpt = torch.load(model_or_path, map_location="cpu",
                              weights_only=False, mmap=True)
            try:
                print(f"[MODEL_LOAD] {os.path.basename(model_or_path)} "
                      f"torch_load={( _t.perf_counter() - _lt0) * 1000:.0f}ms "
                      f"caller=FastNNUEEvaluator", flush=True)
            except Exception:
                pass
            state_dict = ckpt.get("model_state_dict", ckpt)
            meta_name = str(ckpt.get("name", "")).lower()
            # §18 checkpoint coordinate metadata (routing reads this).
            try:
                from engine.policy_mapper import (
                    convention_for_checkpoint,
                    feature_convention_for_checkpoint,
                    value_pov_for_checkpoint)
                self.policy_convention = convention_for_checkpoint(ckpt)
                self.feature_convention = feature_convention_for_checkpoint(ckpt)
                self.value_pov = value_pov_for_checkpoint(ckpt)
            except Exception:
                self.policy_convention = "legacy_raw_policy"
                self.feature_convention = "stm_mirrored_v1"
                self.value_pov = "stm"
        else:
            state_dict = model_or_path.state_dict()
            meta_name = model_or_path.__class__.__name__.lower()
            self.policy_convention = "legacy_raw_policy"
            self.feature_convention = "stm_mirrored_v1"
            self.value_pov = "stm"
        self.feature_dim = int(getattr(model_or_path, "feature_dim", 909)) if not isinstance(model_or_path, (str, os.PathLike)) else int(state_dict["input_layer.weight"].shape[1])

        self.w1 = np.ascontiguousarray(state_dict["input_layer.weight"].float().numpy(), dtype=np.float32)
        self.w1_t = np.ascontiguousarray(self.w1.T, dtype=np.float32)
        self.b1 = np.ascontiguousarray(state_dict["input_layer.bias"].float().numpy(), dtype=np.float32)
        self.w2 = np.ascontiguousarray(state_dict["hidden_layer.weight"].float().numpy(), dtype=np.float32)
        self.b2 = np.ascontiguousarray(state_dict["hidden_layer.bias"].float().numpy(), dtype=np.float32)
        self.w3 = np.ascontiguousarray(state_dict["output_layer.weight"].float().numpy(), dtype=np.float32)
        self.b3 = np.ascontiguousarray(state_dict["output_layer.bias"].float().numpy(), dtype=np.float32)

        if "residual_layer4.weight" in state_dict and "aux_layer.weight" in state_dict:
            self.kind = "master4"
            self.wr = np.ascontiguousarray(state_dict["residual_layer.weight"].float().numpy(), dtype=np.float32)
            self.br = np.ascontiguousarray(state_dict["residual_layer.bias"].float().numpy(), dtype=np.float32)
            self.wr2 = np.ascontiguousarray(state_dict["residual_layer2.weight"].float().numpy(), dtype=np.float32)
            self.br2 = np.ascontiguousarray(state_dict["residual_layer2.bias"].float().numpy(), dtype=np.float32)
            self.wr3 = np.ascontiguousarray(state_dict["residual_layer3.weight"].float().numpy(), dtype=np.float32)
            self.br3 = np.ascontiguousarray(state_dict["residual_layer3.bias"].float().numpy(), dtype=np.float32)
            self.wr4 = np.ascontiguousarray(state_dict["residual_layer4.weight"].float().numpy(), dtype=np.float32)
            self.br4 = np.ascontiguousarray(state_dict["residual_layer4.bias"].float().numpy(), dtype=np.float32)
            self.wa = np.ascontiguousarray(state_dict["aux_layer.weight"].float().numpy(), dtype=np.float32)
            self.ba = np.ascontiguousarray(state_dict["aux_layer.bias"].float().numpy(), dtype=np.float32)
            self.wah = np.ascontiguousarray(state_dict["aux_head.weight"].float().numpy(), dtype=np.float32)
            self.bah = np.ascontiguousarray(state_dict["aux_head.bias"].float().numpy(), dtype=np.float32)
            self.wp = np.ascontiguousarray(state_dict["policy_layer.weight"].float().numpy(), dtype=np.float32)
            self.bp = np.ascontiguousarray(state_dict["policy_layer.bias"].float().numpy(), dtype=np.float32)
            self.wpf = np.ascontiguousarray(state_dict["policy_from.weight"].float().numpy(), dtype=np.float32)
            self.bpf = np.ascontiguousarray(state_dict["policy_from.bias"].float().numpy(), dtype=np.float32)
            self.wpt = np.ascontiguousarray(state_dict["policy_to.weight"].float().numpy(), dtype=np.float32)
            self.bpt = np.ascontiguousarray(state_dict["policy_to.bias"].float().numpy(), dtype=np.float32)
            self.legacy = False
        elif "residual_layer4.weight" in state_dict and "aux_layer.weight" not in state_dict:
            # V11 candidate-B kind: 4 residual blocks, no aux head.
            # Must precede the strong3 branch (a deep4 checkpoint also
            # carries residual_layer{,2,3} + policy keys).
            self.kind = "deep4"
            self.wr = np.ascontiguousarray(state_dict["residual_layer.weight"].float().numpy(), dtype=np.float32)
            self.br = np.ascontiguousarray(state_dict["residual_layer.bias"].float().numpy(), dtype=np.float32)
            self.wr2 = np.ascontiguousarray(state_dict["residual_layer2.weight"].float().numpy(), dtype=np.float32)
            self.br2 = np.ascontiguousarray(state_dict["residual_layer2.bias"].float().numpy(), dtype=np.float32)
            self.wr3 = np.ascontiguousarray(state_dict["residual_layer3.weight"].float().numpy(), dtype=np.float32)
            self.br3 = np.ascontiguousarray(state_dict["residual_layer3.bias"].float().numpy(), dtype=np.float32)
            self.wr4 = np.ascontiguousarray(state_dict["residual_layer4.weight"].float().numpy(), dtype=np.float32)
            self.br4 = np.ascontiguousarray(state_dict["residual_layer4.bias"].float().numpy(), dtype=np.float32)
            self.wp = np.ascontiguousarray(state_dict["policy_layer.weight"].float().numpy(), dtype=np.float32)
            self.bp = np.ascontiguousarray(state_dict["policy_layer.bias"].float().numpy(), dtype=np.float32)
            self.wpf = np.ascontiguousarray(state_dict["policy_from.weight"].float().numpy(), dtype=np.float32)
            self.bpf = np.ascontiguousarray(state_dict["policy_from.bias"].float().numpy(), dtype=np.float32)
            self.wpt = np.ascontiguousarray(state_dict["policy_to.weight"].float().numpy(), dtype=np.float32)
            self.bpt = np.ascontiguousarray(state_dict["policy_to.bias"].float().numpy(), dtype=np.float32)
            self.legacy = False
        elif "residual_layer3.weight" in state_dict and "residual_layer2.weight" in state_dict and "policy_layer.weight" in state_dict:
            self.kind = "strong3"
            self.wr = np.ascontiguousarray(state_dict["residual_layer.weight"].float().numpy(), dtype=np.float32)
            self.br = np.ascontiguousarray(state_dict["residual_layer.bias"].float().numpy(), dtype=np.float32)
            self.wr2 = np.ascontiguousarray(state_dict["residual_layer2.weight"].float().numpy(), dtype=np.float32)
            self.br2 = np.ascontiguousarray(state_dict["residual_layer2.bias"].float().numpy(), dtype=np.float32)
            self.wr3 = np.ascontiguousarray(state_dict["residual_layer3.weight"].float().numpy(), dtype=np.float32)
            self.br3 = np.ascontiguousarray(state_dict["residual_layer3.bias"].float().numpy(), dtype=np.float32)
            self.wp = np.ascontiguousarray(state_dict["policy_layer.weight"].float().numpy(), dtype=np.float32)
            self.bp = np.ascontiguousarray(state_dict["policy_layer.bias"].float().numpy(), dtype=np.float32)
            self.wpf = np.ascontiguousarray(state_dict["policy_from.weight"].float().numpy(), dtype=np.float32)
            self.bpf = np.ascontiguousarray(state_dict["policy_from.bias"].float().numpy(), dtype=np.float32)
            self.wpt = np.ascontiguousarray(state_dict["policy_to.weight"].float().numpy(), dtype=np.float32)
            self.bpt = np.ascontiguousarray(state_dict["policy_to.bias"].float().numpy(), dtype=np.float32)
            self.legacy = False
        elif "bn1.weight" in state_dict and "bn2.weight" in state_dict:
            self.kind = "legacy_bn"
            self.bn1_w = np.ascontiguousarray(state_dict["bn1.weight"].float().numpy(), dtype=np.float32)
            self.bn1_b = np.ascontiguousarray(state_dict["bn1.bias"].float().numpy(), dtype=np.float32)
            self.bn1_mean = np.ascontiguousarray(state_dict["bn1.running_mean"].float().numpy(), dtype=np.float32)
            self.bn1_var = np.ascontiguousarray(state_dict["bn1.running_var"].float().numpy(), dtype=np.float32)
            self.bn2_w = np.ascontiguousarray(state_dict["bn2.weight"].float().numpy(), dtype=np.float32)
            self.bn2_b = np.ascontiguousarray(state_dict["bn2.bias"].float().numpy(), dtype=np.float32)
            self.bn2_mean = np.ascontiguousarray(state_dict["bn2.running_mean"].float().numpy(), dtype=np.float32)
            self.bn2_var = np.ascontiguousarray(state_dict["bn2.running_var"].float().numpy(), dtype=np.float32)
            self.legacy = True
        elif "residual_layer.weight" in state_dict:
            self.kind = "current"
            self.wr = np.ascontiguousarray(state_dict["residual_layer.weight"].float().numpy(), dtype=np.float32)
            self.br = np.ascontiguousarray(state_dict["residual_layer.bias"].float().numpy(), dtype=np.float32)
            if "aux_layer.weight" in state_dict:
                self.wa = np.ascontiguousarray(state_dict["aux_layer.weight"].float().numpy(), dtype=np.float32)
                self.ba = np.ascontiguousarray(state_dict["aux_layer.bias"].float().numpy(), dtype=np.float32)
                self.wah = np.ascontiguousarray(state_dict["aux_head.weight"].float().numpy(), dtype=np.float32)
                self.bah = np.ascontiguousarray(state_dict["aux_head.bias"].float().numpy(), dtype=np.float32)
            else:
                self.kind = "strong5"
                self.wp = np.ascontiguousarray(state_dict["policy_layer.weight"].float().numpy(), dtype=np.float32)
                self.bp = np.ascontiguousarray(state_dict["policy_layer.bias"].float().numpy(), dtype=np.float32)
                self.wpf = np.ascontiguousarray(state_dict["policy_from.weight"].float().numpy(), dtype=np.float32)
                self.bpf = np.ascontiguousarray(state_dict["policy_from.bias"].float().numpy(), dtype=np.float32)
                self.wpt = np.ascontiguousarray(state_dict["policy_to.weight"].float().numpy(), dtype=np.float32)
                self.bpt = np.ascontiguousarray(state_dict["policy_to.bias"].float().numpy(), dtype=np.float32)
            self.legacy = False
        else:
                                                                               
                                                                               
                                                                              
                                                                              
                                  
                                                                       
                                                                               
                                                                              
            self.kind = "plain"
            self.legacy = True

        self._initialize_cuda_backend()
        if HAS_NUMBA and not self._cuda_requested:
            dummy = np.array([0, 1, 2], dtype=np.int32)
            if self.kind == "current":
                _forward_current(dummy, self.w1_t, self.b1, self.w2, self.b2, self.wr, self.br, self.w3, self.b3, self.wa, self.ba, self.wah, self.bah)
            elif self.kind == "strong5":
                _forward_strong5(dummy, self.w1_t, self.b1, self.w2, self.b2, self.wr, self.br, self.w3, self.b3)
            elif self.kind == "strong3":
                _forward_strong3(dummy, self.w1_t, self.b1, self.w2, self.b2, self.wr, self.br, self.wr2, self.br2, self.wr3, self.br3, self.w3, self.b3)
            elif self.kind == "deep4":
                _forward_deep4(dummy, self.w1_t, self.b1, self.w2, self.b2, self.wr, self.br, self.wr2, self.br2, self.wr3, self.br3, self.wr4, self.br4, self.w3, self.b3)
            elif self.kind == "master4":
                _forward_master4(dummy, self.w1_t, self.b1, self.w2, self.b2, self.wr, self.br, self.wr2, self.br2, self.wr3, self.br3, self.wr4, self.br4, self.w3, self.b3, self.wa, self.ba, self.wah, self.bah)
            elif self.kind == "legacy_bn":
                _forward_legacy_bn(dummy, self.w1_t, self.b1, self.bn1_w, self.bn1_b, self.bn1_mean, self.bn1_var, self.w2, self.b2, self.bn2_w, self.bn2_b, self.bn2_mean, self.bn2_var, self.w3, self.b3)
            # P0-4: pre-compile the parallel batch kernel at load so no
            # game-time call ever pays the ~seconds parallel-jit cost.
            if self.kind == "strong3" and HAS_BATCH_KERNEL:
                try:
                    import chess as _ch
                    _wb = _ch.Board()
                    _rows, _li = [], []
                    for _m in list(_wb.legal_moves)[:4]:
                        _wb.push(_m)
                        try:
                            _rows.append(self.extract_active_indices(_wb))
                            _li.append(0)
                        finally:
                            _wb.pop()
                    _lm = max(len(r) for r in _rows)
                    _idx = np.zeros((len(_rows), _lm), dtype=np.int64)
                    _ln = np.zeros(len(_rows), dtype=np.int64)
                    for _r, _row in enumerate(_rows):
                        _idx[_r, :len(_row)] = _row
                        _ln[_r] = len(_row)
                    _vals = np.empty(len(_rows), dtype=np.float32)
                    # Twice: 1st compiles the kernel, 2nd spins up the
                    # prange thread pool — no game-time call pays either.
                    _forward_strong3_batch(_idx, _ln, self.w1_t, self.b1,
                                           self.w2, self.b2, self.wr, self.br,
                                           self.wr2, self.br2, self.wr3,
                                           self.br3, self.w3, self.b3, _vals)
                    _forward_strong3_batch(_idx, _ln, self.w1_t, self.b1,
                                           self.w2, self.b2, self.wr, self.br,
                                           self.wr2, self.br2, self.wr3,
                                           self.br3, self.w3, self.b3, _vals)
                except Exception:
                    pass
            if self.kind == "deep4" and HAS_DEEP4_KERNEL:
                try:
                    import chess as _chd
                    _wbd = _ch.Board()
                    _rowsd, _lid = [], []
                    for _m in list(_wbd.legal_moves)[:4]:
                        _wbd.push(_m)
                        try:
                            _rowsd.append(self.extract_active_indices(_wbd))
                            _lid.append(0)
                        finally:
                            _wbd.pop()
                    _lmd = max(len(r) for r in _rowsd)
                    _idxd = np.zeros((len(_rowsd), _lmd), dtype=np.int64)
                    _lnd = np.zeros(len(_rowsd), dtype=np.int64)
                    for _r, _row in enumerate(_rowsd):
                        _idxd[_r, :len(_row)] = _row
                        _lnd[_r] = len(_row)
                    _valsd = np.empty(len(_rowsd), dtype=np.float32)
                    _forward_deep4_batch(
                        _idxd, _lnd, self.w1_t, self.b1, self.w2, self.b2,
                        self.wr, self.br, self.wr2, self.br2, self.wr3,
                        self.br3, self.wr4, self.br4, self.w3, self.b3,
                        _valsd)
                    _forward_deep4_batch(
                        _idxd, _lnd, self.w1_t, self.b1, self.w2, self.b2,
                        self.wr, self.br, self.wr2, self.br2, self.wr3,
                        self.br3, self.wr4, self.br4, self.w3, self.b3,
                        _valsd)
                except Exception:
                    pass
            # P0-4: absorb the first-call dispatch cost of the batch API
            # itself (loop path) so game-time calls never pay it.
            if self.kind in ("strong3", "deep4") and HAS_NUMBA:
                try:
                    import chess as _ch2
                    _wb2 = _ch2.Board()
                    _bb = []
                    for _m in list(_wb2.legal_moves)[:4]:
                        _wb2.push(_m)
                        try:
                            _bb.append(_wb2.copy(stack=False))
                        finally:
                            _wb2.pop()
                    self.evaluate_batch(_bb)
                except Exception:
                    pass
        # §13 telemetry: cumulative NN compute timers (reset per move).
        self.reset_nn_timers()

    def reset_nn_timers(self):
        self._nn_calls = 0
        self._nn_ms = 0.0
        self._nn_scalar_calls = 0
        self._nn_batch_calls = 0
        self._nn_batch_positions = 0
        self._nn_batch_ms = 0.0
        self._nn_batch_prepare_ms = 0.0
        self._nn_batch_result_ms = 0.0
        self._nn_batch_kernel_calls = 0
        self._nn_batch_kernel_positions = 0
        self._nn_batch_kernel_ms = 0.0
        self._nn_batch_fallback_positions = 0

    def _record_batch_kernel(self, positions, elapsed_ms):
        self._nn_batch_kernel_calls += 1
        self._nn_batch_kernel_positions += int(positions)
        self._nn_batch_kernel_ms += float(elapsed_ms)
        try:
            self._nn_batch_kernel_cost_samples.append(float(elapsed_ms))
        except Exception:
            pass

    def _record_batch_fallback(self, positions):
        self._nn_batch_fallback_positions += int(positions)

    def _initialize_cuda_backend(self):
        device_type = getattr(self.device, "type", None)
        self._cuda_requested = (device_type == "cuda"
                                or str(self.device).lower().startswith("cuda"))
        if not self._cuda_requested:
            self.actual_device = "cpu"
            return
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device was requested but CUDA is unavailable")
        target = torch.device(self.device)
        if target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        tensors = {}
        try:
            for name, value in self.__dict__.items():
                if isinstance(value, np.ndarray):
                    tensors[name] = torch.as_tensor(
                        value, dtype=torch.float32, device=target)
            torch.cuda.synchronize(target)
        except Exception as exc:
            tensors.clear()
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA evaluator initialization failed on {target}: {exc}") from exc
        self._cuda_device = target
        self._cuda_tensors = tensors
        self.device = target
        self.actual_device = str(target)
        if self.kind in {"strong3", "strong5", "deep4", "master4"}:
            try:
                self.policy_scores(chess.Board())
                torch.cuda.synchronize(target)
            except Exception as exc:
                raise RuntimeError(
                    f"CUDA policy initialization failed on {target}: {exc}") from exc

    def release_cuda(self):
        if not self._cuda_requested or self._cuda_tensors is None:
            return
        torch.cuda.synchronize(self._cuda_device)
        self._cuda_tensors.clear()
        self._cuda_tensors = None
        torch.cuda.empty_cache()

    def _cuda_linear(self, weight, bias, value):
        tensors = self._cuda_tensors
        return torch.mv(tensors[weight], value) + tensors[bias]

    def _cuda_residual(self, value, weight, bias):
        residual = torch.clamp(
            self._cuda_linear(weight, bias, value), 0.0, 1.0)
        return torch.clamp(value + residual, 0.0, 1.0)

    def _evaluate_cuda(self, active):
        if self._cuda_tensors is None:
            raise RuntimeError("CUDA evaluator weights have been released")
        with torch.inference_mode():
            indices = torch.as_tensor(
                active, dtype=torch.long, device=self._cuda_device)
            tensors = self._cuda_tensors
            h1 = tensors["b1"] + tensors["w1_t"].index_select(
                0, indices).sum(dim=0)
            if self.kind == "legacy_bn":
                h1 = torch.clamp(
                    (h1 - tensors["bn1_mean"])
                    / torch.sqrt(tensors["bn1_var"] + 1e-5)
                    * tensors["bn1_w"] + tensors["bn1_b"], 0.0, 1.0)
                h = torch.clamp(self._cuda_linear("w2", "b2", h1), 0.0, 1.0)
                h = torch.clamp(
                    (h - tensors["bn2_mean"])
                    / torch.sqrt(tensors["bn2_var"] + 1e-5)
                    * tensors["bn2_w"] + tensors["bn2_b"], 0.0, 1.0)
                value = self._cuda_linear("w3", "b3", h)[0]
            else:
                h1 = torch.clamp(h1, 0.0, 1.0)
                h = torch.clamp(self._cuda_linear("w2", "b2", h1), 0.0, 1.0)
            if self.kind == "plain":
                value = self._cuda_linear("w3", "b3", h)[0]
            elif self.kind != "legacy_bn":
                h = self._cuda_residual(h, "wr", "br")
                if self.kind == "strong3":
                    h = self._cuda_residual(h, "wr2", "br2")
                    h = self._cuda_residual(h, "wr3", "br3")
                elif self.kind in ("deep4", "master4"):
                    h = self._cuda_residual(h, "wr2", "br2")
                    h = self._cuda_residual(h, "wr3", "br3")
                    h = self._cuda_residual(h, "wr4", "br4")
                value = self._cuda_linear("w3", "b3", h)[0]
                if self.kind == "current":
                    aux_hidden = torch.clamp(
                        self._cuda_linear("wa", "ba", h), 0.0, 1.0)
                    aux = self._cuda_linear("wah", "bah", aux_hidden)
                    value = (value + 0.08 * torch.tanh(aux[3])
                             + 0.05 * torch.tanh(aux[4])
                             + 0.06 * torch.tanh(aux[5]))
                elif self.kind == "master4":
                    aux_hidden = torch.clamp(
                        self._cuda_linear("wa", "ba", h), 0.0, 1.0)
                    aux = self._cuda_linear("wah", "bah", aux_hidden)
                    value = (value + 0.08 * torch.tanh(aux[3])
                             + 0.05 * torch.tanh(aux[4])
                             + 0.06 * torch.tanh(aux[5]))
            return int(math.tanh(float(value.item())) * CP_SCALE)

    def _evaluate_cuda_batch_strong3(self, active_rows):
        if self._cuda_tensors is None:
            raise RuntimeError("CUDA evaluator weights have been released")
        batch_size = len(active_rows)
        width = max(len(row) for row in active_rows)
        indices_cpu = np.zeros((batch_size, width), dtype=np.int64)
        mask_cpu = np.zeros((batch_size, width), dtype=np.bool_)
        for index, row in enumerate(active_rows):
            indices_cpu[index, :len(row)] = row
            mask_cpu[index, :len(row)] = True
        with torch.inference_mode():
            indices = torch.as_tensor(
                indices_cpu, dtype=torch.long, device=self._cuda_device)
            mask = torch.as_tensor(
                mask_cpu, dtype=torch.bool, device=self._cuda_device)
            tensors = self._cuda_tensors
            gathered = tensors["w1_t"].index_select(0, indices.reshape(-1))
            gathered = gathered.reshape(batch_size, width, -1)
            hidden = tensors["b1"] + (
                gathered * mask.unsqueeze(-1)).sum(dim=1)
            hidden = torch.clamp(hidden, 0.0, 1.0)
            hidden = torch.clamp(
                torch.matmul(hidden, tensors["w2"].transpose(0, 1))
                + tensors["b2"], 0.0, 1.0)
            for weight, bias in (("wr", "br"), ("wr2", "br2"),
                                 ("wr3", "br3")):
                residual = torch.clamp(
                    torch.matmul(hidden, tensors[weight].transpose(0, 1))
                    + tensors[bias], 0.0, 1.0)
                hidden = torch.clamp(hidden + residual, 0.0, 1.0)
            values = (torch.matmul(hidden, tensors["w3"].transpose(0, 1))
                      + tensors["b3"]).reshape(-1).cpu().tolist()
        return [int(math.tanh(float(value)) * CP_SCALE) for value in values]

    def nn_stats(self) -> dict:
        return {"nn_calls": int(getattr(self, "_nn_calls", 0)),
                "nn_ms": round(float(getattr(self, "_nn_ms", 0.0)), 1),
                "scalar_calls": int(getattr(self, "_nn_scalar_calls", 0)),
                "batch_calls": int(getattr(self, "_nn_batch_calls", 0)),
                "batch_positions": int(getattr(self, "_nn_batch_positions", 0)),
                "batch_ms": round(float(getattr(self, "_nn_batch_ms", 0.0)), 3),
                "batch_prepare_ms": round(float(
                    getattr(self, "_nn_batch_prepare_ms", 0.0)), 3),
                "batch_result_ms": round(float(
                    getattr(self, "_nn_batch_result_ms", 0.0)), 3),
                "batch_kernel_calls": int(
                    getattr(self, "_nn_batch_kernel_calls", 0)),
                "batch_kernel_positions": int(
                    getattr(self, "_nn_batch_kernel_positions", 0)),
                "batch_kernel_ms": round(float(
                    getattr(self, "_nn_batch_kernel_ms", 0.0)), 3),
                "batch_fallback_positions": int(
                    getattr(self, "_nn_batch_fallback_positions", 0))}

    def extract_active_indices(self, board):
        # EXACT sparse mirror of model.features.board_to_features (the
        # encoding the checkpoints were TRAINED with). For Black to move
        # the reference swaps piece colors AND mirrors squares; the old
        # code mirrored squares but kept colors, scrambling every
        # black-to-move evaluation. Verified index-identical.
        stm = board.turn
        active = []
        if stm == chess.WHITE:
            for (pt, col), p_idx in PIECE_TO_INDEX.items():
                base = p_idx * 64
                bb = board.pieces_mask(pt, col)
                while bb:
                    lsb = (bb & -bb).bit_length() - 1
                    bb &= bb - 1
                    active.append(base + lsb)
        else:
            for (pt, col), _p_idx in PIECE_TO_INDEX.items():
                base = PIECE_TO_INDEX[(pt, not col)] * 64
                bb = board.pieces_mask(pt, col)
                while bb:
                    lsb = (bb & -bb).bit_length() - 1
                    bb &= bb - 1
                    active.append(base + (lsb ^ 56))
        offset = 768
        if board.has_kingside_castling_rights(chess.WHITE): active.append(offset)
        if board.has_queenside_castling_rights(chess.WHITE): active.append(offset + 1)
        if board.has_kingside_castling_rights(chess.BLACK): active.append(offset + 2)
        if board.has_queenside_castling_rights(chess.BLACK): active.append(offset + 3)
        offset += 4
        if stm == chess.WHITE: active.append(offset)
        offset += 1
        if board.ep_square is not None: active.append(offset + chess.square_file(board.ep_square))
        offset += 8
        wk = board.king(chess.WHITE)
        bk = board.king(chess.BLACK)
        if wk is not None: active.append(offset + (wk if stm == chess.WHITE else wk ^ 56))
        offset += 64
        if bk is not None: active.append(offset + (bk if stm == chess.WHITE else bk ^ 56))
        return active

    def evaluate(self, board):
        import time as _t
        t0 = _t.perf_counter()
        try:
            return self._evaluate_inner(board)
        finally:
            try:
                self._nn_calls = int(getattr(self, "_nn_calls", 0)) + 1
                self._nn_scalar_calls = int(
                    getattr(self, "_nn_scalar_calls", 0)) + 1
                self._nn_ms = float(getattr(self, "_nn_ms", 0.0)) + \
                    (_t.perf_counter() - t0) * 1000.0
            except Exception:
                pass

    def _evaluate_inner(self, board):
        # A neural value can be noisy even in a terminal position.  Never let
        # that obscure a forced result when this evaluator is used outside the
        # normal alpha-beta terminal checks (analysis, fallback and agents).
        if board.is_checkmate():
            from config import MATE_SCORE
            return -MATE_SCORE
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        active = np.asarray(self.extract_active_indices(board), dtype=np.int32)
        if self._cuda_requested:
            return self._evaluate_cuda(active)
        if HAS_NUMBA:
            if self.kind == "current":
                return _forward_current(active, self.w1_t, self.b1, self.w2, self.b2, self.wr, self.br, self.w3, self.b3, self.wa, self.ba, self.wah, self.bah)
            if self.kind == "strong5":
                return _forward_strong5(active, self.w1_t, self.b1, self.w2, self.b2, self.wr, self.br, self.w3, self.b3)
            if self.kind == "strong3":
                return _forward_strong3(active, self.w1_t, self.b1, self.w2, self.b2, self.wr, self.br, self.wr2, self.br2, self.wr3, self.br3, self.w3, self.b3)
            if self.kind == "deep4":
                return _forward_deep4(active, self.w1_t, self.b1, self.w2, self.b2, self.wr, self.br, self.wr2, self.br2, self.wr3, self.br3, self.wr4, self.br4, self.w3, self.b3)
            if self.kind == "master4":
                return _forward_master4(active, self.w1_t, self.b1, self.w2, self.b2, self.wr, self.br, self.wr2, self.br2, self.wr3, self.br3, self.wr4, self.br4, self.w3, self.b3, self.wa, self.ba, self.wah, self.bah)
            if self.kind == "legacy_bn":
                return _forward_legacy_bn(active, self.w1_t, self.b1, self.bn1_w, self.bn1_b, self.bn1_mean, self.bn1_var, self.w2, self.b2, self.bn2_w, self.bn2_b, self.bn2_mean, self.bn2_var, self.w3, self.b3)
        h1 = self.b1 + self.w1_t[active].sum(axis=0)
        if self.kind == "legacy_bn":
            h1 = np.clip((h1 - self.bn1_mean) / np.sqrt(self.bn1_var + 1e-5) * self.bn1_w + self.bn1_b, 0.0, 1.0)
            h2 = self.b2 + self.w2 @ h1
            h2 = np.clip((h2 - self.bn2_mean) / np.sqrt(self.bn2_var + 1e-5) * self.bn2_w + self.bn2_b, 0.0, 1.0)
            return int(np.tanh(self.b3[0] + self.w3[0] @ h2) * CP_SCALE)
        h1 = np.clip(h1, 0.0, 1.0)
        h2 = np.clip(self.b2 + self.w2 @ h1, 0.0, 1.0)
        if self.kind == "plain":
            value = self.b3[0] + self.w3[0] @ h2
            return int(np.tanh(value) * CP_SCALE)
        r = np.clip(self.br + self.wr @ h2, 0.0, 1.0)
        h = np.clip(h2 + r, 0.0, 1.0)
        if self.kind == "strong3":
            r = np.clip(self.br2 + self.wr2 @ h, 0.0, 1.0)
            h = np.clip(h + r, 0.0, 1.0)
            r = np.clip(self.br3 + self.wr3 @ h, 0.0, 1.0)
            h = np.clip(h + r, 0.0, 1.0)
            value = self.b3[0] + self.w3[0] @ h
            return int(np.tanh(value) * CP_SCALE)
        if self.kind == "master4":
            for wr, br in ((self.wr, self.br), (self.wr2, self.br2), (self.wr3, self.br3), (self.wr4, self.br4)):
                r = np.clip(br + wr @ h, 0.0, 1.0)
                h = np.clip(h + r, 0.0, 1.0)
            auxh = np.clip(self.ba + self.wa @ h, 0.0, 1.0)
            aux = self.bah + self.wah @ auxh
            value = self.b3[0] + self.w3[0] @ h + 0.08 * np.tanh(aux[3]) + 0.05 * np.tanh(aux[4]) + 0.06 * np.tanh(aux[5])
            return int(np.tanh(value) * CP_SCALE)
        if self.kind == "current":
            auxh = np.clip(self.ba + self.wa @ h, 0.0, 1.0)
            aux = self.bah + self.wah @ auxh
            value = self.b3[0] + self.w3[0] @ h + 0.08 * np.tanh(aux[3]) + 0.05 * np.tanh(aux[4]) + 0.06 * np.tanh(aux[5])
        else:
            value = self.b3[0] + self.w3[0] @ h
        return int(np.tanh(value) * CP_SCALE)

    def policy_scores(self, board):
        if self.kind not in {"strong3", "strong5", "master4", "deep4"} and "wp" not in self.__dict__:
            return {}, {}
        active = np.asarray(self.extract_active_indices(board), dtype=np.int32)
        if self._cuda_requested:
            if self._cuda_tensors is None:
                raise RuntimeError("CUDA evaluator weights have been released")
            with torch.inference_mode():
                indices = torch.as_tensor(
                    active, dtype=torch.long, device=self._cuda_device)
                tensors = self._cuda_tensors
                h1 = torch.clamp(
                    tensors["b1"] + tensors["w1_t"].index_select(
                        0, indices).sum(dim=0), 0.0, 1.0)
                h = torch.clamp(
                    self._cuda_linear("w2", "b2", h1), 0.0, 1.0)
                if self.kind == "master4":
                    for weight, bias in (("wr", "br"), ("wr2", "br2"),
                                         ("wr3", "br3"), ("wr4", "br4")):
                        h = self._cuda_residual(h, weight, bias)
                elif self.kind == "strong3":
                    h = self._cuda_residual(h, "wr", "br")
                    h = self._cuda_residual(h, "wr2", "br2")
                    h = self._cuda_residual(h, "wr3", "br3")
                elif self.kind == "deep4":
                    for weight, bias in (("wr", "br"), ("wr2", "br2"),
                                         ("wr3", "br3"), ("wr4", "br4")):
                        h = self._cuda_residual(h, weight, bias)
                policy = torch.clamp(
                    self._cuda_linear("wp", "bp", h), 0.0, 1.0)
                policy_from = self._cuda_linear("wpf", "bpf", policy)
                policy_to = self._cuda_linear("wpt", "bpt", policy)
                return (policy_from.cpu().numpy(),
                        policy_to.cpu().numpy())
        h1 = np.clip(self.b1 + self.w1_t[active].sum(axis=0), 0.0, 1.0)
        h = np.clip(self.b2 + self.w2 @ h1, 0.0, 1.0)
        if self.kind == "master4":
            for wr, br in ((self.wr, self.br), (self.wr2, self.br2), (self.wr3, self.br3), (self.wr4, self.br4)):
                r = np.clip(br + wr @ h, 0.0, 1.0)
                h = np.clip(h + r, 0.0, 1.0)
        elif self.kind == "strong3":
            h2 = h
            r = np.clip(self.br + self.wr @ h2, 0.0, 1.0)
            h = np.clip(h2 + r, 0.0, 1.0)
            r = np.clip(self.br2 + self.wr2 @ h, 0.0, 1.0)
            h = np.clip(h + r, 0.0, 1.0)
            r = np.clip(self.br3 + self.wr3 @ h, 0.0, 1.0)
            h = np.clip(h + r, 0.0, 1.0)
        elif self.kind == "deep4":
            h2 = h
            for wr, br in ((self.wr, self.br), (self.wr2, self.br2),
                           (self.wr3, self.br3), (self.wr4, self.br4)):
                r = np.clip(br + wr @ h2, 0.0, 1.0)
                h2 = np.clip(h2 + r, 0.0, 1.0)
            h = h2
        p = np.clip(self.bp + self.wp @ h, 0.0, 1.0)
        return self.bpf + self.wpf @ p, self.bpt + self.wpt @ p

    def _evaluate_single_nnue(self, active):
        if self.kind == "current":
            return _forward_current(active, self.w1_t, self.b1, self.w2,
                                    self.b2, self.wr, self.br, self.w3,
                                    self.b3, self.wa, self.ba, self.wah,
                                    self.bah)
        if self.kind == "strong5":
            return _forward_strong5(active, self.w1_t, self.b1, self.w2,
                                    self.b2, self.wr, self.br, self.w3,
                                    self.b3)
        if self.kind == "strong3":
            return _forward_strong3(active, self.w1_t, self.b1, self.w2,
                                    self.b2, self.wr, self.br, self.wr2,
                                    self.br2, self.wr3, self.br3, self.w3,
                                    self.b3)
        if self.kind == "deep4":
            return _forward_deep4(active, self.w1_t, self.b1, self.w2,
                                  self.b2, self.wr, self.br, self.wr2,
                                  self.br2, self.wr3, self.br3, self.wr4,
                                  self.br4, self.w3, self.b3)
        if self.kind == "master4":
            return _forward_master4(active, self.w1_t, self.b1, self.w2,
                                    self.b2, self.wr, self.br, self.wr2,
                                    self.br2, self.wr3, self.br3, self.wr4,
                                    self.br4, self.w3, self.b3, self.wa,
                                    self.ba, self.wah, self.bah)
        if self.kind == "legacy_bn":
            return _forward_legacy_bn(active, self.w1_t, self.b1, self.bn1_w,
                                      self.bn1_b, self.bn1_mean, self.bn1_var,
                                      self.w2, self.b2, self.bn2_w, self.bn2_b,
                                      self.bn2_mean, self.bn2_var, self.w3,
                                      self.b3)
        return None

    # Parallel kernel pays off only for large batches (thread wakeup on
    # a cold pool costs more than the compute for a handful of leaves).
    BATCH_PARALLEL_MIN = 16

    def evaluate_batch(self, boards):
        """P0-4 batched inference: ONE call for N positions.

        Terminals short-circuit (no NN). Non-terminals: for N >= 16 a
        single prange-parallel numba kernel (V8/strong3 kind) evaluates
        all leaves at once (weights read-only, no torch, no CPU<->GPU
        transfers); smaller batches use one numba dispatch per position.
        Identical scores to evaluate(). Returns list[int] aligned.
        """
        import time as _t
        t0 = _t.perf_counter()
        try:
            self._nn_batch_calls = int(getattr(self, "_nn_batch_calls", 0)) + 1
            self._nn_batch_positions = int(
                getattr(self, "_nn_batch_positions", 0)) + len(boards)
        except Exception:
            pass
        try:
            return self._evaluate_batch_inner(boards)
        finally:
            try:
                elapsed_ms = (_t.perf_counter() - t0) * 1000.0
                self._nn_calls = int(getattr(self, "_nn_calls", 0)) + 1
                self._nn_ms = float(getattr(self, "_nn_ms", 0.0)) + \
                    elapsed_ms
                self._nn_batch_ms = float(
                    getattr(self, "_nn_batch_ms", 0.0)) + elapsed_ms
            except Exception:
                pass

    def _evaluate_batch_inner(self, boards):
        import time as _t
        from config import MATE_SCORE
        prepare_started = _t.perf_counter()
        out: list = [None] * len(boards)
        active_rows = []
        live_idx = []
        for i, b in enumerate(boards):
            if b.is_checkmate():
                out[i] = -MATE_SCORE
                continue
            if b.is_stalemate() or b.is_insufficient_material():
                out[i] = 0
                continue
            active_rows.append(self.extract_active_indices(b))
            live_idx.append(i)
        self._nn_batch_prepare_ms += (
            _t.perf_counter() - prepare_started) * 1000.0
        if not live_idx:
            return out
        if self._cuda_requested:
            if self.kind == "strong3" and len(live_idx) >= 4:
                try:
                    for start in range(0, len(live_idx), 16):
                        chunk_idx = live_idx[start:start + 16]
                        chunk_rows = active_rows[start:start + 16]
                        if len(chunk_idx) >= 4:
                            kernel_started = _t.perf_counter()
                            values = self._evaluate_cuda_batch_strong3(
                                chunk_rows)
                            self._record_batch_kernel(
                                len(chunk_idx),
                                (_t.perf_counter() - kernel_started) * 1000.0)
                            result_started = _t.perf_counter()
                            for i, value in zip(chunk_idx, values):
                                out[i] = value
                            self._nn_batch_result_ms += (
                                _t.perf_counter() - result_started) * 1000.0
                        else:
                            self._record_batch_fallback(len(chunk_idx))
                            result_started = _t.perf_counter()
                            for row, i in zip(chunk_rows, chunk_idx):
                                out[i] = self._evaluate_cuda(
                                    np.asarray(row, dtype=np.int32))
                            self._nn_batch_result_ms += (
                                _t.perf_counter() - result_started) * 1000.0
                    return out
                except Exception:
                    pass
            self._record_batch_fallback(len(live_idx))
            for r, i in enumerate(live_idx):
                active = np.asarray(active_rows[r], dtype=np.int32)
                out[i] = self._evaluate_cuda(active)
            return out
        if self.kind in ("strong3", "deep4") and HAS_NUMBA \
                and HAS_BATCH_KERNEL and len(live_idx) >= self.BATCH_PARALLEL_MIN:
            try:
                lmax = max(len(r) for r in active_rows)
                pack_started = _t.perf_counter()
                idx = np.zeros((len(active_rows), lmax), dtype=np.int64)
                lens = np.zeros(len(active_rows), dtype=np.int64)
                for r, row in enumerate(active_rows):
                    idx[r, :len(row)] = row
                    lens[r] = len(row)
                vals = np.empty(len(active_rows), dtype=np.float32)
                self._nn_batch_prepare_ms += (
                    _t.perf_counter() - pack_started) * 1000.0
                kernel_started = _t.perf_counter()
                if self.kind == "deep4" and HAS_DEEP4_KERNEL:
                    _forward_deep4_batch(
                        idx, lens, self.w1_t, self.b1, self.w2, self.b2,
                        self.wr, self.br, self.wr2, self.br2, self.wr3,
                        self.br3, self.wr4, self.br4, self.w3, self.b3,
                        vals)
                else:
                    _forward_strong3_batch(idx, lens, self.w1_t, self.b1,
                                           self.w2, self.b2, self.wr, self.br,
                                           self.wr2, self.br2, self.wr3,
                                           self.br3, self.w3, self.b3, vals)
                self._record_batch_kernel(
                    len(live_idx),
                    (_t.perf_counter() - kernel_started) * 1000.0)
                result_started = _t.perf_counter()
                for r, i in enumerate(live_idx):
                    out[i] = int(vals[r])
                self._nn_batch_result_ms += (
                    _t.perf_counter() - result_started) * 1000.0
                return out
            except Exception:
                pass
        # Exact fallback: one numba dispatch per position.
        self._record_batch_fallback(len(live_idx))
        for r, i in enumerate(live_idx):
            active = np.asarray(active_rows[r], dtype=np.int32)
            if HAS_NUMBA:
                v = self._evaluate_single_nnue(active)
                if v is not None:
                    out[i] = v
                    continue
            out[i] = self.evaluate(boards[i])
        return out
