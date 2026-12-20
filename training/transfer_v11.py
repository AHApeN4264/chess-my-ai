"""Net2Net-style weight transfer V10 (a04, 10M) -> V11 20M (§8-9).

Rules:
  * same-shape tensors: exact copy;
  * expanded dims: copy the old block, ZERO-init new rows (exact function
    preservation), kaiming-init new cols (they multiply zero-outputs);
  * 4th residual block (B): all zeros -> exact identity under the
    clipped-ReLU residual (h + act(0) = h);
  * brand-new heads (C): kaiming init (fresh, documented);
  * biases of expanded rows: zeros.
Function preservation (§10) is verified by tests/test_v11_transfer.py:
max |value - parent| over 512 positions must be < 1e-4 for A/B/D and
for C's shared value/policy outputs.
"""
import math

import torch
import torch.nn as nn


def _copy_expand(src: torch.Tensor, tgt: torch.Tensor, fresh="kaiming"):
    """Copy src block into tgt; init the extra region.

    Handles both expansion (zero/kaiming init of new rows/cols) and
    shrink (truncate to the overlapping block, e.g. policy_dim
    768 -> 640). Shrink loses some head capacity and is reported.
    """
    out = tgt.clone()
    slices = tuple(slice(0, min(s, t)) for s, t in
                   zip(src.shape, tgt.shape))
    out[slices] = src[slices]
    # expanded rows (dim 0 beyond src): zeros for exact preservation
    if tgt.shape[0] > src.shape[0]:
        rs = [slice(src.shape[0], tgt.shape[0])] + \
             [slice(0, t) for t in tgt.shape[1:]]
        out[tuple(rs)] = 0.0
    # expanded cols (dim 1 beyond src) in non-row-expanded part: kaiming
    if len(tgt.shape) == 2 and tgt.shape[1] > src.shape[1]:
        fan_in = src.shape[1]
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.05
        extra = torch.empty(tgt.shape[0], tgt.shape[1] - src.shape[1])
        if fresh == "kaiming":
            nn.init.uniform_(extra, -bound, bound)
        else:
            extra.zero_()
        # only where rows are NOT fresh-zeroed (old rows keep learning
        # capacity through new cols; new rows stay exactly zero)
        rows_old = min(src.shape[0], tgt.shape[0])
        out[:rows_old, src.shape[1]:] = extra[:rows_old]
        if tgt.shape[0] > src.shape[0]:
            out[src.shape[0]:, src.shape[1]:] = 0.0
    return out


def transfer_weights(src_sd: dict, target_cfg: dict) -> tuple:
    """Build target state dict from source. Returns (state_dict, report)."""
    from model.network import build_gen_model
    tgt = build_gen_model(dict(target_cfg), device="cpu")
    tgt_sd = tgt.state_dict()
    report = {"copied": [], "expanded_zero_rows": [], "fresh": []}
    new_sd = {}
    for key, t in tgt_sd.items():
        s = src_sd.get(key)
        if s is None:
            # brand-new layer (4th block handled below, heads fresh)
            if "residual_layer4" in key:
                new_sd[key] = torch.zeros_like(t)
                report["expanded_zero_rows"].append(key + ":identity-zero")
            else:
                new_sd[key] = t.clone()  # kaiming from constructor
                report["fresh"].append(key)
            continue
        if s.shape == t.shape:
            new_sd[key] = s.clone()
            report["copied"].append(key)
        else:
            new_sd[key] = _copy_expand(s.float(), t.float())
            report["expanded_zero_rows"].append(
                f"{key}: {tuple(s.shape)} -> {tuple(t.shape)}")
    return new_sd, report
