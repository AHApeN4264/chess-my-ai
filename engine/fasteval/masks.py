"""Legal-move masking for batched policy heads (from[64]+to[64] -> 4096)."""
import numpy as np


# Promotion piece -> bucket offset inside the extended index space.
_PROMO_OFFSET = {None: 0, 5: 0, 2: 1, 4: 2, 3: 3}


# Board index used by the 4096-wide policy head. Promotion-collision prone:
# e7e8q and e7e8n share one index because the head is only pf[from]+pt[to].
# Use move_key() for anything that must tell two moves apart.
def move_index(move):
    return move.from_square * 64 + move.to_square
# Collision-free, promotion-aware move key (4096 * 4 index space).
def move_key(move):
    return (move.from_square * 64 + move.to_square) * 4 + \
        _PROMO_OFFSET.get(move.promotion, 0)


def legal_keys(moves):
    return [move_key(m) for m in moves]


def build_masks(legal_lists):
    """legal_lists: list of legal-move lists (chess.Move). Returns bool [N,4096]."""
    n = len(legal_lists)
    mask = np.zeros((n, 4096), dtype=bool)
    for i, moves in enumerate(legal_lists):
        for m in moves:
            mask[i, m.from_square * 64 + m.to_square] = True
    return mask


def masked_argmax(move_logits, mask):
    """move_logits: [N,4096] float. Returns (flat_idx [N], masked_logits)."""
    ml = np.where(mask, move_logits, np.float32(-1e9))
    return ml.argmax(axis=1).astype(np.int64), ml


def masked_softmax(move_logits, mask, temperature=1.0):
    """Softmax over legal moves only. Returns probs [N,4096] (0 on illegal)."""
    t = max(1e-6, float(temperature))
    ml = np.where(mask, move_logits / t, np.float32(-1e9))
    ml = ml - ml.max(axis=1, keepdims=True)
    e = np.exp(ml) * mask
    s = e.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return e / s


def top1_confidence(probs, mask):
    """Max legal-move probability per row + its flat index."""
    p = np.where(mask, probs, np.float32(0.0))
    idx = p.argmax(axis=1).astype(np.int64)
    conf = p[np.arange(p.shape[0]), idx]
    return conf, idx


def gathered_probs(logits_row, legal_flat, temperature=1.0):
    """Softmax over gathered legal logits. Returns (probs_1d, flats)."""
    import numpy as _np
    t = max(1e-6, float(temperature))
    li = _np.asarray(legal_flat, dtype=_np.int64)
    if li.size == 0:
        return _np.zeros((0,), dtype=np.float64), li
    row = logits_row[li].astype(_np.float64) / t
    row -= row.max()
    e = _np.exp(row)
    s = e.sum() or 1.0
    return e / s, li


def legal_softmax_conf(logits, legal_idx, temperature=1.0):
    """Softmax confidence over gathered legal logits only.

    logits: [N,4096]; legal_idx: list of int arrays (flat indices per row).
    Returns (conf [N], flat_pick [N]) with argmax pick. Avoids full 4096
    softmax (~100x fewer exp ops in typical positions).
    """
    n = logits.shape[0]
    conf = np.empty(n, dtype=np.float32)
    pick = np.empty(n, dtype=np.int64)
    t = max(1e-6, float(temperature))
    for i in range(n):
        li = legal_idx[i]
        if len(li) == 0:
            conf[i] = 0.0
            pick[i] = -1
            continue
        row = logits[i, li].astype(np.float64) / t
        row -= row.max()
        e = np.exp(row)
        s = e.sum() or 1.0
        j = int(np.argmax(e))
        pick[i] = int(li[j])
        conf[i] = float(e[j] / s)
    return conf, pick
