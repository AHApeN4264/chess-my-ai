"""V11 transfer + function-preservation tests (§8-10).

For each 20M candidate: transfer a04 weights, then compare value +
policy-argmax against the parent on 512 fixed positions.
A/B/D must reproduce the parent (< 1e-4 value drift, 100% argmax
agreement). C must reproduce on shared outputs (value + from/to).
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import torch

from model.network import build_gen_model, GEN_MODEL_CONFIGS
from model.features import board_to_tensor

PARENT = "models/v10_10m_v10_4_a04.pt"
CANDS = ["20M", "20M-deep4", "20M-heads", "20M-eff"]
N_POS = 512


def positions(n, seed=11):
    rng = random.Random(seed)
    out = []
    b = chess.Board()
    while len(out) < n:
        ms = list(b.legal_moves)
        if not ms or b.is_game_over():
            b = chess.Board()
            continue
        b.push(rng.choice(ms))
        if len(b.move_stack) > 4:
            out.append(b.fen())
        if len(b.move_stack) > 140:
            b = chess.Board()
    return out


def load_parent():
    cp = torch.load(PARENT, map_location="cpu", weights_only=False)
    return cp.get("model_state_dict", cp)


def test_transfer_preservation():
    from training.transfer_v11 import transfer_weights
    src_sd = load_parent()
    parent = build_gen_model("10M", device="cpu")
    parent.load_state_dict(src_sd, strict=False)
    parent.eval()
    fens = positions(N_POS)
    with torch.no_grad():
        for cfg_name in CANDS:
            cfg = dict(GEN_MODEL_CONFIGS[cfg_name])
            new_sd, report = transfer_weights(src_sd, cfg)
            child = build_gen_model(cfg, device="cpu")
            missing, unexpected = child.load_state_dict(new_sd, strict=False)
            assert not missing, (cfg_name, missing)
            assert not unexpected, (cfg_name, unexpected)
            child.eval()
            maxd = 0.0
            agree = 0
            tot = 0
            for fen in fens:
                b = chess.Board(fen)
                x = board_to_tensor(b, device="cpu").unsqueeze(0)
                with torch.no_grad():
                    pv, ppf, ppt = parent(x, return_policy=True)
                    cv, cpf, cpt = child(x, return_policy=True)
                maxd = max(maxd, abs(float(pv) - float(cv)))
                # policy agreement over legal moves only
                import chess as _ch
                legal = list(b.legal_moves)
                if legal:
                    tot += 1
                    p_scores = [float(ppf[0, m.from_square] + ppt[0, m.to_square])
                                for m in legal]
                    c_scores = [float(cpf[0, m.from_square] + cpt[0, m.to_square])
                                for m in legal]
                    if legal[p_scores.index(max(p_scores))].uci() == \
                            legal[c_scores.index(max(c_scores))].uci():
                        agree += 1
            print(f"{cfg_name}: max_value_drift={maxd:.2e} "
                  f"policy_argmax={agree}/{tot}")
            assert maxd < 1e-4, (cfg_name, maxd)
            assert agree == tot, (cfg_name, agree, tot)


def test_transfer_report_completeness():
    from training.transfer_v11 import transfer_weights
    src_sd = load_parent()
    for cfg_name in CANDS:
        cfg = dict(GEN_MODEL_CONFIGS[cfg_name])
        _, report = transfer_weights(src_sd, cfg)
        assert report["copied"], cfg_name
        print(cfg_name, {k: len(v) for k, v in report.items()})
