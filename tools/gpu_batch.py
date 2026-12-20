"""GPU equivalence + batch tuning (§43-44, §130-131).

1. Equivalence: NeuralEvaluator(torch,cuda) vs FastNNUEEvaluator(cpu)
   on 200 positions (exact int equality required).
2. Batch tuning 8/16/32/64/128 on RTX 5070: pos/sec + latency.
   Decision: max GAME efficiency, not raw throughput (§43).
Writes reports/gpu_batch.json
"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess
import random


def positions(n=200, seed=8):
    rng = random.Random(seed)
    out = []
    b = chess.Board()
    while len(out) < n:
        ms = list(b.legal_moves)
        if not ms or b.is_game_over():
            b = chess.Board()
            continue
        b.push(rng.choice(ms))
        if len(b.move_stack) > 6:
            out.append(b.fen())
        if len(b.move_stack) > 120:
            b = chess.Board()
    return out


def main():
    import torch
    from engine.evaluate import NeuralEvaluator
    from engine.fast_evaluate import FastNNUEEvaluator
    from model.network import build_gen_model
    assert torch.cuda.is_available(), "no CUDA in this env (§233)"
    dev = "cuda"
    ckpt = "models/v10_10m_v10_4_a05.pt"
    sd = torch.load(ckpt, map_location="cpu",
                    weights_only=False).get("model_state_dict")
    model = build_gen_model("10M", device=dev)
    model.load_state_dict(sd, strict=False)
    torch_ev = NeuralEvaluator(model, device=dev)
    cpu_ev = FastNNUEEvaluator(ckpt, device="cpu")
    fens = positions()
    boards = [chess.Board(f) for f in fens]
    # 1. equivalence (scalar)
    mism = 0
    for b in boards[:200]:
        a = int(torch_ev.evaluate(b))
        c = int(cpu_ev.evaluate(b))
        if a != c:
            mism += 1
            if mism <= 5:
                print("MISMATCH", b.fen(), a, c)
    print(f"scalar equivalence mismatches: {mism}/200")
    # 2. batch equivalence + tuning
    tun = {}
    for bs in (8, 16, 32, 64, 128):
        chunk = boards[:bs]
        t0 = time.perf_counter()
        r1 = torch_ev.evaluate_batch(chunk)
        dt = time.perf_counter() - t0
        r0 = [int(cpu_ev.evaluate(b)) for b in chunk]
        same = sum(1 for x, y in zip(r1, r0) if int(x) == int(y))
        tun[str(bs)] = {"pos_per_sec": round(bs / max(dt, 1e-9), 1),
                        "latency_ms": round(dt * 1000, 2),
                        "match_cpu": f"{same}/{bs}"}
        print(bs, tun[str(bs)])
    import json
    json.dump({"scalar_mismatches": mism, "batch_tuning": tun,
               "device": torch.cuda.get_device_name(0)},
              open("reports/gpu_batch.json", "w"), indent=1)


if __name__ == "__main__":
    main()
