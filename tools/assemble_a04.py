"""Assemble a04 corpus + composition report (§71-73).

Base: a02_mix (replay + general). New: a04_attack, a04_mined (white_attack/
failed_attack, teacher-verified). Discipline tags: capture-or-check
available but teacher best is quiet (§13).
"""
import json

import chess


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def phase_of(fen):
    try:
        n = len(chess.Board(fen).piece_map())
    except Exception:
        return "unknown"
    if n <= 10:
        return "endgame"
    if n >= 26:
        return "opening"
    return "middlegame"


def main():
    mix = []
    seen = set()
    prov_files = []
    for path, teacher in (("data/a02_mix.jsonl", "mixed(v8-dom)"),
                          ("data/a04_attack.jsonl", "v8 d8/t120"),
                          ("data/a04_mined_labeled.jsonl", "v8 d10/t300")):
        rows = load(path)
        kept = 0
        for r in rows:
            fen = r.get("fen")
            if not fen or fen in seen:
                continue
            seen.add(fen)
            # discipline tag: flashy available, teacher chose quiet
            try:
                b = chess.Board(fen)
                bm = chess.Move.from_uci(r["best_move"])
                flashy = any(b.is_capture(m) or b.gives_check(m)
                             for m in b.legal_moves)
                if flashy and not (b.is_capture(bm)
                                   or b.gives_check(bm)):
                    r["discipline"] = True
            except Exception:
                pass
            mix.append(r)
            kept += 1
        prov_files.append({"path": path, "teacher": teacher,
                           "in": len(rows), "kept": kept})
    with open("data/a04_mix.jsonl", "w", encoding="utf-8") as f:
        for r in mix:
            f.write(json.dumps(r) + "\n")
    # composition report
    rep = {"total": len(mix), "files": prov_files, "colors": {},
           "phases": {}, "value_hist": {}, "discipline": 0,
           "white_attack": 0, "failed_attack": 0}
    for r in mix:
        try:
            t = chess.Board(r["fen"]).turn
            rep["colors"]["white" if t else "black"] = \
                rep["colors"].get("white" if t else "black", 0) + 1
            p = phase_of(r["fen"])
            rep["phases"][p] = rep["phases"].get(p, 0) + 1
        except Exception:
            pass
        v = float(r.get("value", 0))
        bkt = ("neg" if v < -0.3 else "eq" if v <= 0.3 else "pos")
        rep["value_hist"][bkt] = rep["value_hist"].get(bkt, 0) + 1
        if r.get("discipline"):
            rep["discipline"] += 1
        if r.get("hard_kind") == "white_attack":
            rep["white_attack"] += 1
        if r.get("hard_kind") == "failed_attack":
            rep["failed_attack"] += 1
    json.dump(rep, open("reports/a04_provenance.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
