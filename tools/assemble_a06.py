"""Assemble a06 corpus + composition report (§71-73, §88-89).

Base: a04_mix replay (parent a04 = best). New: a06_rank (white sound
initiative + conversion/correction), a06_conv (conversion failures).
Parent: a04 weights. Value knowledge: keep a04 value + a05-distilled
only where teacher/game-truth confirmed (here: no blind a05 copy).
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
    prov = []
    for path, teacher in (("data/a04_mix.jsonl", "mixed(v8-dom) replay"),
                          ("data/a06_rank.jsonl", "v8 d8/t120 + d10/t300"),
                          ("data/a06_conv_labeled.jsonl",
                           "v8 d10/t300 conv-fail")):
        rows = load(path)
        kept = 0
        for r in rows:
            fen = r.get("fen")
            if not fen or fen in seen:
                continue
            seen.add(fen)
            mix.append(r)
            kept += 1
        prov.append({"path": path, "teacher": teacher,
                     "in": len(rows), "kept": kept})
    with open("data/a06_mix.jsonl", "w", encoding="utf-8") as f:
        for r in mix:
            f.write(json.dumps(r) + "\n")
    rep = {"total": len(mix), "files": prov, "colors": {},
           "phases": {}, "value_hist": {}, "white_tm": 0}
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
    json.dump(rep, open("reports/a06_provenance.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
