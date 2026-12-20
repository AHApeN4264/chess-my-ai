"""Assemble the a02 training corpus (§19 mix, §92 replay, §18 provenance).

Sources (teacher lineage recorded per file):
  a02_curriculum  13570  v8_3m_strong d8/t120   general/tact/mate/ks/eg/conv/open/quiet
  a02_hard        3794   v8_3m_strong d12/t400  loss_turning/sterile/conv/rep/value
  a02_extra       144    v8_3m_strong d12/t400  mined/value_hard
  conversion_v2   1500   v3_strong_1m (legacy)  conversion emphasis
  rep_hard_lab    150    legacy                 repetition-hard
  policy_ab_600   597    v3_strong_1m           general diversity
  a01_corpus      7421   v3_strong_1m           REPLAY BUFFER (§92 anti-forget)
  disagree_hard   381x2  v8_3m_strong           upweighted hard negatives
Output: data/a02_mix.jsonl + reports/a02_provenance.json
"""
import json
import os

FILES = [
    ("data/a02_curriculum.jsonl", "v8_3m_strong d8/t120", False),
    ("data/a02_hard_labeled.jsonl", "v8_3m_strong d12/t400", False),
    ("data/a02_extra_labeled.jsonl", "v8_3m_strong d12/t400", False),
    ("data/conversion_v2.jsonl", "v3_strong_1m legacy", False),
    ("data/rep_hard_labeled.jsonl", "legacy", False),
    ("data/policy_ab_600.jsonl", "v3_strong_1m", False),
    ("data/v10_10m_v10_4_a01.jsonl", "v3_strong_1m replay", False),
]


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def main():
    dis = set(json.load(open("data/a02_disagree_hard.json"))["fens"])
    seen = set()
    out = []
    prov = {"files": [], "total_in": 0, "dedup_dropped": 0, "disagree_x2": 0}
    for path, teacher, _ in FILES:
        rows = load(path)
        kept = 0
        for r in rows:
            fen = r.get("fen")
            if not fen or fen in seen:
                prov["dedup_dropped"] += 1
                continue
            seen.add(fen)
            out.append(r)
            kept += 1
            if fen in dis:
                out.append(r)  # documented x2 upweight of hard negatives
                prov["disagree_x2"] += 1
        prov["files"].append({"path": path, "teacher": teacher,
                              "in": len(rows), "kept": kept})
        prov["total_in"] += len(rows)
    with open("data/a02_mix.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    prov["total_out"] = len(out)
    json.dump(prov, open("reports/a02_provenance.json", "w"), indent=1)
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    main()
