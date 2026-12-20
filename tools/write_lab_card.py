"""Write a rich Model Lab card for a V10.4 attempt from its reports.

Merges: Gate-A arena + colour split, scorecard (policy/conversion/mate),
perf cache, council A/B, draw taxonomy. Never fabricates: every number
comes from a report file. Keeps metric_completeness_pct (§65).

Usage:
  python tools/write_lab_card.py --attempt a02 --gate reports/gate_v10_4_a02_vs_v10_3_A100.json \
    --scorecard reports/scorecard_v10_4_a02.json --perf reports/perf_v10_4_a01.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _try_load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempt", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--scorecard", required=True)
    ap.add_argument("--perf", default=None)
    ap.add_argument("--council", default="reports/council_ab_v10_4.json")
    ap.add_argument("--truth", default=None,
                    help="reports/value_truth_*.json for truth-sign (§119)")
    ap.add_argument("--trust", default="data/agent_trust.json",
                    help="agent trust DB (§119)")
    ap.add_argument("--planner", default="reports/planner_ab.json",
                    help="planner A/B (§119-121)")
    ap.add_argument("--gpu-batch", default="reports/gpu_batch.json",
                    help="batch utilization (§119-121)")
    args = ap.parse_args()
    from arena.model_lab import save_card, WEIGHTS
    gate = json.load(open(args.gate))
    score = gate.get("score", {})
    colour = gate.get("colour_split", {})
    conv = gate.get("conversion", {})
    sc = json.load(open(args.scorecard))
    pf = json.load(open(args.perf)) if args.perf else {}
    try:
        coun = json.load(open(args.council))
    except Exception:
        coun = {}
    draw_tax = gate.get("draw_taxonomy", {}) or {}
    draws_n = int(score.get("draws", 0) or 0)
    max_len = int(draw_tax.get("max_length", draws_n) or draws_n)
    evidence = {
        "arena": {"games": score.get("valid", 0),
                  "wins": score.get("wins", 0),
                  "draws": draws_n, "losses": score.get("losses", 0),
                  "baseline": "V10.3 (Gate A, mirrored openings)",
                  "elo": (gate.get("statistics") or {}).get("elo", 0),
                  "white": colour.get("white", {}),
                  "black": colour.get("black", {})},
        "measurement": {"scores": {
            "mate_detection": sc["mate"]["score"] * 100,
            "tactical_correctness": sc["policy_val"]["top3"] * 100,
            "forcing_move": sc["policy_val"]["top1"] * 100,
            "endgame": sc["conversion"]["value_calibration"] * 100}},
        "conversion": {
            "conversion_rate": conv.get("conversion_rate",
                                        score.get("wins", 0) / max(
                                            1, score.get("valid", 1))),
            "games": conv.get("games", score.get("valid", 0)),
            "value_calibration": sc["conversion"]["value_calibration"],
            "teacher_agreement": sc["conversion"]["teacher_agreement"]},
        "perf": {"pos_per_sec": ((pf.get("nn_batches") or {}).get("1") or {})
                 .get("pos_per_sec"),
                 "pos_per_sec_b128": ((pf.get("nn_batches") or {}).get(
                     "128") or {}).get("pos_per_sec"),
                 "p50_think_ms": (pf.get("move_latency_ms") or {})
                 .get("p50")},
        "stability": {"moves": (pf.get("move_latency_ms") or {}).get("n", 0),
                      "crashes": (pf.get("search") or {}).get("crashes", 0),
                      "illegal": (pf.get("search") or {}).get("illegal", 0)},
        "draws": {"bad_draw_rate": score.get("draw_rate", 0),
                  "games": score.get("valid", 0),
                  "max_length_draws": max_len,
                  "repetition_draws": draw_tax.get("repetition_draws", 0),
                  "note": "max-length = conversion sterility, not chess"},
        "policy": sc["policy_val"],
        "council_ab": {"net_effect": coun.get("net_effect"),
                       "override_rate": coun.get("override_rate"),
                       "overhead_ms": coun.get("council_overhead_ms")},
        "attempt": f"v10.4-{args.attempt}",
        "gate_stage": "A",
        "gate_verdict": ("PASS" if (gate.get("gate") or {}).get("passed")
                         else "FAIL"),
        # §119 extra: color strength, truth-sign, max-length/shuffle,
        # agent trust, planner status, batch utilization.
        "color_strength": {
            "white": colour.get("white", {}),
            "black": colour.get("black", {})},
        "truth_sign": (_try_load(args.truth).get("models", {})
                       if args.truth else {}),
        "conversion_detail": {
            "max_length_rate": round(max_len / max(
                1, score.get("valid", 0)), 3),
            "shuffle_note": "see postmortem shuffle stats"},
        "agent_trust": _try_load(args.trust).get("agents", {}),
        "planner": _try_load(args.planner),
        "batch_utilization": _try_load(args.gpu_batch).get(
            "batch_tuning", {}),
        "features": {
            "FutureLinePlanner": {"IMPLEMENTED": True, "ACTIVE": False,
                                  "BENCHMARKED": True, "TRUSTED": False},
            "Council": {"IMPLEMENTED": True, "ACTIVE": True,
                        "BENCHMARKED": True, "TRUSTED": False},
            "BatchedSearch": {"IMPLEMENTED": True, "ACTIVE": False,
                              "BENCHMARKED": True, "TRUSTED": False},
        },
    }
    card = save_card("10.4", evidence)
    covered = sum(1 for k in WEIGHTS if k in card["rating"]["sub_scores"])
    card["metric_completeness_pct"] = round(100 * covered / len(WEIGHTS), 1)
    import arena.model_lab as _ml
    with open(os.path.join(_ml.LAB_DIR, "10.4.json"), "w",
              encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    print(f"10.4 card [{args.attempt}]: overall={card['rating']['overall']} "
          f"completeness={card['metric_completeness_pct']}% "
          f"subs={card['rating']['sub_scores']}")


if __name__ == "__main__":
    main()
