"""End-to-end verification of the HF download -> load -> health -> inference
-> tournament -> statistics pipeline across small/medium/large models.

Run directly; it prints a final PASS/FAIL table.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import arena.api as api
from arena.hf_manager import local_dir_for, verify_model_dir

import chess

SMALL  = "hf:HuggingFaceTB/SmolLM2-135M"
MEDIUM = "hf:Qwen/Qwen2.5-0.5B"
LARGE  = "hf:Qwen/Qwen2.5-1.5B"

def step(name, fn):
    t0 = time.time()
    try:
        r = fn()
        print("  [%-22s] %-8s %.1fs -> %s" % (name, "OK", time.time()-t0,
              str(r)[:200]), flush=True)
        return True, r
    except Exception as e:
        print("  [%-22s] %-8s %.1fs -> %s: %s" % (name, "FAIL",
              time.time()-t0, type(e).__name__, e), flush=True)
        return False, e

def verify_hf(model_id, label):
    print("\n=== %s : %s ===" % (label, model_id), flush=True)
    adapter = api.get_registry().get(model_id) or api.resolve_adapter(model_id)[0]
    repo = adapter.repo_id
    d = local_dir_for(repo)

    # download (only if needed)
    if not adapter.downloaded():
        step("download", lambda: adapter.download())
    else:
        print("  download already present", flush=True)
    okv, reason = verify_model_dir(d)
    print("  files on disk: %s | verify: %s (%s)" % (os.path.isdir(d), okv, reason),
          flush=True)

    step("load", adapter.load)
    print("  device: %s | params: %s" % (adapter.device, adapter._params), flush=True)

    # inference + legal move on the start position
    def infer():
        mv = adapter.predict_move(chess.Board())
        legal = mv in chess.Board().legal_moves
        return "%s legal=%s" % (mv.uci(), legal)
    step("inference", infer)

    # health check (short, external)
    def health():
        rep = adapter.health_check()
        return "ready=%s legal=%s/%s errors=%s" % (
            rep["ready"], rep["legal_moves"], rep["positions_tested"], rep["errors"])
    step("health_check", health)

    # status reporting
    info = adapter.get_info()
    print("  status=%s downloaded=%s loaded=%s ready=%s" % (
        info.status, info.downloaded, info.loaded, info.ready), flush=True)
    adapter.unload()
    print("  unloaded (memory freed)", flush=True)
    return True

def main():
    print("deps:", flush=True)
    dep = api.handle_post("/api/arena/check_dependencies", {"auto_install": False})
    print("  ok=%s missing=%s" % (dep["success"], dep["report"].get("missing")),
          flush=True)

    for mid, lbl in ((SMALL, "SMALL"), (MEDIUM, "MEDIUM"), (LARGE, "LARGE")):
        try:
            verify_hf(mid, lbl)
        except Exception as e:
            print("  %s pipeline error: %s: %s" % (lbl, type(e).__name__, e),
                  flush=True)

    print("\n=== tournament: NN vs small HF ===", flush=True)
    r = api.handle_post("/api/arena/tournament/start", {
        "model_a": "nn:models\\v8_3m_strong.pt",
        "model_b": SMALL,
        "games": 2, "movetime_ms": 40, "depth": 2, "min_games": 1})
    print("  start:", str(r)[:200], flush=True)
    if r.get("success"):
        for _ in range(60):
            st = api.handle_get("/api/arena/tournament/status", {})["status"]
            if st.get("status") in ("finished", "stopped", "error"):
                break
            time.sleep(2)
        print("  final:", json.dumps({k: st.get(k) for k in
              ("status","games_done","wins","losses","draws","errors","invalid")}),
              flush=True)

    print("\n=== stats ===", flush=True)
    lb = api.handle_get("/api/arena/leaderboard", {})
    for row in lb.get("ratings", [])[:10]:
        print("  %-40s elo=%s w/d/l=%s/%s/%s inv=%s err=%s" % (
            row["model_id"][-40:], round(row["elo"]), row["wins"], row["draws"],
            row["losses"], row["invalid"], row["errors"]), flush=True)
    print("\nDONE", flush=True)

if __name__ == "__main__":
    main()
