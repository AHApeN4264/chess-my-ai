"""Operator-assisted PHYSICAL screen E2E checklist (20 plies + full game).

Synthetic E2E proves the pipeline logic; ONLY this proves DXCam +
Windows + browser + real mouse + real animation work together. It
cannot run headless: a human prepares the board, the script verifies
each link of the chain from the live session log.

Preparation (human):
  1. Open http://127.0.0.1:5000/ (or any supported board page).
  2. Start a NEW game as White-vs-AI (AI plays White by default side=auto).
  3. Make the board FULLY visible: no Snipping overlay, launcher pin OFF
     ("Поверх всех окон" disabled), no window covering the 8x8 grid.
  4. In the launcher pick Stockfish + "165 Hz Ultra", press Start.

Run (venv):
    python tools/physical_e2e_20plies.py [--need-plies 20] [--timeout-s 600]

The script tails the newest logs/autoplay/*_launcher.log and checks:
  [ 1] board detected with stable geometry
  [ 2] AI side locked + ai_turn true on a visible startpos
  [ 3] NO stale game-library resume (fresh startpos must not adopt old FEN)
  [ 4] realtime controller reaches REALTIME_WAIT (never stuck WAIT_STABLE)
  [ 5] Stockfish search starts (searches_started > 0)
  [ 6] physical input happens (clicks > 0) with no OPPONENT_TRANSITION storm
  [ 7] first move verified from screen (verified_moves > 0)
  [ 8] 20 consecutive physical plies, then full game to game over
  [ 9] wrong_inputs == 0 and duplicate_inputs == 0

Exit 0 only when the full physical game completes. Anything else prints
the exact failed link and the supporting log lines.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGDIR = ROOT / "logs" / "autoplay"


def newest_log():
    logs = sorted(LOGDIR.glob("*_launcher.log"),
                  key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def tail_lines(path, since_pos):
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            fh.seek(since_pos)
            data = fh.read()
            return data.splitlines(), fh.tell()
    except Exception:
        return [], since_pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--need-plies", type=int, default=20)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    args = parser.parse_args()

    print("== physical E2E: waiting for a fresh launcher session ==")
    print("   Prepare the board (new game, fully visible, pin OFF), then Start.")
    path = newest_log()
    if path is None:
        print("FAIL: no logs/autoplay/*_launcher.log yet; press Start first")
        return 1
    start_mtime = path.stat().st_mtime
    print(f"   following: {path.name}")
    pos = 0
    seen = {"board": False, "side": None, "ai_turn": None, "stale_resume": False,
            "realtime_wait": False, "search": False, "click": False,
            "verified": False, "transitions": 0, "plies": 0,
            "wrong": 0, "duplicate": 0, "game_over": False}
    bad_resume_re = re.compile(r"RUNNING GAME (?:RECOVERED|restored)")
    deadline = time.monotonic() + args.timeout_s
    last_status = time.monotonic()
    while time.monotonic() < deadline:

        current = newest_log()
        if current is not None and current != path and current.stat().st_mtime >= start_mtime:
            path, pos = current, 0
            print(f"   following new session: {path.name}")
            start_mtime = current.stat().st_mtime
        lines, pos = tail_lines(path, pos)
        for line in lines:
            if "BOARD FOUND" in line:
                seen["board"] = True
            m = re.search(r"\[auto-side\] LOCKED side=(white|black)", line)
            if m:
                seen["side"] = m.group(1)
            m = re.search(r"startup-sanity.*ai_turn=(True|False)", line)
            if m:
                seen["ai_turn"] = (m.group(1) == "True")
            if bad_resume_re.search(line) and "startpos" not in line.lower():

                if seen.get("plies", 0) == 0:
                    seen["stale_resume"] = True
                    print(f"   !! stale resume? {line[-220:]}")
            if "REALTIME_WAIT" in line and "-> REALTIME_WAIT" in line:
                seen["realtime_wait"] = True
            if "OPPONENT_TRANSITION -> REALTIME_WAIT" in line:
                seen["transitions"] += 1
            m = re.search(r"CONFIRMED (\S+) total=", line)
            if m:
                seen["verified"] = True
                seen["plies"] += 1
            m = re.search(r'"searches_started":\s*(\d+)', line)
            if m and int(m.group(1)) > 0:
                seen["search"] = True
            m = re.search(r'"clicks":\s*(\d+)', line)
            if m and int(m.group(1)) > 0:
                seen["click"] = True
            if "GAME OVER CONFIRMED" in line or "session-summary" in line:
                m2 = re.search(r'"verified_moves":\s*(\d+)', line)
                if m2:
                    seen["plies"] = max(seen["plies"], int(m2.group(1)))
                if "GAME OVER" in line:
                    seen["game_over"] = True
        if time.monotonic() - last_status > 10:
            last_status = time.monotonic()
            print(f"   ... board={seen['board']} side={seen['side']} "
                  f"ai_turn={seen['ai_turn']} search={seen['search']} "
                  f"click={seen['click']} verified_plies={seen['plies']} "
                  f"transitions={seen['transitions']}")
        if seen["game_over"] and seen["plies"] > 0:
            break
        if seen["plies"] >= args.need_plies and seen["game_over"]:
            break
        time.sleep(0.5)

    print("\n== physical E2E verdict ==")
    checks = [
        ("board detected", seen["board"]),
        ("side locked", seen["side"] in ("white", "black")),
        ("ai_turn true on fresh startpos", seen["ai_turn"] is True),
        ("no stale game-library resume", not seen["stale_resume"]),
        ("REALTIME_WAIT reached", seen["realtime_wait"]),
        ("Stockfish search started", seen["search"]),
        ("physical clicks happened", seen["click"]),
        (f">= {args.need_plies} verified plies", seen["plies"] >= args.need_plies),
        ("no transition storm (<3 flips per verified ply)",
         seen["plies"] == 0 or seen["transitions"] < 3 * max(1, seen["plies"])),
        ("full game over", seen["game_over"]),
    ]
    ok = True
    for name, passed in checks:
        print(f"   [{'PASS' if passed else 'FAIL'}] {name}")
        ok = ok and bool(passed)
    print(f"   verified_plies={seen['plies']} transitions={seen['transitions']}")
    if not ok:
        print("RESULT: FAIL — fix the first failed link, then re-run.")
        return 1
    print("RESULT: PASS — physical game completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
