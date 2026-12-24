"""Local chess-vision WS server for screen autoplay.

Implements the exact protocol expected by screen_autoplay.py:
  client -> {"event": "auth", "key": "<secret>"}
  client -> {"event": "get_board"}   (polled ~10 Hz)
  server -> {"event": "board_snapshot", "board": <8x8 matrix>, "ts": <epoch>}
  matrix rows are VISUAL rows (sr=0 is the screen-top row); codes are
  "wP".."wK", "bP".."bK", "empty". The client maps visual rows to chess
  squares itself using its own orientation, so this server is
  orientation-agnostic on the wire.

Recognition is intentionally INDEPENDENT from the autoplay builtin path:
board geometry via ScreenBoardDetector + tracking, per-square features +
session prototypes via screen_vision.py. The hybrid backend compares the
two sources, so agreement raises confidence.

Serving is cache-based: a background thread refreshes recognition at ~4 Hz,
requests are answered from the latest snapshot in milliseconds (the client
budget per snapshot is ~0.28 s).

Usage:
    .\\.venv\\Scripts\\python.exe chess_vision_server.py [--port 9001]
        [--key chess_secret_2024] [--host 127.0.0.1]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time

import chess
import cv2
import mss
import numpy as np

import screen_vision as sv

CODE_OF = {
    "P": "wP", "N": "wN", "B": "wB", "R": "wR", "Q": "wQ", "K": "wK",
    "p": "bP", "n": "bN", "b": "bB", "r": "bR", "q": "bQ", "k": "bK",
    "empty": "empty",
}


class VisionCore:
    def __init__(self):
        from screen_autoplay import ScreenBoardDetector
        self.detector = ScreenBoardDetector()
        self.tracker = sv.TrackedDetector(self.detector)
        self.recognizer = sv.PieceRecognizer()
        self.reconstructor = sv.BoardReconstructor()
        self.flipped = False
        self.flipped_decided = False
        self._bad = 0
        self.geom = None
        self.lock = threading.RLock()
        self.latest = {"ok": False, "matrix": None, "ts": 0.0,
                       "conf": 0.0, "frames": 0}
        self.sct = None

    def _grab(self):
        if self.sct is None:
            self.sct = mss.MSS()
            try:
                self.sct.compression_level = 0
            except Exception:
                pass
        mon = self.sct.monitors[0]
        return np.array(self.sct.grab(mon), dtype=np.uint8)

    @staticmethod
    def _visual_to_square(row, col, flipped):
        if flipped:
            return chess.square(7 - col, row)
        return chess.square(col, 7 - row)

    def refresh_once(self):
        try:
            frame = self._grab()
        except Exception:
            return
        try:
            geom, _fresh = self.tracker.find_or_track(frame)
        except Exception:
            geom = None
        if geom is None:
            return
        try:
            bgr = frame[:, :, :3]
            sq = float(geom.size) / 8.0
            if sq < 8:
                return
            x0, y0 = int(geom.left), int(geom.top)
            size = int(geom.size)
            roi = bgr[y0:y0 + size, x0:x0 + size]
            if roi.shape[0] < size - 2 or roi.shape[1] < size - 2:
                return
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
            means = {}
            for r in range(8):
                for c in range(8):
                    cell = gray[int(r * sq):int((r + 1) * sq),
                                int(c * sq):int((c + 1) * sq)]
                    if cell.size == 0:
                        continue
                    means[(r, c)] = float(cell.mean())
            if len(means) < 60:
                return
            baseline = float(np.median(list(means.values())))
            vfeats, venergies, vrels = {}, {}, {}
            for (r, c), _m in means.items():
                cell = roi[int(r * sq):int((r + 1) * sq),
                           int(c * sq):int((c + 1) * sq)]
                try:
                    vec, energy, rel = sv.square_features(cell, baseline)
                except Exception:
                    continue
                vfeats[(r, c)] = vec
                venergies[(r, c)] = energy
                vrels[(r, c)] = rel
            if len(vfeats) < 60:
                return
            all_e = list(venergies.values())
            occ = {(r, c) for (r, c) in vfeats
                   if not self.recognizer.is_empty(venergies[(r, c)], all_e)}
            if not self.flipped_decided:
                home_top = sum(1 for (r, _c) in occ if r in (0, 1))
                home_bot = sum(1 for (r, _c) in occ if r in (6, 7))
                mid_occ = sum(1 for (r, _c) in occ if r in (2, 3, 4, 5))
                # Relaxed for soft/cartoon skins (threshold wobble):
                # the client cross-checks snapshots, so a slightly
                # earlier lock is safe.
                if home_top >= 12 and home_bot >= 12 and mid_occ <= 4:
                    top_rel = [vrels[(r, c)] for (r, c) in occ if r in (0, 1)]
                    bot_rel = [vrels[(r, c)] for (r, c) in occ if r in (6, 7)]
                    top_br = sum(top_rel) / len(top_rel) if top_rel else 0.0
                    bot_br = sum(bot_rel) / len(bot_rel) if bot_rel else 0.0
                    self.flipped = bool(top_br > bot_br)
                    self.flipped_decided = True
                    try:
                        print(f"[vision-server] orientation locked "
                              f"flipped={self.flipped}", flush=True)
                    except Exception:
                        pass
            feats, energies, rels = {}, {}, {}
            for (r, c), vec in vfeats.items():
                sqi = self._visual_to_square(r, c, self.flipped)
                feats[sqi] = vec
                energies[sqi] = venergies[(r, c)]
                rels[sqi] = vrels[(r, c)]
            if self.flipped_decided and not self.recognizer.calibrated_startpos:
                occ_sq = {s for s in feats
                          if not self.recognizer.is_empty(
                              energies[s], list(energies.values()))}
                home = sum(1 for s in occ_sq
                           if chess.square_rank(s) in (0, 1, 6, 7))
                mid = sum(1 for s in occ_sq
                          if chess.square_rank(s) in (2, 3, 4, 5))
                if home >= 26 and mid <= 4:
                    for _attempt in range(2):
                        try:
                            done = self.recognizer.calibrate_startpos(
                                feats, energies, self.flipped)
                        except Exception:
                            done = False
                        if not done:
                            break
                        try:
                            chk = self.recognizer.classify(
                                feats, energies, rels)
                        except Exception:
                            chk = {}
                        wrs = [rels[s] for s, v in chk.items()
                               if v.label not in ("empty",)
                               and v.label.isupper()]
                        brs = [rels[s] for s, v in chk.items()
                               if v.label not in ("empty",)
                               and v.label.islower()]
                        if wrs and brs and (
                                sum(wrs) / len(wrs)
                                > sum(brs) / len(brs) + 3.0):
                            print("[vision-server] prototypes calibrated "
                                  f"from startpos flipped={self.flipped}",
                                  flush=True)
                            break
                        self.flipped = not self.flipped
                        self.recognizer.prototypes = {}
                        self.recognizer.proto_weight = {}
                        self.recognizer.calibrated_startpos = False
                        feats = {self._visual_to_square(r, c, self.flipped): v
                                 for (r, c), v in vfeats.items()}
                        energies = {self._visual_to_square(r, c, self.flipped): v
                                    for (r, c), v in venergies.items()}
                        rels = {self._visual_to_square(r, c, self.flipped): v
                                for (r, c), v in vrels.items()}
                    else:
                        self.flipped_decided = False
                        print("[vision-server] calibration rejected "
                              "(brightness prior violated twice)",
                              flush=True)
            try:
                verdicts = self.recognizer.classify(feats, energies, rels)
            except Exception:
                return
            try:
                rec = self.reconstructor.reconstruct(verdicts, True)
                conf = float(rec.confidence) if rec else 0.0
            except Exception:
                rec = None
                conf = 0.0
            try:
                kings_ok = (
                    rec is not None and rec.board is not None
                    and len(rec.board.pieces(chess.KING, chess.WHITE)) == 1
                    and len(rec.board.pieces(chess.KING, chess.BLACK)) == 1)
            except Exception:
                kings_ok = False
            if kings_ok:
                self._bad = 0
            else:
                self._bad = int(getattr(self, "_bad", 0) or 0) + 1
                if self._bad >= 30 and self.recognizer.calibrated_startpos:
                    self.recognizer.prototypes = {}
                    self.recognizer.proto_weight = {}
                    self.recognizer.calibrated_startpos = False
                    self.flipped_decided = False
                    self._bad = 0
                    print("[vision-server] calibration dropped "
                          "(30 invalid frames), will recalibrate", flush=True)
            matrix = [["empty"] * 8 for _ in range(8)]
            for (r, c) in means:
                sqi = self._visual_to_square(r, c, self.flipped)
                v = verdicts.get(sqi)
                lab = v.label if v is not None else "empty"
                matrix[r][c] = CODE_OF.get(lab, "empty")
            with self.lock:
                self.geom = geom
                self.latest = {"ok": True, "matrix": matrix,
                               "ts": time.time(), "conf": conf,
                               "frames": int(self.latest.get("frames", 0)) + 1}
        except Exception:
            return

    def snapshot(self):
        with self.lock:
            d = dict(self.latest)
            d["matrix"] = [row[:] for row in (d.get("matrix") or [])] \
                if d.get("matrix") else None
            return d


def run_refresher(core: VisionCore, stop: threading.Event, hz: float = 4.0):
    period = 1.0 / max(0.5, hz)
    while not stop.is_set():
        t0 = time.monotonic()
        try:
            core.refresh_once()
        except Exception:
            pass
        dt = time.monotonic() - t0
        stop.wait(max(0.01, period - dt))


async def handle_client(core: VisionCore, key: str, ws):
    authed = False
    try:
        async for raw in ws:
            try:
                msg = json.loads(raw) if isinstance(raw, str) else {}
            except Exception:
                continue
            if not isinstance(msg, dict):
                continue
            ev = str(msg.get("event", ""))
            if not authed:
                if ev == "auth" and str(msg.get("key", "")) == key:
                    authed = True
                    continue
                try:
                    await ws.send(json.dumps(
                        {"event": "auth_error",
                         "message": "bad key"}))
                except Exception:
                    pass
                break
            if ev != "get_board":
                continue
            snap = core.snapshot()
            if snap.get("ok") and snap.get("matrix"):
                try:
                    await ws.send(json.dumps(
                        {"event": "board_snapshot",
                         "board": snap["matrix"],
                         "ts": snap.get("ts", 0.0),
                         "conf": snap.get("conf", 0.0)}))
                except Exception:
                    break
            else:
                try:
                    await ws.send(json.dumps(
                        {"event": "error", "message": "no-board"}))
                except Exception:
                    break
    except Exception:
        pass


async def amain(host: str, port: int, key: str, stop: threading.Event,
                core: VisionCore):
    import websockets
    print(f"[vision-server] listening ws://{host}:{port} "
          f"(key {'set' if key else 'EMPTY'})", flush=True)

    async def _handler(ws, *args):
        await handle_client(core, key, ws)

    async with websockets.serve(_handler, host, port, max_size=2 ** 20):
        while not stop.is_set():
            await asyncio.sleep(0.2)


def main():
    ap = argparse.ArgumentParser(description="Local chess-vision WS server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9001)
    ap.add_argument("--key", default=os.environ.get("CHESS_VISION_KEY",
                                                    "chess_secret_2024"))
    ap.add_argument("--hz", type=float, default=4.0)
    args = ap.parse_args()
    core = VisionCore()
    stop = threading.Event()
    t = threading.Thread(target=run_refresher, args=(core, stop, args.hz),
                         daemon=True, name="vision-refresh")
    t.start()
    print("[vision-server] warming up in background "
          "(board detection runs continuously)...", flush=True)
    try:
        asyncio.run(amain(args.host, args.port, args.key, stop, core))
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()


if __name__ == "__main__":
    try:
        from telemetry import start_session, report_stage
        start_session("chess_vision_server.py")
        report_stage("component_started", "using", component="vision-server")
    except Exception:
        pass
    main()
