import json
import time
import urllib.request
import urllib.parse

import chess


def _http_get_json(url, timeout):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw) if raw else {}
    return data if isinstance(data, dict) else {}


def _http_post_json(url, payload, timeout):
    body = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json",
                                          "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw) if raw else {}
    return data if isinstance(data, dict) else {}


class NativeGameAdapter:
    def __init__(self, base_url="http://127.0.0.1:5000", game_id="default",
                 timeout=2.0, fresh_ttl=0.5):
        self.base_url = str(base_url or "http://127.0.0.1:5000").rstrip("/")
        self.game_id = str(game_id or "default")
        self.timeout = max(0.3, float(timeout or 2.0))
        self.fresh_ttl = max(0.1, float(fresh_ttl or 0.5))
        self._last = None
        self._last_at = 0.0
        self._reachable = None
        self._submitted = {}

    def set_game(self, game_id):
        try:
            gid = str(game_id or "default")
        except Exception:
            gid = "default"
        if gid != self.game_id:
            self.game_id = gid
            self._last = None
            self._last_at = 0.0
            self._submitted = {}
            try:
                self._pending_ev = None
            except Exception:
                pass

    def fetch_state(self):
        try:
            url = (self.base_url + "/api/state?game_id="
                   + urllib.parse.quote(self.game_id, safe="") + "&full=0")
            data = _http_get_json(url, self.timeout)
        except Exception:
            self._reachable = False
            return None
        try:
            fen = str(data.get("fen") or "")
            chess.Board(fen)
        except Exception:
            self._reachable = False
            return None
        try:
            try:
                _srv_rev = int(data.get("server_revision", data.get("revision", 0)) or 0)
            except Exception:
                _srv_rev = 0
            try:
                _sess = str(data.get("session_token") or "")
            except Exception:
                _sess = ""
            state = {
                "game_id": self.game_id,
                "revision": _srv_rev,
                "server_revision": _srv_rev,
                "session_token": _sess,
                "fen": fen,
                "turn": str(data.get("turn") or ""),
                "last_move": data.get("last_move"),
                "last_actor": data.get("last_actor"),
                "last_move_at": data.get("last_move_at", 0.0),
                "legal_moves": list(data.get("legal_moves") or []),
                "move_history": list(data.get("move_history") or []),
                "is_game_over": bool(data.get("is_game_over", False)),
                "winner": data.get("winner"),
                "clocks": dict((data.get("timer") or {}) if isinstance(
                    data.get("timer"), dict) else {}),
                "at": time.monotonic(),
            }
        except Exception:
            return None
        self._reachable = True
        self._last = state
        self._last_at = state["at"]
        return dict(state)

    def fresh(self, max_age=None):
        try:
            if self._last is None:
                return False
            limit = self.fresh_ttl if max_age is None else float(max_age)
            return (time.monotonic() - float(self._last_at)) <= max(0.05, limit)
        except Exception:
            return False

    def poll_event(self):
        try:
            try:
                queue = getattr(self, "_restore_queue", None) or []
                if queue:
                    ev = queue.pop(0)
                    self._restore_queue = queue
                    return dict(ev)
            except Exception:
                pass
            prev = self._last
            cur = self.fetch_state()
            if cur is None or prev is None:
                return None
            try:
                _cs = str(cur.get("session_token") or "")
                _ps = str(prev.get("session_token") or "")
                if _cs and _ps and _cs != _ps:
                    self._last = None
                    self._pending_ev = None
                    self._pre_submit_state = None
                    self._restore_queue = []
                    try:
                        self._session_changed = True
                    except Exception:
                        pass
                    return None
                if int(cur.get("server_revision", cur.get("revision", 0)) or 0) < int(
                        prev.get("server_revision", prev.get("revision", 0)) or 0):
                    self._last = None
                    self._pending_ev = None
                    self._pre_submit_state = None
                    self._restore_queue = []
                    try:
                        self._session_changed = True
                    except Exception:
                        pass
                    return None
            except Exception:
                pass
            pending = getattr(self, "_pending_ev", None)
            if isinstance(pending, dict):
                try:
                    if int(cur.get("revision", -1)) == int(
                            pending.get("revision_after", -2)) and str(
                            cur.get("fen") or "") == str(
                            pending.get("fen_after") or ""):
                        return dict(pending)
                except Exception:
                    pass
            try:
                pre = getattr(self, "_pre_submit_state", None)
                if isinstance(pre, dict):
                    self._pre_submit_state = None
                    ev0 = self._transition_event(pre, cur)
                    if ev0 is not None:
                        try:
                            self._pending_ev = dict(ev0)
                        except Exception:
                            pass
                        return ev0
            except Exception:
                pass
            if int(cur.get("revision", -1)) == int(prev.get("revision", -2)):
                return None
            if str(cur.get("fen") or "") == str(prev.get("fen") or ""):
                return None
            try:
                jump = int(cur.get("revision", 0) or 0) - int(
                    prev.get("revision", 0) or 0)
            except Exception:
                jump = 1
            if jump > 1:
                try:
                    restored = self._restore_journal(prev, cur)
                except Exception:
                    restored = None
                if restored:
                    return restored
            ev = self._transition_event(prev, cur)
            if ev is None:
                return None
            try:
                self._pending_ev = dict(ev)
            except Exception:
                pass
            return ev
        except Exception:
            return None

    def _restore_journal(self, prev, cur):
        try:
            sans = (cur or {}).get("move_history") or []
            if not isinstance(sans, list) or not sans:
                return None
            steps = []
            probe = chess.Board()
            ok_prefix = True
            for san in sans:
                try:
                    mv = probe.parse_san(str(san))
                except Exception:
                    ok_prefix = False
                    break
                before = probe.fen()
                try:
                    probe.push(mv)
                except Exception:
                    ok_prefix = False
                    break
                steps.append((before, probe.fen(), mv.uci()))
            if not ok_prefix or not steps:
                return None
            if steps[-1][1] != str(cur.get("fen") or ""):
                return None
            start = None
            try:
                prev_fen = str(prev.get("fen") or "")
                for i, (b, a, u) in enumerate(steps):
                    if b == prev_fen:
                        start = i
                        break
            except Exception:
                start = None
            if start is None:
                try:
                    self._went_backward = True
                except Exception:
                    pass
                return None
            missed = steps[start:]
            if not missed or len(missed) > 20:
                return None
            try:
                base_rev = int(prev.get("revision", 0) or 0)
            except Exception:
                base_rev = 0
            queue = []
            for i, (b, a, u) in enumerate(missed):
                try:
                    before_b = chess.Board(b)
                    mover = "white" if before_b.turn == chess.WHITE else "black"
                except Exception:
                    mover = ""
                try:
                    _tok = str((cur or {}).get("session_token") or "")
                except Exception:
                    _tok = ""
                queue.append({
                    "event_id": "%s:%s:%s:%s" % (
                        self.game_id, _tok or "-", base_rev + i + 1, u),
                    "game_id": self.game_id,
                    "session_token": _tok,
                    "server_revision_before": base_rev + i,
                    "server_revision_after": base_rev + i + 1,
                    "revision_before": base_rev + i,
                    "revision_after": base_rev + i + 1,
                    "fen_before": b,
                    "fen_after": a,
                    "move_uci": u,
                    "player_color": mover,
                    "timestamp": time.time(),
                    "source": "native",
                })
            if not queue:
                return None
            first = queue.pop(0)
            self._restore_queue = queue
            try:
                self._pending_ev = dict(queue[-1] if queue else first)
            except Exception:
                pass
            return dict(first)
        except Exception:
            return None

    @staticmethod
    def _transition_event(prev, cur):
        try:
            before = chess.Board(str(prev["fen"]))
            after_fen = str(cur["fen"])
            found = None
            for mv in before.legal_moves:
                try:
                    probe = before.copy(stack=False)
                    probe.push(mv)
                    if probe.fen() == after_fen:
                        found = mv
                        break
                except Exception:
                    continue
            if found is None:
                return None
            mover = "white" if before.turn == chess.WHITE else "black"
            try:
                _t = str(cur.get("session_token") or "")
            except Exception:
                _t = ""
            return {
                "event_id": "%s:%s:%s:%s" % (
                    cur.get("game_id", ""), _t or "-",
                    cur.get("server_revision", cur["revision"]), found.uci()),
                "game_id": str(cur.get("game_id", "")),
                "session_token": _t,
                "server_revision_before": int(prev.get("server_revision", prev["revision"])),
                "server_revision_after": int(cur.get("server_revision", cur["revision"])),
                "revision_before": int(prev["revision"]),
                "revision_after": int(cur["revision"]),
                "fen_before": str(prev["fen"]),
                "fen_after": after_fen,
                "move_uci": found.uci(),
                "player_color": mover,
                "timestamp": time.time(),
                "source": "native",
            }
        except Exception:
            return None

    def binding_diagnostics(self):
        try:
            st = self._last if isinstance(self._last, dict) else None
            return {"game_id": self.game_id, "base_url": self.base_url,
                    "server_revision": (st.get("server_revision", st.get("revision")) if st else None),
                    "session_token": (st.get("session_token") if st else None),
                    "fen": (st.get("fen") if st else None),
                    "turn": (st.get("turn") if st else None),
                    "reachable": self._reachable}
        except Exception:
            return {"game_id": self.game_id, "base_url": self.base_url}

    def verify_binding(self, expected_fen=None, expected_turn=None):
        try:
            st = self.fetch_state()
            if not isinstance(st, dict):
                return False, {"reason": "unreachable", **self.binding_diagnostics()}
            if expected_fen is not None and str(st.get("fen") or "") != str(expected_fen or ""):
                return False, {"reason": "fen-mismatch", **self.binding_diagnostics()}
            if expected_turn is not None and str(st.get("turn") or "").lower() != str(expected_turn or "").lower():
                return False, {"reason": "turn-mismatch", **self.binding_diagnostics()}
            return True, self.binding_diagnostics()
        except Exception as exc:
            return False, {"reason": type(exc).__name__}

    def arm_opponent(self, color, depth=5, movetime=100, model=None):
        try:
            try:
                depth = max(1, min(30, int(depth or 5)))
            except Exception:
                depth = 5
            try:
                movetime = max(1, min(30000, int(movetime or 100)))
            except Exception:
                movetime = 100
            data = _http_post_json(
                self.base_url + "/api/auto_opponent",
                {"action": "arm", "game_id": self.game_id,
                 "color": str(color or ""),
                 "depth": depth, "movetime": movetime,
                 "model": model},
                self.timeout)
            return bool(data.get("success"))
        except Exception:
            return False

    def disarm_opponent(self):
        try:
            data = _http_post_json(
                self.base_url + "/api/auto_opponent",
                {"action": "disarm", "game_id": self.game_id},
                self.timeout)
            return bool(data.get("success", True))
        except Exception:
            return False

    def opponent_status(self):
        try:
            url = (self.base_url + "/api/auto_opponent?game_id="
                   + urllib.parse.quote(self.game_id, safe=""))
            return _http_get_json(url, self.timeout)
        except Exception:
            return {}

    def submit_move(self, uci, revision=None):
        try:
            uci = str(uci or "").strip().lower()
            if not uci:
                return None
            key = (self.game_id, int(revision) if revision is not None else -1,
                   uci)
            if key in self._submitted:
                prev = self.fetch_state()
                if prev is not None and int(prev.get("revision", -1)) != int(
                        key[1]):
                    return prev
                return None
            self._submitted[key] = time.monotonic()
            while len(self._submitted) > 128:
                try:
                    self._submitted.pop(next(iter(self._submitted)))
                except Exception:
                    break
            try:
                self._own_last_submit = {"uci": uci, "rev": int(
                    revision) if revision is not None else -1}
            except Exception:
                pass
            data = _http_post_json(
                self.base_url + "/api/move",
                {"game_id": self.game_id, "move": uci}, self.timeout)
            if not bool(data.get("success")):
                return None
            state = data.get("state") or {}
            try:
                fen = str(state.get("fen") or "")
                chess.Board(fen)
            except Exception:
                return None
            try:
                if isinstance(self._last, dict) and revision is not None \
                        and int(self._last.get("revision", -2)) == int(revision):
                    self._pre_submit_state = dict(self._last)
            except Exception:
                pass
            self.fetch_state()
            return state
        except Exception:
            return None
