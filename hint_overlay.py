"""Hint arrow overlay: draws the engine's best move on screen, never clicks.

Reads data/autoplay/hint.json (written atomically by screen_autoplay in
hint mode) and renders a fullscreen click-through arrow from -> to.
Terminate the process to hide (the launcher does this on Stop).
"""

import json
import math
import os
import time
from pathlib import Path

import tkinter as tk

ROOT = Path(__file__).resolve().parent
_configured_hint_file = str(os.environ.get("CHESS_HINT_FILE", "") or "").strip()
HINT_FILE = (
    Path(_configured_hint_file).expanduser() if _configured_hint_file else
    ROOT / "data" / "autoplay" / "hints" / "hint.json")
if not HINT_FILE.is_absolute():
    HINT_FILE = ROOT / HINT_FILE
POLL_MS = 40
PREDICTION_TTL_SECONDS = 4.0


def make_click_through(hwnd):
    try:
        import ctypes
        from ctypes import wintypes
        u32 = ctypes.windll.user32
        u32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        u32.GetAncestor.restype = wintypes.HWND
        u32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND,
                                    ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, wintypes.UINT]
        u32.SetWindowPos.restype = wintypes.BOOL
        top = u32.GetAncestor(wintypes.HWND(hwnd), 2)
        if not top:
            return False
        try:
            get = u32.GetWindowLongPtrW
            set_ = u32.SetWindowLongPtrW
            get.argtypes = [wintypes.HWND, ctypes.c_int]
            get.restype = ctypes.c_ssize_t
            set_.restype = ctypes.c_ssize_t
            set_.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        except AttributeError:
            get = u32.GetWindowLongW
            set_ = u32.SetWindowLongW
        ex = get(top, -20)
        required = 0x20 | 0x80000 | 0x08000000 | 0x80
        set_(top, -20, ex | required)
        u32.SetWindowPos(top, wintypes.HWND(-1), 0, 0, 0, 0,
                         0x0001 | 0x0002 | 0x0010 | 0x0020)
        return (get(top, -20) & required) == required
    except Exception as exc:
        print(f"[hint-overlay] click-through unavailable: {exc}", flush=True)
        return False


class Overlay:
    def __init__(self):
        try:
            import ctypes
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except Exception:
                    pass
        except Exception:
            pass
        self.root = tk.Tk()
        r = self.root
        r.overrideredirect(True)
        r.attributes("-topmost", True)
        r.attributes("-transparentcolor", "white")
        r.attributes("-alpha", 0.48)
        r.configure(bg="white")
        r.geometry(f"{r.winfo_screenwidth()}x{r.winfo_screenheight()}+0+0")
        r.bind("<Escape>", lambda _e: r.destroy())
        self.canvas = tk.Canvas(r, bg="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        r.update_idletasks()
        try:
            if not make_click_through(r.winfo_id()):
                raise RuntimeError("click-through or capture exclusion unavailable")
        except Exception:
            r.destroy()
            raise
        self._last_key = None

    def _read_hint(self):
        try:
            if not HINT_FILE.exists():
                return None
            return json.loads(HINT_FILE.read_text(encoding="utf-8"))
        except Exception:
            return None

    @staticmethod
    def _fmt_score(cp):
        try:
            if cp is None:
                return ""
            v = float(cp) / 100.0
            return f" ({v:+.2f})"
        except Exception:
            return ""

    def _scale_xy(self, x, y, h):
        """Map payload (physical input pixels) into canvas pixels.

        The engine writes physical pixels; the Tk canvas may live in a
        different DPI space (e.g. 150% Windows scaling). The payload
        carries the physical screen size, so the arrow lands on the
        right squares on any scaling.
        """
        try:
            cw = float(self.canvas.winfo_width() or 0)
            ch = float(self.canvas.winfo_height() or 0)
        except Exception:
            cw = ch = 0.0
        if cw <= 1 or ch <= 1:
            try:
                cw = float(self.root.winfo_screenwidth())
                ch = float(self.root.winfo_screenheight())
            except Exception:
                return float(x), float(y)
        try:
            sw, sh = (h.get("screen") or [0, 0])
            sw, sh = float(sw), float(sh)
        except Exception:
            sw = sh = 0.0
        if sw > 1 and sh > 1:
            return float(x) * cw / sw, float(y) * ch / sh
        return float(x), float(y)

    @staticmethod
    def _square_center(uci, board, flipped=False):
        try:
            move = str(uci or "")
            if len(move) < 4 or len(board) != 4:
                return None
            file_index = ord(move[0].lower()) - ord("a")
            rank_index = int(move[1]) - 1
            target_file = ord(move[2].lower()) - ord("a")
            target_rank = int(move[3]) - 1
            if any(not 0 <= value < 8 for value in (
                    file_index, rank_index, target_file, target_rank)):
                return None
            left, top, right, bottom = [float(value) for value in board]
            cell_width = (right - left) / 8.0
            cell_height = (bottom - top) / 8.0
            if cell_width <= 0 or cell_height <= 0:
                return None

            def center(file_value, rank_value):
                col = 7 - file_value if flipped else file_value
                row = rank_value if flipped else 7 - rank_value
                return (left + (col + 0.5) * cell_width,
                        top + (row + 0.5) * cell_height)

            return center(file_index, rank_index), center(
                target_file, target_rank)
        except Exception:
            return None

    @staticmethod
    def _arrow(c, x1, y1, x2, y2, w, fill, outline=None):
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy) or 1.0
        ux, uy = dx / dist, dy / dist
        k = max(0.6, min(1.4, w / 10.0))
        head_len = min(52.0, max(26.0, dist * 0.22)) * k
        head_w = w * 1.9
        bx, by = x2 - ux * head_len, y2 - uy * head_len
        px, py = -uy, ux
        if outline is not None:
            c.create_line(x1, y1, bx, by, fill=outline, width=w + 5,
                          capstyle="round")
        c.create_line(x1, y1, bx, by, fill=fill, width=w,
                      capstyle="round")
        c.create_polygon(
            x2, y2,
            bx + px * head_w / 2.0, by + py * head_w / 2.0,
            bx - px * head_w / 2.0, by - py * head_w / 2.0,
            fill=fill, outline=outline or fill, width=2)

    def _draw(self, h):
        c = self.canvas
        c.delete("all")
        prediction_only = h.get("kind") == "opponent_prediction"
        try:
            fx, fy = float(h["from"][0]), float(h["from"][1])
            tx, ty = float(h["to"][0]), float(h["to"][1])
        except Exception:
            if not prediction_only:
                return
            fx = fy = tx = ty = None
        try:
            centers = self._square_center(
                h.get("uci"), h.get("board"),
                bool(h.get("flipped", False)))
            if centers is not None:
                (fx, fy), (tx, ty) = centers
        except Exception:
            pass
        has_arrow = fx is not None
        if has_arrow:
            x1, y1 = self._scale_xy(fx, fy, h)
            x2, y2 = self._scale_xy(tx, ty, h)
        else:
            x1 = y1 = x2 = y2 = 0.0
        try:
            w = float(h.get("width") or 12.0)
        except Exception:
            w = 12.0
        w = min(16.0, max(7.0, w))
        if prediction_only:
            if has_arrow:
                self._arrow(c, x1, y1, x2, y2, max(5.0, w * 0.72),
                            "#4da3ff", outline="black")
            status = str(h.get("prediction_status") or "").strip()
            predicted = str(h.get("prediction_san") or h.get("uci") or "?")
            label = status or f"Прогноз соперника: {predicted}"
            alternatives = []
            if not status:
                for row in list(h.get("alternatives") or [])[:3]:
                    if not isinstance(row, dict):
                        continue
                    san = str(row.get("san") or row.get("uci") or "").strip()
                    if san and san != predicted:
                        alternatives.append(san)
                if alternatives:
                    label += "\nДругие варианты: " + " · ".join(alternatives)
                if bool(h.get("prediction_provisional")):
                    label += "\nПредварительный прогноз"
                try:
                    depth = int(h.get("depth") or 0)
                    if depth > 0:
                        label += f" · глубина {depth}"
                except Exception:
                    pass
            lx, ly = 20.0, 24.0
            try:
                box = h.get("board")
                if box and len(box) == 4:
                    left, top = self._scale_xy(float(box[0]), float(box[1]), h)
                    right, bottom = self._scale_xy(float(box[2]), float(box[3]), h)
                    lx = left
                    ly = max(18.0, top - 34.0)
                    if top < 38.0:
                        ly = min(float(self.canvas.winfo_height()) - 18.0,
                                 bottom + 34.0)
                    if lx + 500.0 > float(self.canvas.winfo_width()):
                        lx = max(12.0, right - 500.0)
            except Exception:
                pass
            c.create_text(lx + 1, ly + 1, text=label, anchor="w",
                          width=500, justify="left",
                          font=("Segoe UI", 15, "bold"), fill="black")
            c.create_text(lx, ly, text=label, anchor="w",
                          width=500, justify="left",
                          font=("Segoe UI", 15, "bold"), fill="#4da3ff")
            return
        provisional = bool(h.get("provisional"))
        move_color = "#ffb020" if provisional else "#2bff4d"
        # FROM square highlight: big ring so the source square is obvious.
        r = w * 1.6
        c.create_oval(x1 - r, y1 - r, x1 + r, y1 + r,
                      outline=move_color, width=max(3.0, w * 0.35))
        c.create_oval(x1 - w / 2.0, y1 - w / 2.0, x1 + w / 2.0,
                      y1 + w / 2.0, fill=move_color, outline="black",
                      width=2)
        # Expected opponent reply first (underneath), thin steel-blue.
        try:
            pf, pt = h.get("ponder_from"), h.get("ponder_to")
            if pf and pt:
                px1, py1 = self._scale_xy(float(pf[0]), float(pf[1]), h)
                px2, py2 = self._scale_xy(float(pt[0]), float(pt[1]), h)
                self._arrow(c, px1, py1, px2, py2,
                            max(3.0, w * 0.38), "#4da3ff")
        except Exception:
            pass
        # PV chain: numbered dots for the planned squares (skip the
        # first one — the main arrow already points there).
        try:
            for _i, _pt in enumerate(list(h.get("pv_pts") or [])[1:4]):
                _dx, _dy = self._scale_xy(float(_pt[0]), float(_pt[1]), h)
                _r = max(7.0, w * 0.62)
                c.create_oval(_dx - _r, _dy - _r, _dx + _r, _dy + _r,
                              fill="#ffd23f", outline="black", width=2)
                c.create_text(_dx, _dy, text=str(_i + 2),
                              font=("Segoe UI", 10, "bold"), fill="black")
        except Exception:
            pass
        # Main best-move arrow on top.
        self._arrow(c, x1, y1, x2, y2, w, move_color, outline="black")
        label = f"{h.get('uci', '?')}{self._fmt_score(h.get('score_cp'))}"
        if provisional:
            label += " · предварительно, анализ продолжается"
        try:
            depth = h.get("depth")
            if depth:
                label += f" d{int(depth)}"
        except Exception:
            pass
        try:
            pu = h.get("ponder_uci")
            if pu:
                label += f" · ответ соперника: {h.get('ponder_san') or pu}"
                if bool(h.get("ponder_prediction_provisional")):
                    label += "?"
        except Exception:
            pass
        label_width = min(760.0, max(230.0, len(label) * 9.0))
        lx, ly = x2 + 18.0, y2 - 18.0
        try:
            cw_all = float(self.canvas.winfo_width() or 0) or float(
                self.root.winfo_screenwidth())
        except Exception:
            cw_all = 1.0
        # Park the label outside the board box when the engine sent it:
        # text paint on squares blinds occupancy/highlight detection.
        try:
            _bb = h.get("board")
            if _bb and len(_bb) == 4:
                _bl, _bt = self._scale_xy(float(_bb[0]), float(_bb[1]), h)
                _br, _bb2 = self._scale_xy(float(_bb[2]), float(_bb[3]), h)
                _in = (_bl - 8 <= lx <= _br + label_width
                       and _bt - 30 <= ly <= _bb2 + 30)
                if _in:
                    _above = _bt - 16.0
                    _below = _bb2 + 30.0
                    try:
                        _ch_all = float(
                            self.canvas.winfo_height() or 0) or float(
                                self.root.winfo_screenheight())
                    except Exception:
                        _ch_all = 1.0
                    ly = _above if _above > 12.0 else (
                        _below if _below < _ch_all - 12.0 else ly)
        except Exception:
            pass
        if lx + label_width > cw_all:
            lx = max(12.0, x2 - label_width - 18.0)
        c.create_text(lx + 1, ly + 1, text=label, anchor="w",
                      font=("Segoe UI", 15, "bold"), fill="black")
        c.create_text(lx, ly, text=label, anchor="w",
                      font=("Segoe UI", 15, "bold"), fill=move_color)

    def _tick(self):
        try:
            h = self._read_hint()
            if h and h.get("kind") == "opponent_prediction":
                try:
                    age = time.time() - float(h.get("ts") or 0.0)
                    if age > PREDICTION_TTL_SECONDS or age < -5.0:
                        h = None
                except Exception:
                    h = None
            key = None
            if h:
                try:
                    if h.get("kind") == "opponent_prediction":
                        key = (
                            h.get("kind"), h.get("game_id"),
                            h.get("revision"), h.get("prediction_generation"),
                            h.get("fen"), h.get("uci"),
                            h.get("prediction_status"), h.get("prediction_san"),
                            h.get("depth"),
                            tuple(str(row.get("uci") or row.get("san") or "")
                                  for row in list(h.get("alternatives") or [])[:3]
                                  if isinstance(row, dict)))
                    else:
                        key = (h.get("uci"), h.get("fen"), h.get("ts"))
                except Exception:
                    key = None
            if h is None:
                if self._last_key is not None:
                    self.canvas.delete("all")
                    self._last_key = None
            elif key != self._last_key:
                self._draw(h)
                self._last_key = key
        except Exception:
            pass
        try:
            self.root.after(POLL_MS, self._tick)
        except Exception:
            pass

    def run(self):
        try:
            self.root.after(POLL_MS, self._tick)
            self.root.mainloop()
        except Exception as exc:
            print(f"[hint-overlay] exit: {exc}", flush=True)


if __name__ == "__main__":
    Overlay().run()
