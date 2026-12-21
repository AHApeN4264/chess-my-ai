"""Hint arrow overlay: draws the engine's best move on screen, never clicks.

Reads data/autoplay/hint.json (written atomically by screen_autoplay in
hint mode) and renders a fullscreen click-through arrow from -> to.
Terminate the process to hide (the launcher does this on Stop).
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import tkinter as tk
import chess

ROOT = Path(__file__).resolve().parents[1]
_configured_hint_file = str(os.environ.get("CHESS_HINT_FILE", "") or "").strip()
HINT_FILE = (
    Path(_configured_hint_file).expanduser() if _configured_hint_file else
    ROOT / "data" / "autoplay" / "hints" / "hint.json")
if not HINT_FILE.is_absolute():
    HINT_FILE = ROOT / HINT_FILE
POLL_MS = 20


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


def _board_window_visible(hwnd, visible_region=None):
    if not hwnd or os.name != "nt":
        return True
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        handle = wintypes.HWND(int(hwnd))
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        user32.GetWindowRect.argtypes = [wintypes.HWND,
                                         ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowRect.restype = wintypes.BOOL
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
        if (not user32.IsWindow(handle) or not user32.IsWindowVisible(handle)
                or user32.IsIconic(handle)):
            return False
        board_rect = wintypes.RECT()
        if not user32.GetWindowRect(handle, ctypes.byref(board_rect)):
            return True
        try:
            region = [int(value) for value in visible_region]
            if len(region) == 4:
                left, top, right, bottom = region
                if (right > left and bottom > top
                        and right > board_rect.left
                        and left < board_rect.right
                        and bottom > board_rect.top
                        and top < board_rect.bottom):
                    board_rect = wintypes.RECT(left, top, right, bottom)
        except (TypeError, ValueError):
            pass
        virtual_left = user32.GetSystemMetrics(76)
        virtual_top = user32.GetSystemMetrics(77)
        virtual_right = virtual_left + user32.GetSystemMetrics(78)
        virtual_bottom = virtual_top + user32.GetSystemMetrics(79)
        if not (board_rect.right > virtual_left
                and board_rect.left < virtual_right
                and board_rect.bottom > virtual_top
                and board_rect.top < virtual_bottom):
            return False
        try:
            get_style = user32.GetWindowLongPtrW
        except AttributeError:
            get_style = user32.GetWindowLongW
        get_style.argtypes = [wintypes.HWND, ctypes.c_int]
        get_style.restype = ctypes.c_ssize_t
        windows = []
        board_found = False

        callback_type = ctypes.WINFUNCTYPE(
            wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        @callback_type
        def visit(candidate, _data):
            nonlocal board_found
            candidate_value = int(
                ctypes.cast(candidate, ctypes.c_void_p).value or 0)
            if candidate_value == int(hwnd):
                board_found = True
                return False
            if (not candidate_value or not user32.IsWindowVisible(candidate)
                    or user32.IsIconic(candidate)):
                return True
            if get_style(candidate, -20) & 0x20:
                return True
            candidate_rect = wintypes.RECT()
            if user32.GetWindowRect(candidate, ctypes.byref(candidate_rect)):
                if (candidate_rect.right > board_rect.left
                        and candidate_rect.left < board_rect.right
                        and candidate_rect.bottom > board_rect.top
                        and candidate_rect.top < board_rect.bottom):
                    windows.append(candidate_value)
                    return False
            return True

        user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL
        user32.EnumWindows(visit, 0)
        return board_found and not windows
    except (AttributeError, OSError, TypeError, ValueError):
        return True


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
        self._parent_handle = self._open_parent_handle()
        self._last_key = None
        self._last_board_hwnd = 0
        self._window_shown = False
        self._board_hidden_at = None
        self.root.withdraw()

    def _set_overlay_visible(self, visible):
        visible = bool(visible)
        if getattr(self, "_window_shown", None) == visible:
            return
        method = getattr(self.root, "deiconify" if visible else "withdraw", None)
        if callable(method):
            try:
                method()
                if visible:
                    self.root.attributes("-topmost", True)
            except Exception:
                pass
        self._window_shown = visible

    def _fresh_hint_after_board_return(self, hint, board_visible):
        if not board_visible:
            if self._board_hidden_at is None:
                self._board_hidden_at = time.time()
            return hint
        if (self._board_hidden_at is None or not isinstance(hint, dict)
                or hint.get("kind") in ("review", "review_status")):
            return hint
        try:
            if float(hint.get("ts") or 0.0) < self._board_hidden_at:
                return None
        except (TypeError, ValueError):
            return None
        self._board_hidden_at = None
        return hint

    @staticmethod
    def _open_parent_handle():
        try:
            parent_pid = int(os.environ.get("CHESS_OVERLAY_PARENT_PID", "0"))
        except (TypeError, ValueError):
            return None
        if parent_pid <= 0 or os.name != "nt":
            return None
        try:
            import ctypes
            from ctypes import wintypes
            kernel32 = ctypes.windll.kernel32
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL,
                                             wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            handle = kernel32.OpenProcess(0x00100000, False, parent_pid)
            return handle or False
        except (AttributeError, OSError):
            return False

    def _parent_is_alive(self):
        handle = getattr(self, "_parent_handle", None)
        if handle is None:
            return True
        if handle is False:
            return False
        try:
            import ctypes
            from ctypes import wintypes
            kernel32 = ctypes.windll.kernel32
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE,
                                                     wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            return kernel32.WaitForSingleObject(handle, 0) == 0x102
        except (AttributeError, OSError):
            return False

    def _close_parent_handle(self):
        handle = getattr(self, "_parent_handle", None)
        self._parent_handle = None
        if handle not in (None, False):
            try:
                import ctypes
                from ctypes import wintypes
                kernel32 = ctypes.windll.kernel32
                kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
                kernel32.CloseHandle.restype = wintypes.BOOL
                kernel32.CloseHandle(handle)
            except (AttributeError, OSError):
                pass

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

    @staticmethod
    def _alternative_arrow(c, x1, y1, x2, y2, width, color):
        dx, dy = x2 - x1, y2 - y1
        distance = math.hypot(dx, dy)
        if distance < 1:
            return
        ux, uy = dx / distance, dy / distance
        length = min(34.0, max(14.0, distance * 0.20))
        bx, by = x2 - ux * length, y2 - uy * length
        half = max(6.0, width * 1.8)
        c.create_line(x1, y1, bx, by, fill="black", width=width + 3, dash=(6, 5))
        c.create_line(x1, y1, bx, by, fill=color, width=width, dash=(6, 5))
        c.create_polygon(x2, y2, bx - uy * half, by + ux * half,
                         bx + uy * half, by - ux * half,
                         fill="", outline=color, width=2)

    @staticmethod
    def _prediction_arrows(h):
        try:
            position = chess.Board(str(h.get("fen") or ""))
            if h.get("prediction_status"):
                return []
            if chess.Move.from_uci(str(h.get("uci"))) not in position.legal_moves:
                return []
            candidates = [h.get("uci")]
            seen_uci = {str(h.get("uci") or "")}
            for row in list(h.get("alternatives") or []):
                if not isinstance(row, dict):
                    continue
                uci = str(row.get("uci") or "")
                if not uci or uci in seen_uci:
                    continue
                seen_uci.add(uci)
                candidates.append(uci)
                if len(candidates) >= 4:
                    break
            arrows = []
            seen = set()
            for uci in candidates:
                try:
                    move = chess.Move.from_uci(str(uci))
                    if move not in position.legal_moves:
                        continue
                    centers = Overlay._square_center(uci, h.get("board"), bool(h.get("flipped")))
                    key = (move.from_square, move.to_square)
                    if centers is not None and key not in seen:
                        seen.add(key)
                        arrows.append((len(arrows), centers))
                except (ValueError, TypeError):
                    continue
            return arrows
        except (ValueError, TypeError):
            return []

    @staticmethod
    def _opponent_worst_arrows(h):
        try:
            position = chess.Board(str(h.get("fen") or ""))
            if h.get("prediction_status") or h.get("prediction_provisional"):
                return []
            arrows = []
            seen = set()
            rows = list(h.get("opponent_worst_moves") or [])
            for row in rows[:2]:
                if not isinstance(row, dict):
                    continue
                try:
                    uci = str(row.get("uci") or "")
                    move = chess.Move.from_uci(uci)
                    key = (move.from_square, move.to_square)
                    if move in position.legal_moves and key not in seen:
                        centers = Overlay._square_center(
                            uci, h.get("board"), bool(h.get("flipped")))
                        if centers is not None:
                            arrows.append((uci, centers))
                            seen.add(key)
                except (ValueError, TypeError):
                    continue
            return arrows
        except (ValueError, TypeError):
            return []

    @staticmethod
    def _confidence_palette(h):
        if h.get("kind") == "opponent_prediction":
            return ("#58b9ff", "#4ca4e8", "#3987c9", "#2f6798")
        level = str(h.get("confidence_level") or "").strip().lower()
        try:
            confidence = float(h.get("confidence"))
        except (TypeError, ValueError):
            confidence = None
        confident = (
            level in ("confident", "high", "engine", "verified")
            or (confidence is not None and confidence >= 0.75)
            or (not level and confidence is None
                and not bool(h.get("provisional"))))
        if bool(h.get("provisional") or h.get("prediction_provisional")):
            confident = False
        if confident:
            return ("#2bff4d", "#73d980", "#55ad68", "#397b4a")
        return ("#ffd23f", "#e9bd48", "#c99f34", "#a78126")

    def _draw(self, h):
        c = self.canvas
        c.delete("all")
        prediction_only = h.get("kind") == "opponent_prediction"
        if not prediction_only and h.get("fen"):
            try:
                position = chess.Board(str(h["fen"]))
                if chess.Move.from_uci(str(h.get("uci"))) not in position.legal_moves:
                    return
            except (KeyError, ValueError, TypeError):
                return
        centers = self._square_center(
            h.get("uci"), h.get("board"), bool(h.get("flipped", False)))
        if centers is not None:
            (fx, fy), (tx, ty) = centers
            if h.get("piece_center"):
                try:
                    fx, fy = map(float, h["from"])
                except (KeyError, TypeError, ValueError):
                    pass
        else:
            try:
                fx, fy = float(h["from"][0]), float(h["from"][1])
                tx, ty = float(h["to"][0]), float(h["to"][1])
            except (KeyError, TypeError, ValueError, IndexError):
                if not prediction_only:
                    return
                fx = fy = tx = ty = None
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
            colors = self._confidence_palette(h)
            worst_arrows = self._opponent_worst_arrows(h)
            worst_centers = {centers for _, centers in worst_arrows}
            for rank, centers in reversed(self._prediction_arrows(h)):
                if centers in worst_centers:
                    continue
                start, end = centers
                if rank == 0 and h.get("piece_center"):
                    try:
                        start = tuple(map(float, h["from"]))
                    except (KeyError, TypeError, ValueError):
                        pass
                ax, ay = self._scale_xy(*start, h)
                bx, by = self._scale_xy(*end, h)
                width = max(5.0, w * 0.85) if rank == 0 else max(2.5, w * (0.55 - rank * 0.06))
                if rank == 0:
                    self._arrow(c, ax, ay, bx, by, width, colors[rank], outline="black")
                    r = width * 1.5
                    c.create_oval(ax - r, ay - r, ax + r, ay + r,
                                  outline=colors[rank], width=max(2.0, width * 0.35))
                else:
                    self._alternative_arrow(c, ax, ay, bx, by, width, colors[rank])
            for rank, (_, centers) in enumerate(worst_arrows):
                start, end = centers
                ax, ay = self._scale_xy(*start, h)
                bx, by = self._scale_xy(*end, h)
                width = max(5.0, w * 0.78) if rank == 0 else max(3.0, w * 0.62)
                if rank == 0:
                    self._arrow(c, ax, ay, bx, by, width, "#bd79f5", outline="black")
                else:
                    self._alternative_arrow(c, ax, ay, bx, by, width, "#bd79f5")
            return
        move_color = self._confidence_palette(h)[0]
        # FROM square highlight: big ring so the source square is obvious.
        r = w * 1.6
        c.create_oval(x1 - r, y1 - r, x1 + r, y1 + r,
                      outline=move_color, width=max(3.0, w * 0.35))
        c.create_oval(x1 - w / 2.0, y1 - w / 2.0, x1 + w / 2.0,
                      y1 + w / 2.0, fill=move_color, outline="black",
                      width=2)
        # Expected opponent reply first (underneath), colored by confidence.
        try:
            pf, pt = h.get("ponder_from"), h.get("ponder_to")
            ponder_centers = self._square_center(
                h.get("ponder_uci"), h.get("board"), bool(h.get("flipped", False)))
            if ponder_centers is not None:
                pf, pt = ponder_centers
            if pf and pt:
                confidence_payload = {
                    "kind": "opponent_prediction",
                    "confidence_level": h.get("ponder_confidence_level"),
                    "confidence": h.get("ponder_confidence"),
                    "provisional": h.get("ponder_prediction_provisional", True),
                }
                px1, py1 = self._scale_xy(float(pf[0]), float(pf[1]), h)
                px2, py2 = self._scale_xy(float(pt[0]), float(pt[1]), h)
                self._arrow(c, px1, py1, px2, py2,
                            max(3.0, w * 0.38),
                            self._confidence_palette(confidence_payload)[0])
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

    @staticmethod
    def _board_visible(h):
        try:
            hwnd = int(h.get("board_hwnd") or 0)
        except (AttributeError, TypeError, ValueError):
            return True
        if hwnd <= 0 or os.name != "nt":
            return True
        return _board_window_visible(hwnd, h.get("board"))

    def _tick(self):
        if not self._parent_is_alive():
            self._close_parent_handle()
            try:
                self.root.destroy()
            except Exception:
                pass
            return
        try:
            h = self._read_hint()
            visibility_check = getattr(self, "_review_board_visible", None)
            board_handle = 0
            if isinstance(h, dict):
                try:
                    board_handle = int(h.get("board_hwnd") or 0)
                except (TypeError, ValueError):
                    board_handle = 0
                if board_handle > 0:
                    self._last_board_hwnd = board_handle
                elif int(getattr(self, "_last_board_hwnd", 0) or 0) > 0:
                    board_handle = int(self._last_board_hwnd)
                    h = dict(h, board_hwnd=board_handle)
                if (h.get("kind") in ("review", "review_status")
                        and callable(visibility_check)):
                    board_visible = bool(visibility_check(h))
                else:
                    board_visible = bool(self._board_visible(h))
            else:
                board_handle = int(getattr(self, "_last_board_hwnd", 0) or 0)
                board_visible = (bool(self._board_visible(
                    {"board_hwnd": board_handle})) if board_handle > 0 else False)
            h = self._fresh_hint_after_board_return(h, board_visible)
            self._set_overlay_visible(board_visible)
            if h and not board_visible:
                if self._last_key is not None:
                    self.canvas.delete("all")
                self._last_key = None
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
                            h.get("depth"), tuple(h.get("board") or ()), h.get("flipped"),
                            tuple(str(row.get("uci") or "")
                                  for row in list(h.get("opponent_worst_moves") or [])[:2]
                                  if isinstance(row, dict)),
                            tuple(str(row.get("uci") or row.get("san") or "")
                                  for row in list(h.get("alternatives") or [])[:3]
                                  if isinstance(row, dict)))
                    elif h.get("kind") in ("review", "review_status"):
                        key = (h.get("kind"), h.get("status"), h.get("fen"),
                               h.get("played_uci"), h.get("best_uci"), h.get("rating"),
                               h.get("category"), h.get("detail"), h.get("better_line"),
                               tuple(h.get("board") or ()), h.get("flipped"),
                               h.get("visible", True), h.get("board_hwnd"))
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
        finally:
            self._close_parent_handle()


class ReviewOverlay(Overlay):
    def _read_hint(self):
        try:
            path = Path(os.environ["CHESS_REVIEW_FILE"])
            return json.loads(path.read_text(encoding="utf-8"))
        except (KeyError, OSError, ValueError):
            return None

    @staticmethod
    def _review_board_visible(h):
        if h.get("visible") is False:
            return False
        try:
            hwnd = int(h.get("board_hwnd") or 0)
        except (TypeError, ValueError):
            return True
        if hwnd <= 0 or os.name != "nt":
            return True
        return _board_window_visible(hwnd, h.get("board"))

    def _draw(self, h):
        self.canvas.delete("all")
        if not self._review_board_visible(h):
            return
        if h.get("kind") == "review_status":
            try:
                left, top, right, _bottom = [float(value) for value in h["board"]]
                lx, board_top = self._scale_xy(left, top, h)
                rx, _ = self._scale_xy(right, top, h)
                width = max(220.0, rx - lx)
                center_x = (lx + rx) / 2.0
                top_y = max(8.0, board_top - 70.0)
                box_width = min(620.0, width)
                self.canvas.create_rectangle(
                    center_x - box_width / 2.0, top_y,
                    center_x + box_width / 2.0, top_y + 58.0,
                    fill="#171717", outline="#d4b575", width=2)
                self.canvas.create_text(
                    center_x, top_y + 17.0, text="Судья · наблюдение партии",
                    fill="#e5c88d", font=("Segoe UI", 12, "bold"),
                    width=box_width - 18, justify="center")
                self.canvas.create_text(
                    center_x, top_y + 40.0,
                    text=str(h.get("status") or "Судья подключён"),
                    fill="#efede8", font=("Segoe UI", 10),
                    width=box_width - 18, justify="center")
                return
            except (KeyError, TypeError, ValueError):
                return
        try:
            board = chess.Board(h["fen"])
            played = chess.Move.from_uci(h["played_uci"])
            best = chess.Move.from_uci(h["best_uci"])
            if played not in board.legal_moves or best not in board.legal_moves:
                return
            moves = [(best, "#ff5555")] if best != played else []
            for move, color in moves:
                centers = self._square_center(move.uci(), h["board"], h["flipped"])
                if centers is None:
                    continue
                start, end = centers
                x1, y1 = self._scale_xy(*start, h)
                x2, y2 = self._scale_xy(*end, h)
                self._arrow(self.canvas, x1, y1, x2, y2, 8, color, "black")
            left, top, right, _bottom = [float(value) for value in h["board"]]
            lx, board_top = self._scale_xy(left, top, h)
            rx, _ = self._scale_xy(right, top, h)
            width = max(220.0, rx - lx)
            center_x = (lx + rx) / 2.0
            top_y = max(8.0, board_top - 80.0)
            rating = int(h.get("rating", 0))
            category = str(h.get("category") or "Оценка")
            headline = f"Судья: {rating}/10 · {category}"
            better = str(h.get("better_line") or "")
            detail = str(h.get("detail") or "")
            second = f"Лучше: {better}" if better else detail
            box_width = min(620.0, width)
            self.canvas.create_rectangle(
                center_x - box_width / 2.0, top_y,
                center_x + box_width / 2.0, top_y + 68.0,
                fill="#171717", outline="#d4b575", width=2)
            self.canvas.create_text(
                center_x, top_y + 15.0, text=headline, fill="#e5c88d",
                font=("Segoe UI", 13, "bold"), width=box_width - 18,
                justify="center")
            self.canvas.create_text(
                center_x, top_y + 37.0, text=second, fill="#efede8",
                font=("Segoe UI", 10), width=box_width - 18,
                justify="center")
            status = str(h.get("status") or "")
            if status:
                self.canvas.create_text(
                    center_x, top_y + 56.0, text=status, fill="#b9c2c9",
                    font=("Segoe UI", 9), width=box_width - 18,
                    justify="center")
        except (KeyError, ValueError, TypeError):
            return


if __name__ == "__main__":
    (ReviewOverlay() if "--review" in sys.argv else Overlay()).run()
