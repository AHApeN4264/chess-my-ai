"""Test-harness window management for screen E2E (Windows only).

Finds the board browser window, positions it on a free screen area,
brings it to the foreground and verifies the board points really hit it.
Never touches the user's other windows; the launcher window is never
moved (only detected as an occluder). All functions are no-ops with a
clear message outside test mode / off Windows.
"""
import ctypes
import os

SW_RESTORE = 9


def _user32():
    if os.name != "nt":
        return None
    try:
        return ctypes.WinDLL("user32", use_last_error=True)
    except Exception:
        return None


def enum_windows():
    user32 = _user32()
    if user32 is None:
        return []
    from ctypes import wintypes
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd, _):
        try:
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                rect = wintypes.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                found.append({"hwnd": int(hwnd), "title": buf.value,
                              "rect": (rect.left, rect.top, rect.right, rect.bottom)})
        except Exception:
            pass
        return True

    try:
        user32.EnumWindows(callback, 0)
    except Exception:
        return []
    return found


def find_window(title_substr):
    needle = str(title_substr or "").lower()
    for entry in enum_windows():
        if needle and needle in (entry["title"] or "").lower():
            return entry
    return None


def rects_overlap(first, second):
    try:
        return not (first[2] <= second[0] or second[2] <= first[0]
                    or first[3] <= second[1] or second[3] <= first[1])
    except Exception:
        return True


def setup_board_window(title_substr="ChessNNUE", rect=(1400, 200, 900, 1000)):
    """Position + foreground the board window for a test run.

    rect is (left, top, width, height). Returns (hwnd, ok, message).
    Moves ONLY the board window. Returns ok=False (never clicks) when
    the window is missing or board points do not hit it afterwards.
    """
    user32 = _user32()
    if user32 is None:
        return None, False, "window-setup requires Windows"
    entry = find_window(title_substr)
    if entry is None:
        return None, False, f"board window not found (title contains {title_substr!r})"
    hwnd = entry["hwnd"]
    left, top, width, height = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    try:
        user32.ShowWindow(hwnd, SW_RESTORE)
        user32.SetWindowPos(hwnd, -1, left, top, width, height, 0x0040)
        user32.SetWindowPos(hwnd, -2, left, top, width, height, 0x0040)
        user32.SetForegroundWindow(hwnd)
    except Exception as exc:
        return hwnd, False, f"window placement failed: {type(exc).__name__}"
    try:
        from screen_autoplay import hwnd_at_point
        bad = 0
        for frac in ((0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9)):
            x = left + int(width * frac[0])
            y = top + int(height * frac[1])
            if hwnd_at_point(x, y) != hwnd:
                bad += 1
        if bad:
            return hwnd, False, f"board window placed but {bad}/5 probe points miss it"
    except Exception as exc:
        return hwnd, False, f"board visibility probe failed: {type(exc).__name__}"
    occupant = None
    for other in enum_windows():
        if other["hwnd"] == hwnd:
            continue
        title = (other["title"] or "").lower()
        if "chess ai pro" in title and rects_overlap(
                other["rect"], (left, top, left + width, top + height)):
            occupant = other["title"]
    message = f"board window ready hwnd={hwnd} rect=({left},{top},{width},{height})"
    if occupant:
        message += f"; WARNING launcher overlaps board: {occupant!r} — move it aside"
    return hwnd, True, message
