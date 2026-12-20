"""SelfMoveVerifier (§1-6): proof that OUR OWN move really happened.

The ONLY source of truth is the VISUAL board state after the action —
a successful ``pyautogui.click()`` call proves NOTHING (§4).

Pipeline per move::

    BEFORE MOVE source=d2 destination=d4
    capture_before_move()
    execute_move()                      # the clicks
    [self-verify] waiting for board change
    detect_board_change()               # check 1..N, bounded
    verify_expected_change()            # d2 empty? d4 white pawn?
    reconstruct_position() + verify_move()
    [self-verify] MOVE CONFIRMED  ->  caller may WAIT FOR OPPONENT
    [self-verify] MOVE NOT CONFIRMED    ->  retry bounded
    [self-verify] MOVE FAILED           ->  NEVER wait for opponent
    BOARD CHANGED BUT MOVE NOT VERIFIED ->  caller must rescan, no auto-play

The verifier drives the player's vision methods; it owns no screen code.
"""

from __future__ import annotations

import time

import chess
import numpy as np

CONFIRMED = "CONFIRMED"
NOT_CONFIRMED = "NOT_CONFIRMED"
FAILED = "FAILED"
PARTIAL = "PARTIAL"  # board changed, but NOT our move


def piece_label(piece: chess.Piece | None) -> str:
    """Vision label for a piece (matches screen_vision LABELS)."""
    if piece is None:
        return "empty"
    base = {chess.PAWN: "P", chess.KNIGHT: "N", chess.BISHOP: "B",
            chess.ROOK: "R", chess.QUEEN: "Q", chess.KING: "K"}[
                piece.piece_type]
    return base if piece.color == chess.WHITE else base.lower()


def expected_changes(board_before: chess.Board,
                     move: chess.Move) -> dict[int, str]:
    """Squares that MUST change if `move` really lands on the board.

    Covers normal moves, captures, castling (king+rook), en passant
    (mover + captured pawn square) and promotions (new piece identity).
    """
    before = {sq: board_before.piece_at(sq) for sq in chess.SQUARES}
    probe = board_before.copy(stack=False)
    try:
        probe.push(move)
    except Exception:
        return {}
    after = {sq: probe.piece_at(sq) for sq in chess.SQUARES}
    return {sq: piece_label(after[sq]) for sq in chess.SQUARES
            if before[sq] != after[sq]}


class SelfMoveVerifier:
    def __init__(self, player, max_checks: int = 3,
                 change_timeout_s: float = 4.0):
        self.p = player
        self.max_checks = max(1, int(max_checks))
        self.change_timeout_s = max(1.0, float(change_timeout_s))

    # -- steps ---------------------------------------------------------
    def log(self, msg: str):
        self.p.log(f"[self-verify] {msg}")

    def capture_before_move(self):
        """Snapshot visual + logical state BEFORE the click (§1)."""
        try:
            frame = self.p._capture()
        except Exception as exc:
            raise RuntimeError(f"capture failed: {exc}")
        try:
            roi = self.p._board_roi_gray(frame)
        except Exception:
            roi = None
        return frame, roi

    def execute_move(self, move: chess.Move):
        self.log(f"executing click {move.uci()}")
        self.p._click_move(move)

    @staticmethod
    def _expected_cells_changed(roi_before, roi_after, expected_squares,
                                flipped=False) -> bool:
        try:
            before = np.asarray(roi_before)
            after = np.asarray(roi_after)
            if before.shape != (64, 64) or after.shape != (64, 64):
                return False
            changed = 0
            for square in expected_squares:
                file_no = chess.square_file(square)
                rank_no = chess.square_rank(square)
                if flipped:
                    col, row = 7 - file_no, rank_no
                else:
                    col, row = file_no, 7 - rank_no
                y0, x0 = row * 8, col * 8
                delta = np.abs(
                    before[y0:y0 + 8, x0:x0 + 8].astype(np.int16)
                    - after[y0:y0 + 8, x0:x0 + 8].astype(np.int16))
                if float(delta.mean()) >= 2.5:
                    changed += 1
            return changed >= min(2, len(expected_squares))
        except Exception:
            return False

    def detect_board_change(self, roi_before, timeout_s: float = None,
                            expected_squares=()):
        """Cheap ROI polling, bounded. Returns (frame, roi) or (None,None)."""
        timeout_s = self.change_timeout_s if timeout_s is None \
            else timeout_s
        t_end = time.monotonic() + timeout_s
        t_start = time.monotonic()
        next_note = t_start + 1.0
        checks = 0
        while time.monotonic() < t_end and not self.p.stop_event.is_set():
            checks += 1
            time.sleep(max(0.02, self.p.scan_interval))
            try:
                frame = self.p._capture()
                roi = self.p._board_roi_gray(frame)
            except Exception as exc:
                self.log(f"check {checks}: capture error "
                         f"({type(exc).__name__})")
                continue
            if (self.p._roi_changed(roi_before, roi)
                    or self._expected_cells_changed(
                        roi_before, roi, expected_squares,
                        bool(getattr(self.p, "flipped", False)))):
                self.log("board changed")
                # stabilization window before recognition
                time.sleep(0.03)
                try:
                    frame2 = self.p._capture()
                except Exception:
                    return frame, roi
                return frame2, self.p._board_roi_gray(frame2)
            now = time.monotonic()
            if now >= next_note:
                self.log(f"check {checks}: no change yet "
                         f"({now - t_start:.1f}s/{timeout_s:.0f}s)")
                next_note = now + 1.0
        return None, None

    def verify_expected_change(self, frame, board_before, move,
                               expected: dict[int, str]):
        """Reconstruct + compare every expected square (§1).

        Returns (status, details). The strongest proof is
        ``_diff_move(before, screen) == move``; per-square labels are the
        human-readable evidence (``d2 empty``, ``d4 white pawn``).
        """
        try:
            rec = self.p._reconstruct(frame, board_before.turn)
        except Exception as exc:
            return NOT_CONFIRMED, [f"reconstruct error: {exc}"]
        if rec is None or rec.board is None:
            return NOT_CONFIRMED, [
                f"reconstruct failed ({rec.method if rec else 'no-vision'})"]
        try:
            dm, status = self.p._diff_move(board_before, rec.board)
        except Exception as exc:
            return NOT_CONFIRMED, [f"diff error: {exc}"]
        details = []
        screen_map = {sq: rec.board.piece_at(sq) for sq in expected}
        ok_count = 0
        for sq, want in sorted(expected.items()):
            got = piece_label(screen_map.get(sq))
            name = chess.square_name(sq)
            if got == want:
                ok_count += 1
                if want == "empty":
                    details.append(f"{name} empty")
                else:
                    color = "white" if want.isupper() else "black"
                    pname = {"p": "pawn", "n": "knight", "b": "bishop",
                             "r": "rook", "q": "queen",
                             "k": "king"}[want.lower()]
                    details.append(f"{name} {color} {pname}")
            else:
                details.append(f"{name} MISMATCH want={want} got={got}")
        if status == "single" and dm == move and ok_count == len(expected):
            return CONFIRMED, details
        if status == "same":
            return NOT_CONFIRMED, ["board unchanged"] + details
        # Board changed, but NOT into our move (§3).
        return PARTIAL, [f"BOARD CHANGED BUT MOVE NOT VERIFIED "
                         f"(diff={status} "
                         f"{dm.uci() if dm else None})"] + details

    # -- full run ------------------------------------------------------
    def run(self, move: chess.Move, board_before: chess.Board) -> str:
        """Execute + verify with bounded retries (§2).

        Returns CONFIRMED | PARTIAL | FAILED. Only CONFIRMED allows the
        caller to enter WAITING FOR OPPONENT (§5-6, §73).
        """
        try:
            expected = expected_changes(board_before, move)
        except Exception as exc:
            self.log(f"MOVE NOT CONFIRMED (expected-change error: {exc})")
            return FAILED
        if not expected:
            self.log("MOVE NOT CONFIRMED (cannot compute expected change)")
            return FAILED
        self.log(f"BEFORE MOVE source={chess.square_name(move.from_square)} "
                 f"destination={chess.square_name(move.to_square)}")
        if self.p.stop_event.is_set():
            return FAILED
        frame_before, roi_baseline = self.capture_before_move()
        _ = frame_before
        self.execute_move(move)
        self.log("waiting for board change")
        observation_timeout = self.change_timeout_s / self.max_checks
        for observation in range(1, self.max_checks + 1):
            if self.p.stop_event.is_set():
                return FAILED
            frame, roi = self.detect_board_change(
                roi_baseline, timeout_s=observation_timeout,
                expected_squares=tuple(expected))
            if frame is None:
                try:
                    frame = self.p._capture()
                    roi = self.p._board_roi_gray(frame)
                except Exception as exc:
                    self.log(f"observation {observation}/"
                             f"{self.max_checks}: capture error "
                             f"({type(exc).__name__})")
                    continue
            status, details = self.verify_expected_change(
                frame, board_before, move, expected)
            for detail in details:
                self.log(detail)
            if status == CONFIRMED:
                self.log("MOVE CONFIRMED")
                return CONFIRMED
            if status == PARTIAL:
                return PARTIAL
            if details and details[0] == "board unchanged":
                roi_baseline = roi
            self.log(f"MOVE NOT CONFIRMED (observation {observation}/"
                     f"{self.max_checks}; no input retransmission)")
        self.log("MOVE FAILED (screen transition was not proven; "
                 "input was not retransmitted)")
        return FAILED
