"""Screen vision: real piece recognition + board reconstruction (P0-6..11).

Pipeline (P0-7):
    screen -> board detection -> orientation -> piece recognition
    -> FEN/Board -> legality validation -> side to move -> V8 analysis
    -> click -> wait for visual change -> reconstruct again.

Recognition design (P0-6) — 12 piece classes + empty:
- per-square handcrafted features (edge energy, ink coverage, relative
  brightness, symmetry, Hu moments) — theme-independent;
- session prototype library: if the first stable frame is the standard
  starting array (verified by occupancy), every square is LABELLED and
  prototypes are learned with confidence 1.0 (template/profile-based);
  otherwise color falls back to brightness sign and type to
  within-color ink-coverage ranking (confidence 0.4-0.6);
- every classification carries a confidence score; a square is only
  trusted after multi-frame confirmation (same label K times);
- move-delta reconciliation (gradient diff) stays ONLY as a secondary
  cross-check, never the primary source.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import chess
from screen_authority import material_verdict
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# square features

FEAT_LEN = 12
CROP_PX = 40


def square_features(crop_bgr: np.ndarray,
                    baseline: float) -> tuple[np.ndarray, float, float]:
    """Handcrafted feature vector for one square crop (BGR, ~square size).

    Returns (features[12], edge_energy, rel_brightness).
    """
    try:
        g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    except Exception:
        g = np.asarray(crop_bgr, dtype=np.float32)
        if g.ndim == 3:
            g = g.mean(axis=2)
    g = cv2.resize(g, (CROP_PX, CROP_PX), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    energy = float(mag.mean())
    mean_b = float(g.mean())
    rel = mean_b - baseline
    dev = np.abs(g - baseline)
    thr = max(12.0, float(np.median(dev)) * 1.5)
    ink = (dev > thr).astype(np.float32)
    coverage = float(ink.mean())
    dark_frac = float(((g < baseline - thr)).mean())
    # symmetry: horizontal mirror correlation of the ink mask
    mir = ink[:, ::-1]
    sym = float((ink * mir).sum() / max(1.0, ink.sum()))
    # Hu moments of the ink mask (shape descriptor)
    try:
        mom = cv2.moments((ink * 255).astype(np.uint8))
        hu = cv2.HuMoments(mom).flatten()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
        hu = np.clip(hu, -12, 12) / 12.0
    except Exception:
        hu = np.zeros(7, dtype=np.float32)
    feats = np.array(
        [min(1.0, energy / 60.0), min(1.0, coverage * 3.0),
         min(1.0, dark_frac * 3.0), float(np.clip(rel / 60.0, -1, 1)),
         sym, float(hu[0]), float(hu[1]), float(hu[2]),
         float(hu[3]), float(hu[4]), float(hu[5]), float(hu[6])],
        dtype=np.float32)
    return feats, energy, rel


# ---------------------------------------------------------------------------
# piece recognizer with session prototypes

LABELS = ["empty",
          "P", "N", "B", "R", "Q", "K",
          "p", "n", "b", "r", "q", "k"]

START_ARRAY = {
    # (file, rank) -> label for the standard starting position
    **{f: "P" for f in range(8)},
    **{f: "p" for f in range(8)},
}
for _f, _p in ((0, "R"), (7, "R"), (1, "N"), (6, "N"),
               (2, "B"), (5, "B"), (3, "Q"), (4, "K")):
    START_ARRAY[(_f, 0)] = _p
    START_ARRAY[(_f, 1)] = "P"
for _f, _p in ((0, "r"), (7, "r"), (1, "n"), (6, "n"),
               (2, "b"), (5, "b"), (3, "q"), (4, "k")):
    START_ARRAY[(_f, 7)] = _p
    START_ARRAY[(_f, 6)] = "p"


@dataclass
class SquareVerdict:
    label: str
    confidence: float
    confirmed: bool
    stable_frames: int = 0
    ambiguity_reason: str | None = None


class PieceRecognizer:
    """12-class + empty recognizer with confidence + confirmation."""

    def __init__(self, confirm_frames: int = 3):
        self.prototypes: dict[str, np.ndarray] = {}
        self.proto_weight: dict[str, float] = {}
        self.calibrated_startpos = False
        self.confirm_frames = max(2, int(confirm_frames))
        self._history: dict[int, deque] = {}
        self._last_capture_seq = None
        self.empty_energy_thr: float | None = None
        self.image_prototypes = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_history", None)
        state.pop("_last_capture_seq", None)
        state.pop("_image_distance_cache", None)
        return state

    def __setstate__(self, state):
        if not isinstance(state, dict):
            raise TypeError("PieceRecognizer state must be a dict")
        self.__dict__.update(state)
        self.__dict__.setdefault("prototypes", {})
        self.__dict__.setdefault("proto_weight", {})
        self.__dict__.setdefault("calibrated_startpos", False)
        self.__dict__.setdefault("confirm_frames", 3)
        self.confirm_frames = max(2, int(self.confirm_frames))
        self.__dict__.setdefault("empty_energy_thr", None)
        self.__dict__.setdefault("image_prototypes", {})
        self.reset_temporal_history()
        self._image_distance_cache = None

    def reset_temporal_history(self):
        self._history = {}
        self._last_capture_seq = None

    def calibrate_startpos(self, feats: dict[int, np.ndarray],
                           energies: dict[int, float],
                           flipped: bool, images=None) -> bool:
        return self._calibrate_position(feats, energies, chess.Board(), images)

    def calibrate_opening(self, feats, energies, board, images=None) -> bool:
        try:
            if (not isinstance(board, chess.Board) or not board.is_valid()
                    or len(board.move_stack) > 1 or board.root().fen() != chess.Board().fen()):
                return False
            return self._calibrate_position(feats, energies, board, images,
                                            allow_image_separation=True)
        except Exception:
            return False

    def calibrate_image_templates(self, templates) -> bool:
        try:
            if not isinstance(templates, dict) or set(templates) != set(LABELS):
                return False
            staged = {}
            for label in LABELS:
                values = np.asarray(templates[label], dtype=np.float32)
                if (values.ndim != 3 or len(values) == 0
                        or values.shape[1:] != (40, 40)
                        or len(values) > 64 or not np.isfinite(values).all()):
                    return False
                staged[label] = [value.copy() for value in values]
            self.image_prototypes = staged
            self.prototypes = {label: np.zeros(FEAT_LEN, dtype=np.float32)
                               for label in LABELS if label != "empty"}
            self.proto_weight = {label: 1.0 for label in self.prototypes}
            self.empty_energy_thr = None
            self.reset_temporal_history()
            self._image_distance_cache = None
            self.calibrated_startpos = True
            return True
        except Exception:
            return False

    def _calibrate_position(self, feats, energies, board, images,
                            allow_image_separation=False) -> bool:
        try:
            if set(feats) != set(chess.SQUARES) or set(energies) != set(chess.SQUARES):
                return False
            if any(np.asarray(vec).shape != (FEAT_LEN,) or not np.isfinite(vec).all()
                   for vec in feats.values()):
                return False
            if any(not np.isfinite(value) or value < 0 for value in energies.values()):
                return False
            empty_energies = [energies[s] for s in chess.SQUARES
                              if board.piece_at(s) is None]
            piece_energies = [energies[s] for s in chess.SQUARES
                              if board.piece_at(s) is not None]
            if (not empty_energies or not piece_energies
                    or {p.symbol() for p in board.piece_map().values()} != set(LABELS) - {"empty"}):
                return False
            empty_ceiling = float(max(empty_energies))
            piece_floor = float(min(piece_energies))
            staged = PieceRecognizer(confirm_frames=self.confirm_frames)
            if images is not None:
                if set(images) != set(chess.SQUARES) or any(
                        np.asarray(a).ndim != 2 or not np.isfinite(a).all()
                        for a in images.values()):
                    return False
                for square, arr in images.items():
                    pc = board.piece_at(square)
                    label = pc.symbol() if pc else "empty"
                    staged.image_prototypes.setdefault(label, []).append(
                        np.asarray(arr, dtype=np.float32).copy())
            if piece_floor <= empty_ceiling:
                if not allow_image_separation or images is None:
                    return False
                image_empty = [float(np.std(images[s])) for s in chess.SQUARES
                               if board.piece_at(s) is None]
                image_pieces = [float(np.std(images[s])) for s in chess.SQUARES
                                if board.piece_at(s) is not None]
                if min(image_pieces) <= max(image_empty) + 2.0:
                    return False
            for sq, vec in feats.items():
                piece = board.piece_at(sq)
                if piece is not None:
                    staged._learn(piece.symbol(), vec, w=1.0)
            self.prototypes = staged.prototypes
            self.proto_weight = staged.proto_weight
            self.image_prototypes = staged.image_prototypes
            self.reset_temporal_history()
            self.empty_energy_thr = ((empty_ceiling + piece_floor) * 0.5
                                     if piece_floor > empty_ceiling else None)
            self.calibrated_startpos = True
            return True
        except Exception:
            return False

    def _learn(self, label: str, vec: np.ndarray, w: float = 1.0):
        vec = np.asarray(vec, dtype=np.float32)
        if label in self.prototypes:
            old_w = self.proto_weight.get(label, 1.0)
            tot = old_w + w
            self.prototypes[label] = (
                self.prototypes[label] * (old_w / tot) + vec * (w / tot))
            self.proto_weight[label] = tot
        else:
            self.prototypes[label] = vec.copy()
            self.proto_weight[label] = w

    # -- occupancy ------------------------------------------------------
    def is_empty(self, energy: float, energies_all: list[float]) -> bool:
        if self.empty_energy_thr is not None:
            return energy < self.empty_energy_thr
        if not energies_all:
            return energy < 4.0
        s = sorted(energies_all)
        return energy < s[len(s) // 4] * 1.4

    # -- classification -------------------------------------------------
    def classify(self, feats: dict[int, np.ndarray],
                 energies: dict[int, float],
                 rels: dict[int, float], images=None,
                 capture_seq=None) -> dict[int, SquareVerdict]:
        out: dict[int, SquareVerdict] = {}
        all_e = list(energies.values())
        try:
            complete = (len(feats) == 64 and len(energies) == 64
                        and set(feats) == set(energies)
                        and all(np.asarray(vec).shape == (FEAT_LEN,)
                                and np.isfinite(vec).all()
                                for vec in feats.values())
                        and all(np.isfinite(value) and value >= 0
                                for value in energies.values()))
        except Exception:
            complete = False
        calibrated = self.calibrated_startpos and len(self.prototypes) >= 12
        if not complete:
            for sq in feats:
                out[sq] = SquareVerdict("unknown", 0.0, False, 0,
                                         "incomplete-feature-map")
        elif calibrated:
            for sq, vec in feats.items():
                shape = self._nearest_image(images.get(sq)) if images is not None else None
                if shape is not None:
                    lab, conf = shape
                elif self.is_empty(energies[sq], all_e):
                    lab, conf = "empty", 0.9
                else:
                    lab, conf = self._nearest(vec)
                out[sq] = SquareVerdict(lab, conf, False)
        else:
            occ = {s for s in feats if not self.is_empty(energies[s], all_e)}
            for sq in feats:
                if sq not in occ:
                    out[sq] = SquareVerdict("empty", 0.45, False, 0,
                                             "uncalibrated-occupancy")
                else:
                    out[sq] = SquareVerdict("unknown", 0.0, False, 0,
                                             "piece-types-not-calibrated")
        append_history = True
        if capture_seq is not None:
            try:
                sequence = int(capture_seq)
                append_history = sequence != self._last_capture_seq
                if append_history:
                    self._last_capture_seq = sequence
            except (TypeError, ValueError):
                append_history = False
        for sq, v in out.items():
            hist = self._history.setdefault(sq, deque(maxlen=self.confirm_frames))
            if append_history:
                hist.append(v.label)
            stable_frames = 0
            for previous in reversed(hist):
                if previous != v.label:
                    break
                stable_frames += 1
            v.stable_frames = stable_frames
            if v.label == "unknown":
                continue
            if not calibrated:
                continue
            if v.confidence < 0.75:
                v.ambiguity_reason = "low-confidence"
            elif stable_frames < self.confirm_frames:
                v.ambiguity_reason = "stability-pending"
            else:
                v.confirmed = True
                v.ambiguity_reason = None
        return out

    def _nearest_image(self, image):
        bank = getattr(self, "image_prototypes", {})
        if image is None or set(bank) != set(LABELS):
            return None
        a = np.asarray(image, dtype=np.float32)
        if a.ndim != 2 or not np.isfinite(a).all():
            return None
        key = (a.shape, tuple((label, tuple(id(proto) for proto in prototypes))
                              for label, prototypes in bank.items()))
        cached = getattr(self, "_image_distance_cache", None)
        if cached is None or cached[0] != key:
            arrays, labels, starts = [], [], []
            for label, prototypes in bank.items():
                compatible = [np.asarray(proto, dtype=np.float32) for proto in prototypes
                              if np.asarray(proto).shape == a.shape]
                if not compatible:
                    return None
                starts.append(len(arrays))
                labels.append(label)
                arrays.extend(compatible)
            cached = (key, np.stack(arrays), labels, np.asarray(starts))
            self._image_distance_cache = cached
        distances = np.mean(np.abs(cached[1] - a), axis=(1, 2))
        minima = np.minimum.reduceat(distances, cached[3])
        ranked = [(float(distance), label) for distance, label in zip(minima, cached[2])]
        ranked.sort()
        distance, label = ranked[0]
        margin = ranked[1][0] - distance
        confidence = min(0.99, max(0.35, 0.65 + 0.35 * margin / max(1.0, ranked[1][0])))
        if distance > 28.0:
            confidence = min(confidence, 0.45)
        return label, confidence

    def _nearest(self, vec: np.ndarray) -> tuple[str, float]:
        best, best_d, second = "empty", 1e9, 1e9
        for lab, proto in self.prototypes.items():
            d = float(np.linalg.norm(vec - proto))
            if d < best_d:
                second, best_d, best = best_d, d, lab
            elif d < second:
                second = d
        margin = second - best_d
        conf = float(min(0.99, max(0.35, 0.55 + margin * 2.0)))
        return best, conf

    def confirm_all(self, verdicts: dict[int, SquareVerdict]) -> bool:
        return (len(verdicts) == 64
                and all(v.confirmed for v in verdicts.values()))


# ---------------------------------------------------------------------------
# board reconstruction

LABEL_TO_PIECE = {
    "P": (chess.PAWN, chess.WHITE), "N": (chess.KNIGHT, chess.WHITE),
    "B": (chess.BISHOP, chess.WHITE), "R": (chess.ROOK, chess.WHITE),
    "Q": (chess.QUEEN, chess.WHITE), "K": (chess.KING, chess.WHITE),
    "p": (chess.PAWN, chess.BLACK), "n": (chess.KNIGHT, chess.BLACK),
    "b": (chess.BISHOP, chess.BLACK), "r": (chess.ROOK, chess.BLACK),
    "q": (chess.QUEEN, chess.BLACK), "k": (chess.KING, chess.BLACK),
}


@dataclass
class Reconstruction:
    board: chess.Board | None
    confidence: float
    orientation_flipped: bool
    method: str  # startpos | vision | reconciled
    unconfirmed_squares: list[int] = field(default_factory=list)


class BoardReconstructor:
    """Vision map -> validated chess.Board (P0-7), both orientations tried."""

    def __init__(self):
        self.castling_fen = "KQkq"
        self.ep_square: int | None = None
        self.halfmove = 0
        self.fullmove = 1
        self._seen_king_moved = {"K": False, "Q": False,
                                 "k": False, "q": False,
                                 "wking": False, "bking": False}

    def _build(self, labels: dict[int, str], turn: bool,
               flipped: bool) -> chess.Board | None:
        b = chess.Board.empty()
        b.turn = turn
        for sq, lab in labels.items():
            if lab == "empty":
                continue
            pt_col = LABEL_TO_PIECE.get(lab)
            if pt_col is None:
                return None
            pt, col = pt_col
            try:
                b.set_piece_at(sq, chess.Piece(pt, col))
            except Exception:
                return None
        # rights: keep tracked rights only where pieces are home
        rights = ""
        try:
            if not self._seen_king_moved["wking"] \
                    and b.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
                if b.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE) \
                        and not self._seen_king_moved["K"]:
                    rights += "K"
                if b.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE) \
                        and not self._seen_king_moved["Q"]:
                    rights += "Q"
            if not self._seen_king_moved["bking"] \
                    and b.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
                if b.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK) \
                        and not self._seen_king_moved["k"]:
                    rights += "k"
                if b.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK) \
                        and not self._seen_king_moved["q"]:
                    rights += "q"
        except Exception:
            pass
        try:
            b.set_castling_fen(rights if rights else "-")
        except Exception:
            pass
        if self.ep_square is not None:
            try:
                b.ep_square = self.ep_square
            except Exception:
                b.ep_square = None
        try:
            if b.status() & chess.STATUS_INVALID_EP_SQUARE:
                b.ep_square = None
            if b.status() == chess.STATUS_OPPOSITE_CHECK:
                b.turn = not b.turn
            if not material_verdict(b)[0]:
                return None
        except Exception:
            return None
        return b

    def reconstruct(self, verdicts: dict[int, SquareVerdict],
                    turn: bool) -> Reconstruction:
        squares = set(chess.SQUARES)
        labels = {sq: v.label for sq, v in verdicts.items()
                  if sq in squares and v.label != "unknown"}
        unconf = sorted(squares - set(verdicts))
        unconf.extend(sq for sq, v in verdicts.items()
                      if sq in squares and (not v.confirmed
                          or v.label not in LABELS
                          or not np.isfinite(v.confidence)
                          or v.confidence < 0.75))
        unconf = sorted(set(unconf))
        if unconf or len(verdicts) != 64 or set(verdicts) != squares:
            return Reconstruction(None, 0.0, False, "vision-unconfirmed", unconf)
        conf = min(float(verdicts[sq].confidence) for sq in chess.SQUARES)
        b = self._build(labels, turn, False)
        if b is None:
            return Reconstruction(None, 0.0, False, "vision-failed", unconf)
        return Reconstruction(b, round(float(conf), 3), False,
                              "vision", unconf)

    def observe_move(self, move: chess.Move, moved_piece: chess.Piece | None):
        """Track castling rights / en-passant from confirmed moves (P0-10)."""
        try:
            if moved_piece is not None and moved_piece.piece_type == chess.KING:
                if moved_piece.color == chess.WHITE:
                    self._seen_king_moved["wking"] = True
                else:
                    self._seen_king_moved["bking"] = True
            # rook left home square?
            if move.from_square == chess.H1:
                self._seen_king_moved["K"] = True
            elif move.from_square == chess.A1:
                self._seen_king_moved["Q"] = True
            elif move.from_square == chess.H8:
                self._seen_king_moved["k"] = True
            elif move.from_square == chess.A8:
                self._seen_king_moved["q"] = True
            if move.to_square in (chess.H1, chess.A1, chess.H8, chess.A8):
                # capture of a home rook also kills the right
                if move.to_square == chess.H1:
                    self._seen_king_moved["K"] = True
                elif move.to_square == chess.A1:
                    self._seen_king_moved["Q"] = True
                elif move.to_square == chess.H8:
                    self._seen_king_moved["k"] = True
                elif move.to_square == chess.A8:
                    self._seen_king_moved["q"] = True
            # en passant: double pawn push observed
            self.ep_square = None
            if moved_piece is not None \
                    and moved_piece.piece_type == chess.PAWN:
                f0, r0 = chess.square_file(move.from_square), \
                    chess.square_rank(move.from_square)
                f1, r1 = chess.square_file(move.to_square), \
                    chess.square_rank(move.to_square)
                if f0 == f1 and abs(r1 - r0) == 2:
                    self.ep_square = chess.square(
                        f0, (r0 + r1) // 2)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# lightweight board-area tracker (P0-8): full scan once, then ROI tracking

class TrackedDetector:
    """Full-frame search until found; then cheap ROI tracking.

    Full rescan only when tracking is lost (throttled).
    """

    def __init__(self, detector, confirm_thr: float = 4.0):
        self.detector = detector
        self.confirm_thr = confirm_thr
        self.tracked = None  # BoardGeometry
        self._last_full_scan = 0.0
        self.full_scans = 0
        self.tracked_frames = 0

    def find_or_track(self, frame_bgra) -> tuple | tuple[None, bool]:
        import time as _t
        now = _t.monotonic()
        if self.tracked is not None:
            try:
                bgr = frame_bgra[:, :, :3]
                opt = self.detector._get_optimal_map(bgr)
                g = self.tracked
                sc = self.detector._board_score(opt, g.left, g.top, g.size)
                if sc >= self.confirm_thr:
                    self.tracked_frames += 1
                    return g, False
                # small neighbourhood re-fit (cheap, still tracking)
                best, best_sc = None, sc
                step = max(2, int(g.square * 0.05))
                for dx in (-step, 0, step):
                    for dy in (-step, 0, step):
                        for ds in (-step, 0, step):
                            x, y, s = g.left + dx, g.top + dy, g.size + ds
                            if x < 0 or y < 0 or x + s > opt.shape[1] \
                                    or y + s > opt.shape[0]:
                                continue
                            v = self.detector._board_score(opt, x, y, s)
                            if v > best_sc:
                                best_sc, best = v, (x, y, s)
                if best is not None and best_sc >= self.confirm_thr:
                    from screen_autoplay import BoardGeometry as _BG
                    self.tracked = _BG(*best)
                    self.tracked_frames += 1
                    return self.tracked, False
            except Exception:
                pass
            # tracking lost -> fall through to full scan (throttled)
            if now - self._last_full_scan < 1.0:
                return None, False
        # full-frame scan (P0-8: whole screen, not half)
        self._last_full_scan = now
        self.full_scans += 1
        try:
            geom = self.detector.find(frame_bgra)
        except Exception:
            geom = None
        if geom is not None:
            self.tracked = geom
        return geom, True

    def reset(self):
        self.tracked = None
