"""Asynchronous Stockfish review of confirmed moves, owned by one screen session."""
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from html import escape
import json
from pathlib import Path
from queue import Queue
import sqlite3
from datetime import datetime, timezone
from hashlib import sha256
from uuid import UUID
import threading
from uuid import uuid4

import chess
import chess.engine
import chess.svg

from analysis.journal_lock import acquire


@dataclass(frozen=True)
class Review:
    before: str
    after: str
    played_uci: str
    best_uci: str
    move: str
    rating: int
    category: str
    detail: str
    better_line: str
    depth: int
    best_score: str = ""
    played_score: str = ""
    expected_score_loss: float | None = None
    mover: str = ""
    eval_cp: int | None = None


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{uuid4().hex}.tmp')
    try:
        temporary.write_text(data, encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class InvalidEngineResponse(ValueError):
    pass


def _validated_analysis(info, board, required_move=None):
    if not isinstance(info, dict):
        raise InvalidEngineResponse('analysis is not a mapping')
    pv = info.get('pv')
    if not isinstance(pv, (list, tuple)) or not pv:
        raise InvalidEngineResponse('empty or invalid PV')
    probe = board.copy(stack=False)
    for move in pv:
        if not isinstance(move, chess.Move) or not probe.is_legal(move):
            raise InvalidEngineResponse('illegal move in PV')
        probe.push(move)
    if required_move is not None and pv[0] != required_move:
        raise InvalidEngineResponse('forced root move missing from PV')
    if not isinstance(info.get('score'), chess.engine.PovScore):
        raise InvalidEngineResponse('missing or invalid score')
    depth = info.get('depth')
    if type(depth) is not int or depth < 1:
        raise InvalidEngineResponse('missing or invalid depth')
    return info


def _material_value(piece_type):
    """Small stable material scale used only to detect cheaper attackers."""
    return {
        chess.PAWN: 1,
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9,
        chess.KING: 100,
    }.get(piece_type, 100)


def _has_cheaper_capture(board_before, move):
    """Cheap prefilter: can a lower-value legal piece capture the moved piece?"""
    if move.promotion or board_before.is_capture(move) or board_before.is_castling(move):
        return False
    victim = board_before.piece_at(move.from_square)
    if victim is None or victim.piece_type == chess.PAWN:
        return False
    after = board_before.copy(stack=False)
    after.push(move)
    victim_value = _material_value(victim.piece_type)
    return any(
        reply.to_square == move.to_square
        and (attacker := after.piece_at(reply.from_square)) is not None
        and _material_value(attacker.piece_type) < victim_value
        for reply in after.legal_moves
    )


def _brilliant_sacrifice(engine, board_before, move, mover_score):
    """Return True only for a deeply checked, sound piece sacrifice.

    The moved non-pawn piece must be legally capturable by a cheaper piece;
    Stockfish must confirm that capture as its best reply, and a further
    search after the capture must show that the sacrifice keeps essentially
    the same expected score for the sacrificing side.
    """
    if move.promotion or board_before.is_capture(move) or board_before.is_castling(move):
        return False
    victim = board_before.piece_at(move.from_square)
    if victim is None or victim.piece_type == chess.PAWN:
        return False
    after = board_before.copy(stack=False)
    after.push(move)
    cheaper_captures = []
    for reply in after.legal_moves:
        if reply.to_square != move.to_square:
            continue
        attacker = after.piece_at(reply.from_square)
        if attacker is not None and attacker.color == after.turn:
            if _material_value(attacker.piece_type) < _material_value(victim.piece_type):
                cheaper_captures.append(reply)
    if not cheaper_captures:
        return False
    try:
        # Analyse every legal reply. A sacrifice is not brilliant if
        # Stockfish's best response is to decline taking the offered piece.
        reply_info = _validated_analysis(
            engine.analyse(after, chess.engine.Limit(depth=18, time=2.0)),
            after,
        )
        reply = reply_info["pv"][0]
        if reply not in cheaper_captures:
            return False
        after_capture = after.copy(stack=False)
        after_capture.push(reply)
        continuation = _validated_analysis(
            engine.analyse(
                after_capture, chess.engine.Limit(depth=18, time=2.5)
            ),
            after_capture,
        )
        side = board_before.turn
        before_wdl = mover_score.wdl(ply=board_before.ply()).expectation()
        after_wdl = continuation["score"].pov(side).wdl(
            ply=after_capture.ply()
        ).expectation()
        return after_wdl >= before_wdl - 0.035
    except Exception:
        return False


def _evaluate(engine, board, move):
    """Evaluate a confirmed move, escalating when the verdict is uncertain."""
    before = board.fen()
    san = board.san(move)
    mover = "white" if board.turn == chess.WHITE else "black"
    passes = []
    limits = ((14, 1.0), (18, 1.8), (22, 3.0), (22, 3.0))
    sacrifice_candidate = _has_cheaper_capture(board, move)

    def evaluate_at(requested_depth, time_limit):
        limit = chess.engine.Limit(depth=requested_depth, time=time_limit)
        best = _validated_analysis(engine.analyse(board, limit), board)
        best_pv = best["pv"]
        best_move = best_pv[0]
        played = best if best_move == move else _validated_analysis(
            engine.analyse(board, limit, root_moves=[move]), board, move)
        ideal = best["score"].pov(board.turn)
        actual = played["score"].pov(board.turn)
        depth = min(int(best.get("depth", 0)), int(played.get("depth", 0)))
        loss = max(
            0.0,
            ideal.wdl(ply=board.ply()).expectation()
            - actual.wdl(ply=board.ply()).expectation(),
        )
        boundaries = (0.01, 0.05, 0.10, 0.20)
        # A move that is itself the engine's best move has zero loss by definition.
        # Zero is not an ambiguous threshold boundary.
        near_boundary = best_move != move and any(
            abs(loss - edge) <= 0.015 for edge in boundaries
        )
        if depth < 10:
            category, rating = "Не определён", 0
        elif best_move == move:
            category, rating = "Лучший", 10
        else:
            category, rating = next(
                (label, score)
                for threshold, label, score in (
                    (0.01, "Отличный", 9),
                    (0.05, "Хороший", 8),
                    (0.10, "Неточность", 6),
                    (0.20, "Ошибка", 4),
                    (1.01, "Грубая ошибка", 2),
                )
                if loss < threshold
            )
        score_white = played["score"].pov(chess.WHITE).score(mate_score=100000)
        return {
            "best_move": best_move,
            "best_score": ideal,
            "played_score": actual,
            "depth": depth,
            "loss": loss,
            "category": category,
            "rating": rating,
            "line": board.variation_san(best_pv) if best_move != move else "",
            "near_boundary": near_boundary,
            "eval_cp": int(score_white) if score_white is not None else None,
            "best_score_text": str(ideal),
            "played_score_text": str(actual),
        }

    final = None
    stable_passes = 0
    for requested_depth, time_limit in limits:
        current = evaluate_at(requested_depth, time_limit)
        passes.append(current)
        previous = passes[-2] if len(passes) >= 2 else None
        enough_depth = current["depth"] >= max(10, requested_depth - 2)
        same_best = previous is not None and current["best_move"] == previous["best_move"]
        same_category = previous is not None and current["category"] == previous["category"]
        stable_passes = stable_passes + 1 if (
            same_best and same_category and not current["near_boundary"]
        ) else 0

        direct_best = (
            current["best_move"] == move
            and current["depth"] >= 14
            and not current["near_boundary"]
        )
        if direct_best and sacrifice_candidate and requested_depth < 18:
            continue
        if enough_depth and (direct_best or stable_passes >= 1):
            final = current
            if direct_best and sacrifice_candidate and current["depth"] >= 18:
                if _brilliant_sacrifice(engine, board, move, current["played_score"]):
                    final = dict(current, category="Блестящий", rating=10)
            break

    if final is None:
        final = dict(passes[-1], category="Не определён", rating=0)

    board_after = board.copy(stack=False)
    board_after.push(move)
    outcome = board_after.outcome()
    detail = (
        f'{final["best_score"]} → {final["played_score"]} · '
        f'глубина {final["depth"]} · потеря ожидаемого результата '
        f'{final["loss"]:.1%}'
        + (f" · {outcome.termination.name}: {outcome.result()}" if outcome else "")
    )
    if final["category"] == "Не определён":
        detail += " · анализ не сошёлся, окончательная оценка не присвоена"
    elif final["category"] == "Блестящий":
        detail += " · подтверждённая жертва: соперник может взять фигуру, но оценка позиции сохраняется"
    return Review(
        before, board_after.fen(), move.uci(), final["best_move"].uci(), san,
        final["rating"], final["category"], detail, final["line"],
        final["depth"], final["best_score_text"],
        final["played_score_text"], final["loss"], mover, final["eval_cp"],
    )


class MoveReviewer:
    """One worker owns one game journal. Reopen by passing its UUID as game_id.

    Recovery must not be run concurrently with another owner of the same game.
    New observers always use a new UUID, regardless of position or move number.
    """

    def __init__(self, stockfish, *, overlay_path, game_id=None):
        self.stockfish = ([str(arg) for arg in stockfish]
                          if isinstance(stockfish, (list, tuple)) else str(stockfish))
        self.overlay_path = Path(overlay_path)
        self.game_id = UUID(str(game_id)).hex if game_id is not None else uuid4().hex
        directory = self.overlay_path.parent / 'judge_reports'
        directory.mkdir(parents=True, exist_ok=True)
        self.journal_path = directory / f'{self.game_id}.sqlite3'
        self.report_path = directory / f'{self.game_id}.html'
        self.results = Queue()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._finishing = False
        self._engine = None
        self._latest = None
        self._board_hwnd = None
        self._ownership = acquire(self.journal_path.with_suffix('.lock'))
        try:
            with closing(self._connect()) as db, db:
                db.executescript('''
                    CREATE TABLE IF NOT EXISTS game (
                        id INTEGER PRIMARY KEY CHECK(id=1), result TEXT
                    );
                    INSERT OR IGNORE INTO game(id) VALUES (1);
                    CREATE TABLE IF NOT EXISTS jobs (
                        event_id TEXT PRIMARY KEY, ply INTEGER NOT NULL UNIQUE,
                        before TEXT NOT NULL, after TEXT NOT NULL, uci TEXT NOT NULL,
                        payload TEXT NOT NULL, state TEXT NOT NULL
                          CHECK(state IN ('PENDING','PROCESSING','DONE','FAILED')),
                        review TEXT, engine TEXT, error TEXT, processed_at TEXT
                    );
                ''')
                db.execute("UPDATE jobs SET state='PENDING' WHERE state='PROCESSING'")
                self._terminal = db.execute('SELECT result FROM game').fetchone()[0] is not None
            self._thread = threading.Thread(target=self._run, name='move-review-engine', daemon=True)
            self._thread.start()
        except BaseException:
            self._ownership.close()
            raise

    def _connect(self):
        return sqlite3.connect(self.journal_path, timeout=0.5)

    def submit(self, board, move, *, board_box=None, flipped=False):
        if not board.is_legal(move):
            return False
        before = board.fen()
        after = board.copy(stack=False)
        after.push(move)
        payload = json.dumps(dict(root=board.root().fen(),
                                  history=[m.uci() for m in board.move_stack],
                                  box=list(board_box) if board_box is not None else None,
                                  flipped=bool(flipped)), default=float)
        event_id = sha256(f'{self.game_id}:{board.ply()}:{before}:{move.uci()}'.encode()).hexdigest()
        with self._lock:
            if self._finishing or self._stop.is_set():
                return False
            try:
                with closing(self._connect()) as db, db:
                    db.execute('BEGIN IMMEDIATE')
                    if db.execute('SELECT result FROM game').fetchone()[0] is not None:
                        return False
                    existing = db.execute('SELECT event_id FROM jobs WHERE ply=?', (board.ply(),)).fetchone()
                    if existing:
                        if existing[0] != event_id:
                            self.results.put(f'Судья · конфликт позиции на полуходе {board.ply()}')
                        return False
                    db.execute('INSERT INTO jobs(event_id,ply,before,after,uci,payload,state) '
                               "VALUES (?,?,?,?,?,?,'PENDING')",
                               (event_id, board.ply(), before, after.fen(), move.uci(), payload))
            except sqlite3.Error as exc:
                self.results.put(f'Судья · ошибка журнала: {exc}')
                return False
            self._wake.set()
            return True

    def finish_game(self, result):
        with self._lock:
            with closing(self._connect()) as db, db:
                db.execute('UPDATE game SET result=? WHERE result IS NULL OR result=?',
                           (str(result), '*'))
            self._terminal = True
            self._wake.set()

    def finish(self):
        with self._lock:
            self._finishing = True
            self._wake.set()

    def _take_engine(self):
        # Whichever thread detaches this engine owns its final shutdown.
        with self._lock:
            engine, self._engine = self._engine, None
            return engine

    def _release_engine(self, engine, *, graceful=False):
        if engine is None:
            return
        if graceful:
            try:
                engine.quit()
            except Exception as exc:
                self.results.put(f'Stockfish · ошибка UCI quit: {exc}')
        try:
            engine.close()
        except Exception as exc:
            self.results.put(f'Stockfish · ошибка закрытия: {exc}')
            # If scheduling close failed, terminate only this engine's transport.
            try:
                engine.transport.kill()
            except Exception as fallback:
                self.results.put(f'Stockfish · принудительная остановка не удалась: {fallback}')

    def close(self):
        # A just-confirmed result gets a brief opportunity to flush normally.
        # If it cannot, cancellation preserves the unfinished jobs for recovery.
        if self._terminal and not self._stop.is_set() and self._thread.is_alive():
            self.finish()
            self._thread.join(timeout=1.0)
        with self._lock:
            first = not self._stop.is_set()
            self._stop.set()
            self._wake.set()
            engine = None
            if first:
                engine, self._engine = self._engine, None
        if first:
            self._release_engine(engine)
        self._thread.join(timeout=4.0)
        if self._thread.is_alive():
            self.results.put('Судья · рабочий поток не завершился за 4 секунды')
            return False
        try:
            self.overlay_path.unlink(missing_ok=True)
        except OSError as exc:
            self.results.put(f'Судья · не удалось удалить временный overlay: {exc}')
        return True

    def publish_status(self, status, *, board_box=None, flipped=False,
                       board_hwnd=None):
        with self._lock:
            if self._stop.is_set():
                return
            payload = dict(self._latest or {'kind': 'review_status', 'status': status})
            if board_box is not None:
                payload.update(board=list(board_box), flipped=flipped)
            if board_hwnd is not None:
                self._board_hwnd = int(board_hwnd)
            if self._board_hwnd is not None:
                payload['board_hwnd'] = self._board_hwnd
            if status:
                payload['status'] = str(status)
            payload['visible'] = True
            if payload.get('board') is None:
                return
            _write_atomic(self.overlay_path, json.dumps(payload, ensure_ascii=False))

    def publish_board_hidden(self):
        with self._lock:
            if self._stop.is_set():
                return
            try:
                payload = json.loads(self.overlay_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                payload = dict(self._latest or {})
            if payload.get('board') is None:
                return
            payload['visible'] = False
            _write_atomic(self.overlay_path, json.dumps(payload, ensure_ascii=False))

    def _take(self, db):
        with db:
            row = db.execute("SELECT * FROM jobs WHERE state='PENDING' ORDER BY ply LIMIT 1").fetchone()
            if row is not None:
                db.execute("UPDATE jobs SET state='PROCESSING' WHERE event_id=?", (row['event_id'],))
        return row

    def _persist(self, db, row, state, item=None, version=None, error=None):
        with db:
            db.execute('UPDATE jobs SET state=?, review=?, engine=?, error=?, processed_at=? WHERE event_id=?',
                       (state, json.dumps(asdict(item)) if item else None, version, error,
                        datetime.now(timezone.utc).isoformat(), row['event_id']))

    def _analyse_job(self, db, row):
        try:
            payload = json.loads(row['payload'])
            board = chess.Board(payload['root'])
            for uci in payload['history']:
                board.push_uci(uci)
            move = board.parse_uci(row['uci'])
            after = board.copy(stack=False)
            after.push(move)
            if board.fen() != row['before'] or after.fen() != row['after']:
                raise ValueError('journal position mismatch')
        except (ValueError, TypeError, KeyError) as exc:
            self._persist(db, row, 'FAILED', error=f'Invalid journal entry: {exc}')
            self.results.put(f'Судья · повреждённое задание: {exc}')
            return
        for attempt in range(2):
            try:
                if self._stop.is_set():
                    break
                with self._lock:
                    engine = self._engine
                if engine is None:
                    engine = chess.engine.SimpleEngine.popen_uci(self.stockfish, timeout=2)
                    with self._lock:
                        self._engine = engine
                if self._stop.is_set():
                    break
                item = _evaluate(engine, board.copy(stack=True), move)
                identity = engine.id
                version = identity.get('name') if isinstance(identity, dict) else None
            except Exception as exc:
                self._release_engine(self._take_engine())
                if self._stop.is_set():
                    break
                message = f'{type(exc).__name__}: {exc}'
                self.results.put(f'Stockfish · анализ {row["uci"]}, попытка {attempt + 1}/2: {message}')
                if attempt == 1 or isinstance(exc, FileNotFoundError):
                    self._persist(db, row, 'FAILED', error=message)
                    return
                continue
            self._persist(db, row, 'DONE', item, version)
            self.results.put(item)
            with self._lock:
                self._latest = dict(kind='review', fen=item.before, played_uci=item.played_uci,
                                    best_uci=item.best_uci, rating=item.rating, category=item.category,
                                    detail=item.detail, better_line=item.better_line)
            try:
                self.publish_status('', board_box=payload['box'], flipped=payload['flipped'])
            except (OSError, ValueError, TypeError) as exc:
                self.results.put(f'Судья · ошибка записи overlay: {exc}')
            return
        self._persist(db, row, 'PENDING')

    def _run(self):
        try:
            with closing(self._connect()) as db:
                db.row_factory = sqlite3.Row
                reported = None
                failed_result = None
                while not self._stop.is_set():
                    self._wake.clear()
                    row = self._take(db)
                    if row is not None:
                        self._analyse_job(db, row)
                        continue
                    with self._lock:
                        finished = self._finishing
                        result = db.execute('SELECT result FROM game').fetchone()[0]
                        pending = db.execute("SELECT 1 FROM jobs WHERE state='PENDING'").fetchone()
                    if pending:
                        continue
                    target = result or '*'
                    if (finished or result is not None) and target not in (reported, failed_result):
                        for attempt in range(1, 3):
                            try:
                                self._report(db, target)
                            except (OSError, ValueError, TypeError) as exc:
                                self.results.put(f'Не удалось записать отчёт ({attempt}/2): {exc}')
                                if attempt == 2:
                                    failed_result = target
                            else:
                                reported = target
                                break
                    if finished:
                        break
                    self._wake.wait(.15)
        except Exception as exc:
            self.results.put(f'Судья · критический отказ рабочего потока: {type(exc).__name__}: {exc}')
        finally:
            try:
                self._release_engine(self._take_engine(), graceful=not self._stop.is_set())
            finally:
                with self._lock:
                    self._finishing = True
                self._ownership.close()
                self.results.put(None)

    def _report(self, db, result):
        items, failures = [], []
        for row in db.execute("SELECT * FROM jobs ORDER BY ply"):
            if row["state"] == "DONE":
                try:
                    items.append(Review(**json.loads(row["review"])))
                except (ValueError, TypeError, KeyError) as exc:
                    failures.append((row["uci"], f"Invalid saved review: {exc}"))
            elif row["state"] == "FAILED":
                failures.append((row["uci"], row["error"]))

        if not items and not failures and result == "*":
            return

        labels = (
            "Блестящий", "Лучший", "Отличный", "Хороший",
            "Неточность", "Ошибка", "Грубая ошибка", "Не определён",
        )
        css_slug = {
            "Блестящий": "brilliant",
            "Лучший": "best",
            "Отличный": "excellent",
            "Хороший": "good",
            "Неточность": "inaccuracy",
            "Ошибка": "mistake",
            "Грубая ошибка": "blunder",
            "Не определён": "unresolved",
        }
        counts = Counter(item.category for item in items)
        total = len(items)
        decisive = total - counts.get("Не определён", 0)
        summary = " · ".join(f"{name}: {counts.get(name, 0)}" for name in labels)
        nav = "".join(
            f'<button class="move-nav" data-select="{i}">{i + 1}</button>'
            for i in range(total)
        )
        cards = []
        graph_rows = []
        for i, item in enumerate(items):
            board = chess.Board(item.before)
            played = chess.Move.from_uci(item.played_uci)
            best_move = chess.Move.from_uci(item.best_uci)
            arrows = [chess.svg.Arrow(
                played.from_square, played.to_square, color="#e05b4b")]
            if best_move != played:
                arrows.append(chess.svg.Arrow(
                    best_move.from_square, best_move.to_square, color="#27a36a"))
            svg = chess.svg.board(
                board, size=420, coordinates=True, lastmove=played, arrows=arrows)
            side = item.mover or ("white" if board.turn == chess.WHITE else "black")
            slug = css_slug.get(item.category, "unresolved")
            cards.append(
                f'<article class="move-card" id="move-{i}" data-index="{i}" '
                f'data-side="{escape(side)}" data-category="{escape(item.category)}">'
                f'<header><span>{i + 1}.</span><strong>{escape(item.move)}</strong>'
                f'<span class="category category-{slug}">{escape(item.category)}</span>'
                f'<span class="mover">{escape("Белые" if side == "white" else "Чёрные")}</span></header>'
                f'<div class="board">{svg}</div>'
                f'<div class="scores"><span>Сыграно: <b>{escape(item.played_uci)}</b></span>'
                f'<span>Лучший ход: <b>{escape(item.best_uci)}</b></span>'
                f'<span>Глубина: <b>{int(item.depth)}</b></span></div>'
                f'<p>{escape(item.detail)}</p>'
                f'<p class="line">{escape(item.better_line or "Лучший ход совпал с сыгранным.")}</p>'
                f'</article>'
            )
            graph_rows.append({
                "ply": i + 1, "mover": side, "eval_cp": item.eval_cp,
                "category": item.category, "move": item.move,
            })

        graph_json = json.dumps(graph_rows, ensure_ascii=False, separators=(",", ":"))
        graph_json = graph_json.replace("<", "\\u003c").replace("&", "\\u0026")
        failures_html = ""
        if failures:
            failures_html = (
                '<section class="failures"><h2>Не удалось проверить</h2>'
                + "".join(
                    f'<p><b>{escape(move)}</b>: {escape(reason or "Неизвестная ошибка")}</p>'
                    for move, reason in failures)
                + "</section>"
            )

        html = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chess AI Pro · Разбор партии</title>
<style>
:root{color-scheme:dark;--bg:#101713;--panel:#18231d;--line:#2d3d33;--muted:#a9b8ad;--text:#edf5ee;--green:#59c486;--gold:#e8bd59}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 "Segoe UI",Arial,sans-serif}
main{max-width:1180px;margin:auto;padding:28px 20px 60px}.top{display:flex;justify-content:space-between;gap:20px;align-items:flex-start;flex-wrap:wrap}
h1{margin:0 0 8px;font-size:30px}.muted{color:var(--muted)}.summary,.graph{margin:20px 0;padding:18px;background:var(--panel);border:1px solid var(--line);border-radius:16px}
.counts{font-size:14px;color:var(--muted);margin-top:8px}.toolbar,.moves{display:flex;gap:8px;flex-wrap:wrap;margin:18px 0}
button,select{background:#24352a;color:var(--text);border:1px solid var(--line);border-radius:9px;padding:9px 13px;font:inherit;cursor:pointer}
button:hover{border-color:var(--green)}.move-nav{padding:6px 9px}.move-card{display:none;background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:20px;margin-top:14px}
.move-card.active{display:block}.move-card header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:14px}
.category{padding:4px 9px;border-radius:20px;background:#26392d;color:var(--green);font-size:13px}
.category-brilliant{background:#593c68;color:#f4d5ff}.category-blunder,.category-mistake{color:#fff;background:#703a37}
.category-inaccuracy,.category-unresolved{color:var(--gold);background:#574a27}.mover{margin-left:auto;color:var(--muted)}
.board{max-width:460px;margin:auto}.board svg{width:100%;height:auto;display:block}
.scores{display:flex;gap:16px;flex-wrap:wrap;margin-top:14px;color:var(--muted)}.scores b{color:var(--text)}.line{color:var(--green)}
#eval-graph{width:100%;height:180px;display:block}.failures{border:1px solid #75443f;border-radius:12px;padding:16px;margin-top:22px}
.footer{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-top:14px}
@media(max-width:600px){main{padding:18px 12px 40px}h1{font-size:24px}.move-card{padding:13px}.mover{margin-left:0}}
</style></head><body><main>
<div class="top"><div><h1>Разбор шахматной партии</h1><div class="muted">Chess AI Pro · анализ Stockfish</div></div>
<div class="muted">Результат партии: RESULT_PLACEHOLDER</div></div>
<section class="summary"><b>Проверено ходов: TOTAL_PLACEHOLDER · окончательных оценок: DECISIVE_PLACEHOLDER</b>
<div class="counts">COUNTS_PLACEHOLDER</div></section>
<section class="graph"><h2>График оценки позиции</h2><div class="muted">Оценка с точки зрения белых, в сантипешках.</div>
<svg id="eval-graph" viewBox="0 0 1000 180" role="img" aria-label="График оценки партии"></svg></section>
<div class="toolbar"><button id="prev">← Предыдущий</button><button id="next">Следующий →</button>
<select id="side-filter"><option value="all">Обе стороны</option><option value="white">Белые</option><option value="black">Чёрные</option></select>
<select id="category-filter"><option value="all">Все оценки</option><option>Блестящий</option><option>Лучший</option><option>Отличный</option><option>Хороший</option><option>Неточность</option><option>Ошибка</option><option>Грубая ошибка</option><option>Не определён</option></select></div>
<nav class="moves">NAV_PLACEHOLDER</nav><div id="move-cards">CARDS_PLACEHOLDER</div>
<div class="footer"><span id="current-label" class="muted"></span><span class="muted">← / → для перехода между ходами</span></div>
FAILURES_PLACEHOLDER</main>
<script>
const moveData=GRAPH_PLACEHOLDER;
const cards=[...document.querySelectorAll(".move-card")];
const nav=[...document.querySelectorAll(".move-nav")];
let selected=0;
function visible(){const side=document.getElementById("side-filter").value,cat=document.getElementById("category-filter").value;return cards.map((c,i)=>({c,i})).filter(x=>(side==="all"||x.c.dataset.side===side)&&(cat==="all"||x.c.dataset.category===cat)).map(x=>x.i);}
function selectMove(i){const v=visible();if(!v.length){cards.forEach(c=>c.classList.remove("active"));document.getElementById("current-label").textContent="Нет ходов для выбранного фильтра";return;}if(!v.includes(i))i=v[0];selected=i;cards.forEach((c,j)=>c.classList.toggle("active",j===i));document.getElementById("current-label").textContent="Ход "+(i+1)+" из "+cards.length;}
document.getElementById("prev").onclick=()=>{const v=visible(),p=v.indexOf(selected);selectMove(v[Math.max(0,p-1)]??v[0]);};
document.getElementById("next").onclick=()=>{const v=visible(),p=v.indexOf(selected);selectMove(v[Math.min(v.length-1,p+1)]??v[0]);};
document.getElementById("side-filter").onchange=()=>selectMove(selected);
document.getElementById("category-filter").onchange=()=>selectMove(selected);
nav.forEach(b=>b.onclick=()=>selectMove(Number(b.dataset.select)));
document.addEventListener("keydown",e=>{if(e.key==="ArrowLeft")document.getElementById("prev").click();if(e.key==="ArrowRight")document.getElementById("next").click();});
(function(){const svg=document.getElementById("eval-graph");if(!moveData.length){svg.innerHTML='<text x="20" y="90" fill="#a9b8ad">Нет оценок</text>';return;}
const vals=moveData.map(x=>x.eval_cp==null?0:Math.max(-1200,Math.min(1200,x.eval_cp)));const max=Math.max(100,...vals.map(Math.abs)),x=i=>40+(moveData.length<2?0:i*920/(moveData.length-1)),y=v=>90-v/max*72;
let s='<line x1="30" y1="90" x2="970" y2="90" stroke="#637369" stroke-dasharray="5 5"/><polyline fill="none" stroke="#59c486" stroke-width="3" points="'+vals.map((v,i)=>x(i)+","+y(v)).join(" ")+'"/>';
vals.forEach((v,i)=>{s+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="4" fill="#59c486"><title>'+(i+1)+'. '+moveData[i].move+': '+v+' cp</title></circle>';});svg.innerHTML=s;})();
selectMove(0);
</script></body></html>"""
        html = (html.replace("RESULT_PLACEHOLDER", escape(str(result)))
                .replace("TOTAL_PLACEHOLDER", str(total))
                .replace("DECISIVE_PLACEHOLDER", str(decisive))
                .replace("COUNTS_PLACEHOLDER", escape(summary))
                .replace("NAV_PLACEHOLDER", nav)
                .replace("CARDS_PLACEHOLDER", "".join(cards))
                .replace("FAILURES_PLACEHOLDER", failures_html)
                .replace("GRAPH_PLACEHOLDER", graph_json))
        try:
            previous = self.report_path.read_text(encoding="utf-8")
        except (FileNotFoundError, UnicodeError):
            previous = None
        if previous != html:
            _write_atomic(self.report_path, html)
        self.results.put(f"Отчёт судьи сохранён: {self.report_path}")


def main():
    """Resume one journal after the owning launcher has exited."""
    import argparse
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--stockfish', required=True)
    args = parser.parse_args()
    journal = args.journal.resolve()
    try:
        game_id = UUID(journal.stem).hex
        if journal.suffix != '.sqlite3' or journal.name != f'{game_id}.sqlite3' or not journal.is_file():
            raise ValueError('expected an existing <game UUID>.sqlite3 journal')
        if journal.parent.name != 'judge_reports':
            raise ValueError('journal must reside in its original judge_reports directory')
        reviewer = MoveReviewer(args.stockfish, overlay_path=journal.parent.parent / f'recovery-{uuid4().hex}.json',
                                game_id=game_id)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f'Cannot open review journal: {exc}\n')
    reviewer.finish()
    try:
        while (item := reviewer.results.get()) is not None:
            if isinstance(item, str):
                print(item)
        with closing(reviewer._connect()) as db:
            incomplete = db.execute("SELECT COUNT(*) FROM jobs WHERE state != 'DONE'").fetchone()[0]
        return 0 if reviewer.report_path.is_file() and not incomplete else 1
    finally:
        reviewer.close()


if __name__ == '__main__':
    raise SystemExit(main())
