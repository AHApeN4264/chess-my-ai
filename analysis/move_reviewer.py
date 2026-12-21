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


def _evaluate(engine, board, move):
    # Compare from one root and at the same requested depth. WDL loss is a
    # Stockfish-model estimate, not a measured probability for this player.
    limit = chess.engine.Limit(depth=14, time=1.0)
    best = _validated_analysis(engine.analyse(board, limit), board)
    pv = best['pv']
    played = best if pv[0] == move else _validated_analysis(
        engine.analyse(board, limit, root_moves=[move]), board, move)
    before = board.fen()
    san = board.san(move)
    line = board.variation_san(pv) if pv[0] != move else ''
    ideal = best['score'].pov(board.turn)
    actual = played['score'].pov(board.turn)
    depth = min(best.get('depth', 0), played.get('depth', 0))
    loss = max(0, ideal.wdl(ply=board.ply()).expectation() -
               actual.wdl(ply=board.ply()).expectation())
    if pv[0] == move:
        category, rating = 'Best', 10
    elif depth < 10:
        category, rating = 'Uncertain', 0
    else:
        category, rating = next((label, score) for threshold, label, score in (
            (.01, 'Excellent', 9), (.05, 'Good', 8), (.10, 'Inaccuracy', 6),
            (.20, 'Mistake', 4), (1.01, 'Blunder', 2)) if loss < threshold)
    board.push(move)
    outcome = board.outcome()
    detail = (f'{ideal} → {actual} · depth {depth} · expected score loss '
              f'{loss:.1%}' + (f' · {outcome.termination.name}: {outcome.result()}' if outcome else ''))
    return Review(before, board.fen(), move.uci(), pv[0].uci(), san, rating,
                  category, detail, line, depth, str(ideal), str(actual), loss)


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
            except (OSError, chess.engine.EngineError, TimeoutError, ValueError,
                    KeyError, TypeError, IndexError) as exc:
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
        for row in db.execute('SELECT * FROM jobs ORDER BY ply'):
            if row['state'] == 'DONE':
                try:
                    items.append(Review(**json.loads(row['review'])))
                except (ValueError, TypeError, KeyError) as exc:
                    failures.append((row['uci'], f'Invalid saved review: {exc}'))
            elif row['state'] == 'FAILED':
                failures.append((row['uci'], row['error']))
        if not items and not failures and result == '*':
            return
        path = self.report_path
        counts = Counter(item.category for item in items)
        parts = ['<!doctype html><html lang="en"><meta charset="utf-8">',
                 '<title>Chess AI Pro · Move review</title><h1>Move review</h1>',
                 f'<p>Result: {escape(result)} · reviewed moves: {len(items)}</p>',
                 '<p>' + escape(', '.join(f'{k}: {v}' for k, v in sorted(counts.items()))) + '</p>',
                 '<nav>' + ' '.join(f'<a href="#move-{i}">{i}</a>' for i in range(1, len(items)+1)) + '</nav>']
        for i, item in enumerate(items, 1):
            parts.extend([f'<section id="move-{i}"><h2>{i}. {escape(item.move)} · {escape(item.category)}</h2>',
                          chess.svg.board(chess.Board(item.after), size=300),
                          f'<p>{escape(item.detail)}</p><p>{escape(item.better_line)}</p></section>'])
        if failures:
            parts.append('<h2>Failed or unreadable evaluations</h2>')
            parts.extend(f'<p>{escape(move)}: {escape(reason or "Unknown error")}</p>'
                         for move, reason in failures)
        parts.append('</html>')
        html = '\n'.join(parts)
        try:
            previous = path.read_text(encoding='utf-8')
        except (FileNotFoundError, UnicodeError):
            previous = None
        if previous != html:
            _write_atomic(path, html)
        self.results.put(f'Отчёт судьи сохранён: {path}')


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
