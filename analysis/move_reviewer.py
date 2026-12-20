"""Asynchronous Stockfish review of confirmed moves, owned by one screen session."""
from collections import Counter
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
from queue import Empty, Queue
import threading
from uuid import uuid4

import chess
import chess.engine
import chess.svg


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


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{uuid4().hex}.tmp')
    try:
        temporary.write_text(data, encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _evaluate(engine, board, move):
    # Compare from one root and at the same requested depth. WDL loss is a
    # Stockfish-model estimate, not a measured probability for this player.
    limit = chess.engine.Limit(depth=14, time=1.0)
    best = engine.analyse(board, limit)
    pv = best['pv']
    played = best if pv[0] == move else engine.analyse(board, limit, root_moves=[move])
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
                  category, detail, line, depth)


class MoveReviewer:
    def __init__(self, stockfish, *, overlay_path):
        self.stockfish = str(stockfish)
        self.overlay_path = Path(overlay_path)
        self.results = Queue()
        self._jobs = Queue(maxsize=256)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._finishing = False
        self._seen = set()
        self._engine = None
        self._latest = None
        self._thread = threading.Thread(target=self._run, name='move-review-engine', daemon=True)
        self._thread.start()

    def submit(self, board, move, *, board_box=None, flipped=False):
        if not board.is_legal(move):
            return False
        key = (board.root().fen(), tuple(board.move_stack), board.fen(), move)
        with self._lock:
            if self._finishing or self._stop.is_set() or key in self._seen:
                return False
            if self._jobs.full():
                self.results.put('Stockfish · очередь судьи заполнена')
                return False
            self._jobs.put_nowait(('move', (board.copy(stack=True), move, board_box, flipped)))
            self._seen.add(key)
            return True

    def finish_game(self, result):
        with self._lock:
            if not self._finishing and not self._stop.is_set():
                if self._jobs.full():
                    self.results.put('Stockfish · очередь судьи заполнена; отчёт не запланирован')
                    return
                self._jobs.put_nowait(('report', str(result)))
                self._seen.clear()

    def finish(self):
        with self._lock:
            self._finishing = True

    def close(self):
        with self._lock:
            self._stop.set()
            engine = self._engine
        if engine is not None:
            engine.close()
        self._thread.join(timeout=4.0)
        if not self._thread.is_alive():
            self.overlay_path.unlink(missing_ok=True)

    def publish_status(self, status, *, board_box=None, flipped=False):
        with self._lock:
            if self._stop.is_set() or board_box is None:
                return
            payload = dict(self._latest or {'kind': 'review_status', 'status': status})
            payload.update(board=list(board_box), flipped=flipped)
            _write_atomic(self.overlay_path, json.dumps(payload, ensure_ascii=False))

    def _run(self):
        items = []
        engine = None
        try:
            while not self._stop.is_set():
                with self._lock:
                    if self._finishing and self._jobs.empty():
                        break
                try:
                    kind, payload = self._jobs.get(timeout=.1)
                except Empty:
                    continue
                try:
                    if kind == 'report':
                        self._report(items, payload)
                        items.clear()
                        with self._lock:
                            self._latest = None
                        continue
                    board, move, box, flipped = payload
                    if engine is None:
                        engine = chess.engine.SimpleEngine.popen_uci(self.stockfish, timeout=2)
                        with self._lock:
                            self._engine = engine
                        if self._stop.is_set():
                            break
                    item = _evaluate(engine, board, move)
                    items.append(item)
                    self.results.put(item)
                    with self._lock:
                        self._latest = dict(kind='review', fen=item.before,
                                            played_uci=item.played_uci, best_uci=item.best_uci,
                                            rating=item.rating, category=item.category,
                                            detail=item.detail, better_line=item.better_line)
                    self.publish_status('', board_box=box, flipped=flipped)
                except (OSError, chess.engine.EngineError, TimeoutError, ValueError, KeyError) as exc:
                    if engine is not None:
                        engine.close()
                        engine = None
                    if not self._stop.is_set():
                        self.results.put(f'Stockfish · {type(exc).__name__}: {exc}')
                    if kind == 'report':
                        items.clear()
            if items:
                try:
                    self._report(items, '*')
                except OSError as exc:
                    self.results.put(f'Не удалось записать отчёт: {exc}')
        finally:
            if engine is not None:
                if not self._stop.is_set():
                    try:
                        engine.quit()
                    except (OSError, chess.engine.EngineError, TimeoutError):
                        pass
                engine.close()
            self.results.put(None)

    def _report(self, items, result):
        if not items:
            return
        path = self.overlay_path.parent / 'judge_reports' / f'{uuid4().hex}.html'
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
        parts.append('</html>')
        _write_atomic(path, '\n'.join(parts))
        self.results.put(f'Отчёт судьи сохранён: {path}')
