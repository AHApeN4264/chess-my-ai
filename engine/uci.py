import os
import sys
import threading
from collections import deque
import chess
import torch
from config import BEST_MODEL_PATH, CURRENT_MODEL_PATH, MODELS_DIR, resolve_device, get_device_mode, HASH_SIZE_MB
from model.network import build_model_from_size
from engine.evaluate import NeuralEvaluator
from engine.fast_evaluate import FastNNUEEvaluator
from engine.search import Searcher, SearchLimits


ENGINE_NAME = "ChessNNUE"
ENGINE_AUTHOR = "ChessAI"


class UCIEngine:
    def __init__(self, model_path=None, device=None, cautious=False, hash_size_mb=None, evaluator=None):
        explicit_device = str(device).strip().lower() if device is not None else ""
        self._auto_device_requested = (
            (device is None and get_device_mode() == "auto")
            or explicit_device == "auto")
        if device is None or explicit_device == "auto":
            self.device = resolve_device(device)
        else:
            self.device = device
        self.cautious = cautious
        # With an injected evaluator the path is a search-profile identifier;
        # no checkpoint is loaded in this branch. Normal loads remain strict.
        self.model_path = (self._resolve_model_path(model_path) if evaluator is None
                           else model_path or BEST_MODEL_PATH)
        self.model = None
        if evaluator is not None:
            self.evaluator = evaluator
        else:
            try:
                self.evaluator = FastNNUEEvaluator(
                    self.model_path, device=self.device)
            except Exception as exc:
                if (self._auto_device_requested
                        and str(self.device).lower().startswith("cuda")):
                    print(f"[DEVICE] Auto CUDA initialization failed; "
                          f"using CPU: {type(exc).__name__}: {exc}",
                          flush=True)
                    self.device = "cpu"
                    self.evaluator = FastNNUEEvaluator(
                        self.model_path, device="cpu")
                else:
                    raise
        self.searcher = Searcher(self.evaluator, hash_size_mb=hash_size_mb if hash_size_mb is not None else HASH_SIZE_MB, model_path=self.model_path)
        self.board = chess.Board()
        self.search_thread = None
        self.stop_event = threading.Event()
        self.search_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._generation = 0
        self._active_search = None
        self._clear_search_state_pending = False

    def _resolve_model_path(self, path):
        # P0-17: explicit path wins; default is V8; NO silent substitution
        # with older models. Missing V8 -> MODEL NOT FOUND.
        if path:
            if os.path.exists(path):
                return path
            raise FileNotFoundError(f"MODEL NOT FOUND: {path}")
        if BEST_MODEL_PATH and os.path.exists(BEST_MODEL_PATH):
            return BEST_MODEL_PATH
        raise FileNotFoundError(
            "MODEL NOT FOUND: models/v8_3m_strong.pt is required. "
            "No automatic substitution with older models.")

    def load_model(self, path):
        model_path = self._resolve_model_path(path)
        with self._state_lock:
            if self._active_search is not None:
                raise RuntimeError("Cannot change model while a search is active")
        with self.search_lock:
            with self._state_lock:
                if self._active_search is not None:
                    raise RuntimeError("Cannot change model while a search is active")
                policy_request = getattr(self.searcher, "_policy_active", None)
                if policy_request is not None and not policy_request["done"].is_set():
                    raise RuntimeError("Cannot change model while policy inference is active")
                evaluator = FastNNUEEvaluator(model_path, device=self.device)
                self.model_path = model_path
                self.evaluator = evaluator
                self.searcher.evaluator = evaluator
                self.searcher.model_path = model_path
                self.searcher.tt.clear()
                self.searcher.orderer.clear()
                self.searcher._eval_cache.clear()
                self.searcher._eval_cache_hits = 0
                self.searcher._eval_cache_unique = 0
                self.searcher._eval_cost_samples = deque(maxlen=32)
                evaluator._search_eval_cost_samples = self.searcher._eval_cost_samples
                self.searcher._root_policy_cache.clear()
                self.searcher.policy_telemetry.clear()
                self.searcher._search_generation += 1

    def cmd_uci(self):
        print(f"id name {ENGINE_NAME}")
        print(f"id author {ENGINE_AUTHOR}")
        print("option name Hash type spin default 128 min 1 max 4096")
        print("option name Threads type spin default 1 min 1 max 1")
        print("uciok")
        sys.stdout.flush()

    def cmd_isready(self):
        print("readyok")
        sys.stdout.flush()

    def cmd_ucinewgame(self):
        self._cancel_active_search(invalidate=True)
        with self._state_lock:
            self.board = chess.Board()
            if self.search_thread is not None and self.search_thread.is_alive():
                self._clear_search_state_pending = True
                return
        self._clear_search_state()

    def _clear_search_state(self):
        with self.search_lock:
            self.searcher.tt.clear()
            self.searcher.orderer.clear()
            self.searcher._eval_cache.clear()

    def _cancel_active_search(self, invalidate=False):
        with self._state_lock:
            active = self._active_search
            if invalidate:
                self._generation += 1
            if active is not None:
                active["stop_event"].set()
                self.stop_event = active["stop_event"]
        if active is not None:
            self.searcher.stop()

    def cmd_position(self, tokens):
        if not tokens:
            return
        idx = 0
        if tokens[idx] == "startpos":
            candidate = chess.Board()
            idx += 1
        elif tokens[idx] == "fen":
            idx += 1
            fen_tokens = []
            while idx < len(tokens) and tokens[idx] != "moves":
                fen_tokens.append(tokens[idx])
                idx += 1
            candidate = chess.Board(" ".join(fen_tokens))
        else:
            return
        if idx < len(tokens) and tokens[idx] == "moves":
            idx += 1
            for move_str in tokens[idx:]:
                try:
                    move = chess.Move.from_uci(move_str)
                    if move in candidate.legal_moves:
                        candidate.push(move)
                except Exception:
                    break
        self._cancel_active_search(invalidate=True)
        with self._state_lock:
            self.board = candidate

    def parse_go(self, tokens):
        limits = SearchLimits()
        idx = 0
        while idx < len(tokens):
            token = tokens[idx]
            if token in ("depth", "movetime", "nodes", "wtime", "btime", "winc", "binc") and idx + 1 < len(tokens):
                idx += 1
                value = int(tokens[idx])
                setattr(limits, token, value)
            elif token == "infinite":
                limits.infinite = True
            idx += 1
        return limits

    def cmd_go(self, tokens):
        previous = self.search_thread
        if previous is not None and previous.is_alive():
            self._cancel_active_search(invalidate=True)
            previous.join(timeout=0.1)
            if previous.is_alive():
                print("info string previous search is still stopping; new go refused")
                sys.stdout.flush()
                return

        limits = self.parse_go(tokens)
        if self._clear_search_state_pending:
            self._clear_search_state()
            self._clear_search_state_pending = False
        with self._state_lock:
            self._generation += 1
            generation = self._generation
            stop_event = threading.Event()
            self.stop_event = stop_event
            limits.cancel_event = stop_event
            board_copy = self.board.copy()
            active = {"generation": generation, "stop_event": stop_event}
            self._active_search = active

        def is_current():
            with self._state_lock:
                return (generation == self._generation
                        and self._active_search is active)

        def run_search():
            def on_info(depth, score, stats, pv):
                if not is_current() or stop_event.is_set():
                    return
                pv_str = " ".join(m.uci() for m in pv)
                score_str = f"cp {score}"
                if abs(score) >= 999000:
                    from config import MATE_SCORE
                    mate_in = max(1, (MATE_SCORE - abs(score) + 1) // 2)
                    sign = 1 if score > 0 else -1
                    score_str = f"mate {sign * mate_in}"
                print(f"info depth {depth} score {score_str} nodes {stats.nodes} nps {stats.nps()} pv {pv_str}")
                sys.stdout.flush()

            try:
                with self.search_lock:
                    best_move, score, pv = self.searcher.iterative_deepening(
                        board_copy, limits, on_info=on_info)
                if best_move not in board_copy.legal_moves:
                    legal = list(board_copy.legal_moves)
                    best_move = legal[0] if legal else None
                    source = self.searcher._result_source("fallback")
                else:
                    source = self.searcher.last_result_source
                if is_current():
                    print(f"info string source={source}")
                    print(f"bestmove {best_move.uci() if best_move else '0000'}")
                    sys.stdout.flush()
            except Exception as exc:
                if is_current():
                    legal = list(board_copy.legal_moves)
                    best_move = legal[0] if legal else None
                    print(f"info string search-error={type(exc).__name__}")
                    print("info string source="
                          f"{self.searcher._result_source('fallback')}")
                    print(f"bestmove {best_move.uci() if best_move else '0000'}")
                    sys.stdout.flush()
            finally:
                with self._state_lock:
                    if self._active_search is active:
                        self._active_search = None

        self.search_thread = threading.Thread(
            target=run_search, daemon=True, name="chess-uci-search")
        active["thread"] = self.search_thread
        self.search_thread.start()

    def cmd_stop(self):
        self._cancel_active_search()
        if self.search_thread is not None:
            self.search_thread.join(timeout=0.25)
            if self.search_thread.is_alive():
                print("info string stop pending; waiting for active inference")
                sys.stdout.flush()

    def cmd_quit(self):
        self.cmd_stop()

    def run(self):
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                tokens = line.split()
                command = tokens[0]
                if command == "uci": self.cmd_uci()
                elif command == "isready": self.cmd_isready()
                elif command == "ucinewgame": self.cmd_ucinewgame()
                elif command == "position": self.cmd_position(tokens[1:])
                elif command == "go": self.cmd_go(tokens[1:])
                elif command == "stop": self.cmd_stop()
                elif command == "quit": self.cmd_quit(); break
        finally:
            self.searcher.stop()
            if self.search_thread is not None and self.search_thread.is_alive():
                self.search_thread.join(timeout=5.0)

def main():
    engine = UCIEngine()
    engine.run()


if __name__ == "__main__":
    main()
