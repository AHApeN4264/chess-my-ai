import os
import json
import threading
import chess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MEMORY_FILE = os.path.join(DATA_DIR, "experience_memory.json")


class ExperienceMemory:
    """
    Persistent Master Repertoire and Experience Memory.
    Analyzes played games, identifies proven winning moves, and allows
    the engine to reuse them instantly (0.01 ms) or prioritize them in search.
    """
    def __init__(self, memory_file=None):
        self.memory_file = memory_file or MEMORY_FILE
        self.lock = threading.Lock()
        self.memory = self._load()

    def _ensure_dir(self):
        os.makedirs(os.path.dirname(self.memory_file), exist_ok=True)

    def _load(self):
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save(self):
        try:
            self._ensure_dir()
            tmp_file = self.memory_file + ".tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(self.memory, f, indent=2, ensure_ascii=False)
            if os.path.exists(self.memory_file):
                os.replace(tmp_file, self.memory_file)
            else:
                os.rename(tmp_file, self.memory_file)
        except Exception:
            pass

    def _position_key(self, board):
        """
        Creates a compact canonical key for the board position.
        Includes piece positions, castling rights, and turn.
        """
        parts = board.fen().split(" ")
        return f"{parts[0]} {parts[1]} {parts[2]}"

    def learn_from_game(self, game_dict, auto_save=True):
        """
        Analyzes a completed game record and reinforces winning moves.
        game_dict: {
            "result": "1-0" | "0-1" | "1/2-1/2",
            "moves": [ {"fen": ..., "uci": ..., "time_ms": ..., "eval": ...}, ... ]
        }
        """
        result = game_dict.get("result", "")
        moves = game_dict.get("moves", [])
        if not moves:
            return 0

                          
        white_won = result == "1-0"
        black_won = result == "0-1"
        is_draw = result in ("1/2-1/2", "0.5-0.5")

        learned_positions = 0

        with self.lock:
            for idx, m_data in enumerate(moves):
                fen = m_data.get("fen")
                move_uci = m_data.get("move") or m_data.get("uci")
                time_ms = m_data.get("time_ms", 0.0)
                eval_cp = m_data.get("eval", 0)

                if not fen or not move_uci:
                    continue

                try:
                    board = chess.Board(fen)
                except Exception:
                    continue

                key = self._position_key(board)
                is_white_move = board.turn == chess.WHITE

                                                           
                if (is_white_move and white_won) or (not is_white_move and black_won):
                    score_outcome = 1.0
                elif is_draw:
                    score_outcome = 0.5
                else:
                    score_outcome = 0.0

                if key not in self.memory:
                    self.memory[key] = {
                        "fen": fen,
                        "best_move": move_uci,
                        "moves_stats": {}
                    }

                pos_entry = self.memory[key]
                if move_uci not in pos_entry["moves_stats"]:
                    pos_entry["moves_stats"][move_uci] = {
                        "played": 0,
                        "wins": 0,
                        "draws": 0,
                        "losses": 0,
                        "avg_eval": 0.0,
                        "avg_time_ms": 0.0,
                    }

                st = pos_entry["moves_stats"][move_uci]
                prev_n = st["played"]
                st["played"] += 1

                if score_outcome == 1.0:
                    st["wins"] += 1
                elif score_outcome == 0.5:
                    st["draws"] += 1
                else:
                    st["losses"] += 1

                st["avg_eval"] = round((st["avg_eval"] * prev_n + eval_cp) / st["played"], 1)
                st["avg_time_ms"] = round((st["avg_time_ms"] * prev_n + time_ms) / st["played"], 1)

                                                                                      
                best_m = pos_entry["best_move"]
                best_winrate = -1.0
                for cand_m, cand_st in pos_entry["moves_stats"].items():
                                                                                
                    w_rate = (cand_st["wins"] + 0.5 * cand_st["draws"]) / max(1, cand_st["played"])
                    if w_rate > best_winrate:
                        best_winrate = w_rate
                        best_m = cand_m

                pos_entry["best_move"] = best_m
                learned_positions += 1

            if auto_save:
                self._save()

        return learned_positions

    def save(self):
        """Public thread-safe save of memory to disk."""
        with self.lock:
            self._save()

    def probe_best_move(self, board, min_wins=1, min_winrate=0.60):
        """
        Queries experience memory for a proven winning move for the current position.
        Returns chess.Move or None.
        """
        key = self._position_key(board)
        with self.lock:
            pos_entry = self.memory.get(key)
            if not pos_entry:
                return None

            best_uci = pos_entry.get("best_move")
            if not best_uci:
                return None

            st = pos_entry.get("moves_stats", {}).get(best_uci, {})
            wins = st.get("wins", 0)
            played = st.get("played", 0)
            if played == 0:
                return None

            winrate = (wins + 0.5 * st.get("draws", 0)) / played
            if wins >= min_wins and winrate >= min_winrate:
                try:
                    move = chess.Move.from_uci(best_uci)
                    if move in board.legal_moves:
                        return move
                except Exception:
                    pass

        return None

    def get_move_bonus(self, board, move):
        """
        Returns ordering priority bonus for a move if it is in experience memory.
        """
        key = self._position_key(board)
        with self.lock:
            pos_entry = self.memory.get(key)
            if not pos_entry:
                return 0

            move_uci = move.uci() if hasattr(move, "uci") else str(move)
            st = pos_entry.get("moves_stats", {}).get(move_uci)
            if st and st.get("wins", 0) > 0:
                winrate = (st["wins"] + 0.5 * st.get("draws", 0)) / max(1, st["played"])
                return int(1000000 * winrate)

        return 0

    def get_memory_summary(self):
        """Returns statistics on learned positions and proven moves."""
        with self.lock:
            total_positions = len(self.memory)
            total_recorded_moves = 0
            proven_moves = 0
            for pos in self.memory.values():
                for st in pos.get("moves_stats", {}).values():
                    total_recorded_moves += st.get("played", 0)
                    if st.get("wins", 0) >= 1:
                        proven_moves += 1

            return {
                "total_positions": total_positions,
                "total_recorded_moves": total_recorded_moves,
                "proven_moves": proven_moves,
            }

    def clear(self):
        with self.lock:
            self.memory.clear()
            self._save()


                    
experience_memory = ExperienceMemory()
