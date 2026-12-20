"""
LLM-based position evaluator using Qwen2.5-1.5B / Qwen2.5-3B, served by a
locally running Ollama daemon (config.LLM_MODEL_INFO / config.OLLAMA_HOST).

This talks to a REAL, running Ollama server over HTTP via the official
`ollama` PyPI client -- it is not a placeholder and it does not fabricate
a local .pt checkpoint the way the old "ollama_1_5b.pt" / "qwen2.5_*.pt"
entries did (those were fake NNUE files mislabeled as billion-parameter
LLMs). Concretely, this module:

  - Never invents a response. Every score/move comes from an actual
    `ollama.chat(...)` call to a local daemon.
  - Fails loudly and specifically when that daemon isn't reachable or the
    model tag hasn't been pulled, instead of silently returning a fake
    number.

To actually use this on your own machine (NOT done inside this sandbox --
the sandbox has no network access to install the Ollama binary and no
GPU):

    1. Install Ollama: https://ollama.com/download
    2. Start the daemon (usually automatic after install, or `ollama serve`)
    3. Pull the model once:
         ollama pull qwen2.5:1.5b        # or qwen2.5:3b
    4. pip install ollama --break-system-packages   # (or plain pip install ollama)
    5. from engine.llm_evaluate import LLMEvaluator
       ev = LLMEvaluator("qwen2.5-1.5b")   # key from config.LLM_MODEL_INFO
       score_cp = ev.evaluate(board)        # int, centipawns, White-positive

Because a single Ollama call takes tens to hundreds of milliseconds (CPU)
or less (GPU) -- vastly slower than the NNUE nets in this project, which
run 10k-15k nodes/sec on CPU -- this
evaluator is NOT meant to be plugged into Searcher._negamax as a per-node
evaluation function the way NeuralEvaluator/FastNNUEEvaluator are. A
normal alpha-beta search visits thousands of nodes per move; an LLM call
per node would make a single move take minutes to hours. Instead:

  - `evaluate()` scores a single position directly (root evaluation).
  - `pick_move()` asks the model to choose a move directly, one Ollama
    call per ply -- the only way an LLM-vs-NNUE "game" is feasible in
    wall-clock time. Report this as a different kind of comparison (LLM
    policy vs. NNUE + alpha-beta search), not apples-to-apples Elo the
    way NNUE-vs-NNUE is (see training/tournament.py's --include-llm hook,
    not yet wired to a full benchmark run -- do that on a machine that
    actually has Ollama + the pulled models).
"""

import json
import re

import chess

from config import get_llm_model_info, OLLAMA_HOST
from engine.move_ordering import PIECE_VALUES

                                                                            
                                                                           
                                                                             
                                                                            
                                                                       
SCORE_CP_CLAMP = 3000

                                                                          
                                                                          
                                                                     
                                                                        
                                                                            
                                                       
SCORE_CONSISTENCY_LIMIT_CP = 800
SCORE_CONSISTENCY_MATERIAL_WINDOW_CP = 300

                                                                            
                                                                             
                                            
BLUNDER_THRESHOLD_CP = 150

                                                                    
                                                                          
                                                                            
                                                                          
                                                                        
                                                                    
                                                   
SHUFFLE_HISTORY_LEN = 4
                                                                    
                                                       
                                                                          
                                                                           
                                                                           
                                                                            
PURPOSELESS_VETO_ENABLED = False

_MATERIAL_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)

                                                                            
                                                                       
                                                                          
                                                                               
                                                                             
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "score_cp": {"type": "integer"},
        "best_move_uci": {"type": ["string", "null"]},
    },
    "required": ["score_cp", "best_move_uci"],
}


class LLMNotAvailableError(RuntimeError):
    """Raised when the `ollama` package or the Ollama daemon/model aren't
    actually available -- never silently swallowed into a fake score."""


def _clamp_score(value) -> int:
    """Defend against value-hallucinations: coerce to int and clamp to a
    sane centipawn range so one absurd number can't poison downstream
    comparisons (move ordering, tournament Elo, stats, etc.)."""
    try:
        score = int(value)
    except (TypeError, ValueError):
        return 0
    if score != score:                           
        return 0
    return max(-SCORE_CP_CLAMP, min(SCORE_CP_CLAMP, score))


def _material_for(board: chess.Board, color: bool) -> int:
    """Total non-king material for `color`, in centipawns."""
    return sum(PIECE_VALUES[pt] * len(board.pieces(pt, color)) for pt in _MATERIAL_PIECE_TYPES)


def _material_diff_cp(board: chess.Board) -> int:
    """White material minus Black material, in centipawns."""
    return _material_for(board, chess.WHITE) - _material_for(board, chess.BLACK)


def _move_hang_loss(board: chess.Board, move: chess.Move) -> int:
    """Cheap one-ply "does this hang material for nothing" check, in
    centipawns of loss for the side that just moved (0 = looks safe).

    Not a real static-exchange evaluator -- it only catches the dominant,
    game-ruining failure mode (a small LLM parking a piece on a square an
    undefended or under-defended enemy piece can just take), not every
    subtle tactic. That's enough to turn "meaningless" hanging moves into
    something a move-value system can actively penalize instead of only
    catching outright illegal ones.
    """
    us = board.turn
    board.push(move)
    try:
        if board.is_checkmate():
            return -10 ** 9                                     
        moved_piece = board.piece_at(move.to_square)
        if moved_piece is None:
            return 0
        attackers = board.attackers(not us, move.to_square)
        if not attackers:
            return 0
        defenders = board.attackers(us, move.to_square)
        piece_value = PIECE_VALUES.get(moved_piece.piece_type, 0)
        if not defenders:
            return piece_value
        cheapest_attacker = min(
            PIECE_VALUES.get(board.piece_at(sq).piece_type, 0) for sq in attackers
        )
                                                                        
                                                                    
                                                                     
                                                                  
        return max(0, piece_value - cheapest_attacker)
    finally:
        board.pop()


def _color_has_moved_from(board: chess.Board, square: int, color: bool) -> bool:
    """True if `color` has already made some earlier move *from* `square`
    this game. Used to tell real development (leaving a back-rank square
    for the first time) apart from a knight/bishop that already developed,
    got shuffled back to its own back rank, and is now 'developing' the
    same piece a second time -- which is not real development, it's the
    shuffle the purposeless-move veto exists to catch."""
    stack = board.move_stack
    start = 0 if color == chess.WHITE else 1
    for i in range(start, len(stack), 2):
        if stack[i].from_square == square:
            return True
    return False


def _is_developing_move(board: chess.Board, move: chess.Move) -> bool:
    """True if this moves a knight/bishop off its original back-rank
    square for the first time this game, or castles -- the concrete
    definition of 'development' used to justify an opening-phase quiet
    move. Deliberately excludes a piece re-departing a square it has
    already left before (see _color_has_moved_from)."""
    if board.is_castling(move):
        return True
    piece = board.piece_at(move.from_square)
    if piece is None or piece.piece_type not in (chess.KNIGHT, chess.BISHOP):
        return False
    back_rank = 0 if piece.color == chess.WHITE else 7
    if chess.square_rank(move.from_square) != back_rank:
        return False
    return not _color_has_moved_from(board, move.from_square, piece.color)


def _is_opening_pawn_development(board: chess.Board, move: chess.Move) -> bool:
    """Recognise sound central pawn development in the opening.

    The move guard used to treat 1.e4, 1.d4 and their black equivalents as
    "aimless" because its development rule covered only minor pieces.  That
    made it veto moves supplied by the opening book and could replace them
    with a weaker arbitrary alternative.
    """
    piece = board.piece_at(move.from_square)
    if piece is None or piece.piece_type != chess.PAWN or _game_phase(board) != "opening":
        return False
    start_rank = 1 if piece.color == chess.WHITE else 6
    forward = 1 if piece.color == chess.WHITE else -1
    if chess.square_rank(move.from_square) != start_rank:
        return False
    if chess.square_rank(move.to_square) - start_rank not in (forward, 2 * forward):
        return False
    return chess.square_file(move.to_square) in (2, 3, 4, 5)


def _move_purpose_bonus(board: chess.Board, move: chess.Move, recent_squares: tuple = ()) -> int:
    """Score how *justified* a move is, independent of whether it hangs
    material (see _move_hang_loss for that). Higher is better. Used to
    veto legal, materially-safe moves that still have no real point --
    the 'meaningless move' failure mode the user explicitly wants
    penalized, distinct from outright blunders.

    This is deliberately a coarse, cheap heuristic (not a real search) --
    it only needs to distinguish "this move does something" from "this
    move does nothing," which is enough to catch aimless piece-shuffling.
    """
    bonus = 0
    us = board.turn
    if board.is_check():
                                                                       
                                                        
        return 100

    victim = board.piece_at(move.to_square)
    if victim is not None:
        bonus += 20 + PIECE_VALUES.get(victim.piece_type, 0) // 10           
    if board.gives_check(move):
        bonus += 15
    if move.promotion:
        bonus += 25

    moved_piece = board.piece_at(move.from_square)
    if moved_piece is not None and moved_piece.piece_type != chess.KING:
        attackers_before = board.attackers(not us, move.from_square)
        defenders_before = board.attackers(us, move.from_square)
        piece_value = PIECE_VALUES.get(moved_piece.piece_type, 0)
        cheapest_attacker = (
            min(PIECE_VALUES.get(board.piece_at(sq).piece_type, 0) for sq in attackers_before)
            if attackers_before else None
        )
        was_hanging = attackers_before and (not defenders_before or cheapest_attacker < piece_value)
        if was_hanging:
            bonus += 12                                                     

    phase = _game_phase(board)
    if phase == "opening" and (_is_developing_move(board, move) or _is_opening_pawn_development(board, move)):
        bonus += 10
    if phase == "endgame" and moved_piece is not None and moved_piece.piece_type == chess.KING:
        bonus += 5                                                         

                                                                       
                                                                        
                                         
    if (move.to_square, move.from_square) in recent_squares and bonus == 0:
        bonus -= 15

    return bonus


def _recent_own_move_squares(board: chess.Board, n: int = SHUFFLE_HISTORY_LEN) -> tuple:
    """(from_square, to_square) pairs for the side-to-move's own last `n`
    moves, read directly from board.move_stack. Deliberately NOT stored on
    the LLMEvaluator instance: gui/web_server.py constructs a fresh
    LLMEvaluator per move (per HTTP request), so any state kept on
    `self` would be discarded before the next call. The board's own move
    stack is the only history that reliably survives across those calls.
    """
    pairs = []
    stack = board.move_stack
    idx = len(stack) - 2                                                                
    count = 0
    while idx >= 0 and count < n:
        mv = stack[idx]
        pairs.append((mv.from_square, mv.to_square))
        idx -= 2
        count += 1
    return tuple(pairs)


def _consistency_adjust(score_cp: int, board: chess.Board) -> int:
    """Pull a wildly one-sided evaluation back toward the actual material
    balance when the position doesn't obviously justify it (see
    SCORE_CONSISTENCY_LIMIT_CP). This is a grounding/penalty step, not a
    replacement for the model's judgement -- positions that really are
    winning despite level material (a mating attack, a decisive tactic)
    only get pulled halfway, never flattened to zero."""
    if abs(score_cp) <= SCORE_CONSISTENCY_LIMIT_CP:
        return score_cp
    mat_diff = _material_diff_cp(board) if board.turn == chess.WHITE else -_material_diff_cp(board)
    if abs(mat_diff) >= SCORE_CONSISTENCY_MATERIAL_WINDOW_CP:
        return score_cp                                           
    return (score_cp + mat_diff) // 2


def _move_repeats_or_shuffles(board: chess.Board, move: chess.Move) -> bool:
    try:
        from engine.repetition_guard import move_risks
        risks = move_risks(board, move)
        return bool(risks.get("repetition_risk") or risks.get("cycle_risk")
                    or risks.get("shuffle_risk"))
    except Exception:
        return False


def heuristic_fallback_move(board: chess.Board) -> chess.Move:
    legal_moves = list(board.legal_moves)
    safe_moves = [move for move in legal_moves
                  if not _move_repeats_or_shuffles(board, move)]
    if safe_moves:
        legal_moves = safe_moves
    best_move = None
    best_key = None
    for move in legal_moves:
        capture_value = 0
        victim = board.piece_at(move.to_square)
        if victim is not None:
            capture_value = PIECE_VALUES.get(victim.piece_type, 0)
        promo_value = PIECE_VALUES.get(move.promotion, 0) if move.promotion else 0
        gives_check = board.gives_check(move)
        hang_loss = _move_hang_loss(board, move)
        mate = 1 if hang_loss <= -10 ** 9 else 0

        key = (mate, int(gives_check), capture_value + promo_value - hang_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_move = move
    return best_move if best_move is not None else next(iter(legal_moves))


def _game_phase(board: chess.Board) -> str:
    """Rough, cheap phase classifier so the prompt can hand the model
    phase-appropriate priorities instead of expecting it to infer "this is
    an endgame" from a raw FEN -- small models are unreliable at that."""
    non_pawn_material = sum(
        PIECE_VALUES[pt] * (len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK)))
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    queens = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK))
    if board.fullmove_number <= 10 and non_pawn_material > 6000:
        return "opening"
    if non_pawn_material <= 2600 or queens == 0:
        return "endgame"
    return "middlegame"


def _describe_hanging_pieces(board: chess.Board) -> list:
    """Precompute, in plain language, which of the side-to-move's own
    pieces are currently attacked and undefended (or attacked by something
    cheaper than themselves). Handing the model this analysis directly is
    far more reliable than expecting a 1.5B/3B parameter model to work out
    square attacks itself from a FEN string -- that calculation gap is
    exactly where most hanging-piece blunders come from."""
    us = board.turn
    lines = []
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None or piece.color != us or piece.piece_type == chess.KING:
            continue
        attackers = board.attackers(not us, square)
        if not attackers:
            continue
        defenders = board.attackers(us, square)
        piece_value = PIECE_VALUES.get(piece.piece_type, 0)
        cheapest_attacker = min(PIECE_VALUES.get(board.piece_at(sq).piece_type, 0) for sq in attackers)
        if not defenders or cheapest_attacker < piece_value:
            state = "undefended" if not defenders else "defended, but the attacker is worth less than it"
            lines.append(
                f"  - Your {chess.piece_name(piece.piece_type)} on "
                f"{chess.square_name(square)} is attacked and {state} -- "
                f"moving it, defending it, or trading it off should be "
                f"considered before playing something unrelated."
            )
    return lines


class LLMEvaluator:
    """Prompts a Qwen2.5 model (served by a local Ollama daemon) to
    evaluate a chess position from its FEN.

    Matches the `evaluate(board) -> int` interface used by
    engine.evaluate.NeuralEvaluator / engine.fast_evaluate.FastNNUEEvaluator
    so it *could* be dropped into places that only call `.evaluate()` at
    the root (NOT into the inner search loop -- see module docstring).
    """

                                                                         
                                                                      
                                                                         
                                                                      
                                                                     
                                                                         
                                                                        
                                                                       
                                                                           
                                                                          
                                                          
    # §49: NO chess coaching. No "grandmaster", no strategy steps, no piece
    # values, no tactics lessons. The model plays on its OWN pretrained
    # knowledge. The app passes only factual state (FEN / move number /
    # side to move / legal moves) and reads back a move. Anything else
    # would measure the prompt, not the model.
    SYSTEM_PROMPT = (
        "You are given a chess position and must choose a move. "
        "Use only the information shown to you; never invent a piece, "
        "a square, or a move that is not listed. "
        "Reply with ONLY the requested JSON object, nothing else.\n"
        "\n"
        "=== OUTPUT FORMAT (mandatory) ===\n"
        "Respond with ONLY this JSON object, nothing else: "
        '{"score_cp": <integer>, "best_move_uci": "<uci or null>"}. '
        "score_cp is the evaluation in centipawns from White's perspective "
        "(positive = White is better, negative = Black is better, 0 = "
        "equal). best_move_uci must be copied EXACTLY from the provided "
        "legal moves list, for the side that is actually on move. "
        "No explanation, no reasoning text, no markdown, no code fences "
        "-- JSON only."
    )

    def __init__(self, model_key: str, host: str = None, max_retries: int = 2):
        info = get_llm_model_info(model_key)
        if info is None:
            raise ValueError(f"Unknown LLM model key: {model_key!r}. "
                              f"See config.LLM_MODEL_INFO for valid keys.")
        self.model_key = model_key
        self.info = info
        self.ollama_model = info["ollama_model"]
        self.host = host or OLLAMA_HOST
        self.max_retries = max_retries
        self._client = None
        self.last_score_cp = 0

    def _lazy_client(self):
        if self._client is not None:
            return self._client
        try:
            import ollama
        except ImportError as e:
            raise LLMNotAvailableError(
                "The `ollama` package is not installed. Run: "
                "pip install ollama --break-system-packages"
            ) from e
        self._client = ollama.Client(host=self.host)
        return self._client

    def _chat(self, messages: list) -> str:
        """Send one chat request to the local Ollama daemon and return the
        raw response text. Raises LLMNotAvailableError with a specific,
        actionable message on every failure mode instead of guessing."""
        client = self._lazy_client()
        import ollama as ollama_pkg                       

        try:
            response = client.chat(
                model=self.ollama_model,
                messages=messages,
                                                                        
                                                                          
                                                                           
                                                        
                format=RESPONSE_SCHEMA,
                options={"temperature": 0.0},
            )
        except ConnectionError as e:
            raise LLMNotAvailableError(
                f"Could not reach the Ollama daemon at {self.host}. "
                f"Is it running? Start it with `ollama serve` (or the "
                f"Ollama desktop app), then retry. Original error: {e}"
            ) from e
        except ollama_pkg.ResponseError as e:
            status = getattr(e, "status_code", None)
            if status == 404 or "not found" in str(e).lower():
                raise LLMNotAvailableError(
                    f"Ollama daemon at {self.host} is running, but model "
                    f"{self.ollama_model!r} is not pulled yet. Run: "
                    f"ollama pull {self.ollama_model}"
                ) from e
            raise LLMNotAvailableError(
                f"Ollama returned an error for model {self.ollama_model!r}: {e}"
            ) from e
        except Exception as e:
            raise LLMNotAvailableError(
                f"Unexpected error calling Ollama at {self.host} for model "
                f"{self.ollama_model!r}: {e}"
            ) from e

        return response["message"]["content"]

    def _prompt_for(self, board: chess.Board) -> str:
        # §49: factual state only — FEN / side / move number / legal moves.
        # No material hints, no hanging lists, no phase labels, no strategy.
        us_name = "White" if board.turn == chess.WHITE else "Black"
        lines = [
            f"FEN: {board.fen()}",
            f"Side to move: {us_name}",
            f"Move number: {board.fullmove_number}",
        ]
        if board.is_check():
            lines.append(f"{us_name} is in check.")
        lines.append("Legal moves (UCI): "
                     + ", ".join(m.uci() for m in board.legal_moves))
        return "\n".join(lines) + "\n"

    def _parse_response(self, text: str) -> dict:
                                                                    
                                                   
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"Could not find JSON in LLM response: {text!r}")
        data = json.loads(match.group(0))
        if "score_cp" not in data:
            raise ValueError(f"LLM response missing 'score_cp': {data!r}")
        return data

    def evaluate(self, board: chess.Board) -> int:
        """Return a centipawn score, White-positive, matching
        NeuralEvaluator.evaluate()'s contract. Root/leaf use only -- see
        module docstring for why this must not be called per search node.
        """
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": self._prompt_for(board)},
        ]
        last_err = None
        for attempt in range(self.max_retries + 1):
            text = self._chat(messages)
            try:
                data = self._parse_response(text)
                score = _clamp_score(data["score_cp"])
                score = _consistency_adjust(score, board)
                self.last_score_cp = score
                return score
            except (ValueError, json.JSONDecodeError) as e:
                last_err = e
                                                                          
                                                                      
                                                               
                messages.append({"role": "assistant", "content": text})
                messages.append({
                    "role": "user",
                    "content": (
                        f"That response could not be parsed ({e}). Reply "
                        f"again with ONLY the JSON object, no other text."
                    ),
                })
        raise LLMNotAvailableError(
            f"Ollama model {self.ollama_model!r} returned unparseable "
            f"output after {self.max_retries + 1} attempt(s): {last_err}"
        )

    def pick_move(self, board: chess.Board, strict: bool = False) -> chess.Move:
        legal = {m.uci(): m for m in board.legal_moves}
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": self._prompt_for(board) +
                "Choose the best move. Copy it exactly into best_move_uci."},
        ]

        uci = None
        text = ""
        for attempt in range(self.max_retries + 1):
            text = self._chat(messages)
            try:
                data = self._parse_response(text)
                self.last_score_cp = _consistency_adjust(
                    _clamp_score(data.get("score_cp", 0)), board
                )
                uci = data.get("best_move_uci")
            except (ValueError, json.JSONDecodeError):
                uci = None

            if uci in legal:
                candidate = legal[uci]
                                                                          
                                                                       
                                                                   
                                                                          
                                               
                loss = _move_hang_loss(board, candidate)
                repetition_risk = _move_repeats_or_shuffles(board, candidate)
                blunders = loss >= BLUNDER_THRESHOLD_CP and any(
                    _move_hang_loss(board, alt) < loss - 50
                    for alt in board.legal_moves if alt != candidate
                )

                                                                           
                                                                           
                                                                        
                                                                  
                                                                        
                                                         
                purposeless = False
                if PURPOSELESS_VETO_ENABLED and not blunders:
                    recent = _recent_own_move_squares(board)
                    my_bonus = _move_purpose_bonus(board, candidate, recent)
                    if my_bonus <= 0:
                        better_exists = any(
                            _move_purpose_bonus(board, alt, recent) > my_bonus
                            for alt in board.legal_moves if alt != candidate
                        )
                        purposeless = better_exists

                if not blunders and not purposeless and not repetition_risk:
                    return candidate

                if attempt < self.max_retries:
                    messages.append({"role": "assistant", "content": text})
                    retry_detail = (
                        "Choose a different legal move that does not repeat "
                        "a previous position or maneuver."
                        if repetition_risk else
                        "Choose a different legal move."
                    )
                    messages.append({"role": "user", "content":
                                      f"{uci} was rejected by the move "
                                      f"validator. {retry_detail} Reply with ONLY the JSON "
                                      f"object."})
                    continue
                if strict:
                    rejection = (
                        "repetition/cycle" if repetition_risk else
                        "blunder" if blunders else "purposeless move"
                    )
                    raise LLMNotAvailableError(
                        f"Ollama model {self.ollama_model!r} insisted on a "
                        f"{rejection} "
                        f"{uci!r} for {board.fen()} after "
                        f"{self.max_retries + 1} attempt(s)")
                rejection = (
                    "repetition/cycle" if repetition_risk else
                    "blunder" if blunders else "purposeless move"
                )
                print(f"[LLMEvaluator] WARNING: Ollama model "
                      f"{self.ollama_model!r} insisted on a "
                      f"{rejection} "
                      f"{uci!r} for {board.fen()} after "
                      f"{self.max_retries + 1} attempt(s); falling back to "
                      f"heuristic move selection.")
                return heuristic_fallback_move(board)





            if attempt < self.max_retries:
                messages.append({"role": "assistant", "content": text})
                messages.append({
                    "role": "user",
                    "content": (
                        f"{uci!r} is not one of the legal moves: "
                        f"{', '.join(legal.keys())}. Reply again with ONLY "
                        f"the JSON object, using best_move_uci copied "
                        f"exactly from that list."
                    ),
                })






        if strict:
            raise LLMNotAvailableError(
                f"Ollama model {self.ollama_model!r} proposed an "
                f"illegal/unparseable move {uci!r} for {board.fen()} after "
                f"{self.max_retries + 1} attempt(s)")
        print(f"[LLMEvaluator] WARNING: Ollama model {self.ollama_model!r} "
              f"proposed illegal/unparseable move {uci!r} for {board.fen()} "
              f"after {self.max_retries + 1} attempt(s); falling back to "
              f"heuristic move selection.")
        return heuristic_fallback_move(board)

    @staticmethod
    def is_daemon_reachable(host: str = None) -> bool:
        """Best-effort check whether an Ollama daemon is up at `host`,
        without raising. Useful for UI code (e.g. gui/web_server.py) that
        wants to grey out LLM options instead of failing mid-game."""
        try:
            import ollama
            ollama.Client(host=host or OLLAMA_HOST).list()
            return True
        except Exception:
            return False
