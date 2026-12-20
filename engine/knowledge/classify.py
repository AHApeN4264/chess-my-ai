"""Position classification: multi-tag taxonomy (§2) + win-proof tiers (§6)."""
import chess

# Full tag taxonomy. A position may carry many tags at once.
TAGS = (
    "UNKNOWN", "NOVEL", "HARD", "TACTICAL", "CHECKMATE", "KING_ATTACK",
    "SACRIFICE", "DEFENSE", "COUNTERATTACK", "ENDGAME", "OPENING",
    "MIDDLEGAME", "MATERIAL_ADVANTAGE", "MATERIAL_DISADVANTAGE",
    "PASSED_PAWN", "PROMOTION", "PIN", "FORK", "SKEWER", "DISCOVERY",
    "DOUBLE_ATTACK", "CHECK", "FORCED_WIN", "FORCED_DRAW", "BLUNDER_TRAP",
    "COMEBACK", "WINNING_POSITION", "LOST_POSITION", "DRAWISH", "SURPRISING",
)

# Win-proof tiers, weakest -> strongest (§6)
TIER_UNCLEAR = "UNCLEAR"
TIER_ADVANTAGE = "ADVANTAGE"
TIER_WINNING = "WINNING_POSITION"
TIER_STRONG = "STRONGLY_WINNING"
TIER_FORCED = "FORCED_WIN"
TIER_MATE = "MATE"
TIER_MATE_IN_N = "MATE_IN_N"


def classify(board: chess.Board, feats: dict, extra: dict = None) -> list:
    """Cheap tag classification from board + precomputed features.

    `extra` may carry teacher/model evidence: mate_in, cp, sacrifice flag,
    novelty/hard/surprise scores, swing info. Tags derived from evidence are
    merged with structural tags.
    """
    extra = extra or {}
    tags = set()
    try:
        pieces = feats.get("pieces", 32)
        if pieces >= 26:
            tags.add("OPENING")
        elif pieces <= 10:
            tags.add("ENDGAME")
        else:
            tags.add("MIDDLEGAME")
        if feats.get("in_check"):
            tags.add("CHECK")
        if feats.get("checks", 0) >= 3 or feats.get("pins", 0) >= 1 or \
                feats.get("forks", 0) >= 1 or feats.get("skewers", 0) >= 1 or \
                feats.get("discoveries", 0) >= 1 or feats.get("xray", 0) >= 2:
            tags.add("TACTICAL")
        if feats.get("forks", 0) >= 1:
            tags.add("FORK")
            tags.add("DOUBLE_ATTACK")
        if feats.get("pins", 0) >= 1:
            tags.add("PIN")
        if feats.get("skewers", 0) >= 1:
            tags.add("SKEWER")
        if feats.get("discoveries", 0) >= 1:
            tags.add("DISCOVERY")
        if feats.get("king_attackers", 0) >= 2:
            tags.add("KING_ATTACK")
        if feats.get("passed", 0) >= 1:
            tags.add("PASSED_PAWN")
        if feats.get("promotions", 0) >= 1:
            tags.add("PROMOTION")
        md = feats.get("mat_diff", 0)
        stm = feats.get("stm", 1)
        stm_md = md if stm == 1 else -md
        if stm_md >= 3:
            tags.add("MATERIAL_ADVANTAGE")
        elif stm_md <= -3:
            tags.add("MATERIAL_DISADVANTAGE")
        if feats.get("hanging", 0) >= 1 and feats.get("king_attackers", 0) >= 1:
            tags.add("DEFENSE")
        # --- evidence-driven tags ---
        if extra.get("mate_in") is not None:
            tags.add("CHECKMATE")
            tags.add("MATE")
            tags.add("FORCED_WIN")
            tags.add("TACTICAL")
        if extra.get("sacrifice"):
            tags.add("SACRIFICE")
        if extra.get("novel"):
            tags.add("NOVEL")
        if extra.get("hard"):
            tags.add("HARD")
        if extra.get("surprising"):
            tags.add("SURPRISING")
        if extra.get("forced_win"):
            tags.add("FORCED_WIN")
        if extra.get("forced_draw"):
            tags.add("FORCED_DRAW")
        if extra.get("winning"):
            tags.add("WINNING_POSITION")
        if extra.get("lost"):
            tags.add("LOST_POSITION")
        if extra.get("drawish"):
            tags.add("DRAWISH")
        if extra.get("blunder_trap"):
            tags.add("BLUNDER_TRAP")
        if extra.get("comeback"):
            tags.add("COMEBACK")
        if extra.get("counterattack"):
            tags.add("COUNTERATTACK")
        if not tags:
            tags.add("UNKNOWN")
    except Exception:
        tags.add("UNKNOWN")
    return sorted(t for t in tags if t in TAGS)


def win_tier(cp: float, mate_in=None, forced: bool = False,
             cfg=None) -> str:
    """Map teacher evidence to a win-proof tier (§6)."""
    try:
        if mate_in is not None:
            try:
                n = abs(int(mate_in))
            except Exception:
                n = 0
            return TIER_MATE_IN_N if n > 0 else TIER_MATE
        a = abs(float(cp or 0.0))
        c = cfg
        fcp = getattr(c, "win_tier_forced_cp", 600)
        scp = getattr(c, "win_tier_strong_cp", 250)
        acp = getattr(c, "win_tier_adv_cp", 80)
        if forced and a >= fcp:
            return TIER_FORCED
        if a >= fcp:
            return TIER_STRONG
        if a >= scp:
            return TIER_WINNING
        if a >= acp:
            return TIER_ADVANTAGE
        return TIER_UNCLEAR
    except Exception:
        return TIER_UNCLEAR


def is_gold_tier(tier: str) -> bool:
    return tier in (TIER_FORCED, TIER_MATE, TIER_MATE_IN_N, TIER_STRONG)


def win_probability(cp: float) -> float:
    """Logistic win probability from centipawn eval (STM perspective)."""
    try:
        import math
        return 1.0 / (1.0 + math.exp(-0.004 * float(cp)))
    except Exception:
        return 0.5
