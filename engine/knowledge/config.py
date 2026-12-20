"""Central configuration for the knowledge layer (§46). No magic numbers elsewhere."""
from dataclasses import dataclass, field


@dataclass
class TeacherBudget:
    normal_depth: int = 8
    normal_time_ms: int = 60
    hard_depth: int = 12
    hard_time_ms: int = 150
    novel_depth: int = 14
    novel_time_ms: int = 250
    tactical_depth: int = 16
    tactical_time_ms: int = 400
    mate_depth: int = 20
    mate_time_ms: int = 800


@dataclass
class KnowledgeConfig:
    # selection thresholds
    novelty_threshold: float = 0.55
    hard_threshold: float = 0.55
    surprise_threshold: float = 1.5
    teacher_deep_threshold: float = 0.65
    gold_threshold: float = 0.75
    win_tier_forced_cp: int = 600
    win_tier_strong_cp: int = 250
    win_tier_adv_cp: int = 80
    # hard score weights (must sum ~1.0)
    w_cp_error: float = 0.30
    w_policy_error: float = 0.20
    w_value_error: float = 0.15
    w_novelty: float = 0.10
    w_tactical: float = 0.10
    w_king_attack: float = 0.10
    w_rarity: float = 0.05
    # knowledge score weights (§32)
    w_recognition: float = 0.30
    w_accuracy: float = 0.25
    w_generalization: float = 0.20
    w_conversion: float = 0.15
    w_stability: float = 0.10
    # storage caps
    max_gold_size: int = 200000
    max_hard_size: int = 500000
    max_novel_size: int = 500000
    max_positions: int = 5000000
    # replay distribution (§28) — weights, normalized at use
    replay_weights: dict = field(default_factory=lambda: {
        "normal": 0.40, "hard": 0.15, "novel": 0.10, "gold": 0.10,
        "tactical": 0.10, "model_error": 0.10, "contrastive": 0.05,
    })
    # sampling guards (§11)
    max_sample_freq: int = 8
    per_position_cap: int = 32
    per_pattern_cap: int = 50000
    # variant generation (§14-16)
    neighbor_count: int = 4
    contrastive_count: int = 2
    synthetic_variant_count: int = 3
    # error memory (§9, §29-30)
    regression_weight: float = 2.0
    repeat_error_weight: float = 6.0
    priority_decay: float = 0.97
    mastered_streak: int = 3
    # pipeline
    teacher_budget: TeacherBudget = field(default_factory=TeacherBudget)
    fast_batch_size: int = 4096
    select_top_k: int = 256
    ann_reservoir: int = 200000
    checkpoint_interval: int = 5000
    # worker auto-selection (§34 + profiling rule)
    worker_candidates: tuple = (1, 2, 4, 8, 12, 16)
    worker_peak_ratio: float = 0.90
    default_workers: int = 8


DEFAULT_CONFIG = KnowledgeConfig()
