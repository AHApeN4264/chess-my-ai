"""Chess knowledge layer: novelty/hard-example mining on top of the FAST pipeline.

Modules:
  config    - KnowledgeConfig (all thresholds/weights, no magic numbers)
  features  - cheap board features, fingerprint, embedding, tactical detectors
  classify  - position tags + win-proof tiers
  scoring   - hard/surprise/teaching/gold/win-probability scores
  db        - persistent chess_knowledge.sqlite3 (atomic, dedup, maintenance)
  novelty   - embedding ANN store + model uncertainty + teacher disagreement
  variants  - synthetic neighbors + contrastive pairs (legality-checked)
  games     - game archive, turning points, win conversion
  teachers  - adaptive teacher budget + persistent worker engines + auto workers
  sampler   - replay mix, gold buffer, pattern stats, error memory, curriculum
  pipeline  - KnowledgeMiner: FAST -> filter -> selective teacher -> DB -> replay
"""
