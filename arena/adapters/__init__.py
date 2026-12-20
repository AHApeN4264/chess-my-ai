"""Arena model adapters.

Each adapter wraps a *kind* of model and exposes the uniform
:class:`arena.model.ChessModel` interface to the tournament engine:

    LocalNNAdapter      -> the project's own .pt checkpoints (FastNNUEEvaluator + Searcher)
    OllamaAdapter       -> Qwen and friends served by a local Ollama daemon
    HuggingFaceAdapter  -> local transformers models (safetensors/transformers dirs)
    StockfishAdapter    -> Stockfish as a REFERENCE engine only

Every adapter is responsible for its own load / unload / inference /
health-check, and — critically — for raising instead of substituting a
different model when it cannot produce a move.
"""
