"""Token usage tracking (§58-64).

Honesty contract:
- Local NNUE nets: tokens are NOT a natural compute unit → N/A.
  Nothing is ever recorded for them (no fake counts).
- Providers that report real counters (Ollama prompt_eval_count /
  eval_count, HF tokenizer lengths) → exact, estimated=False.
- Otherwise → estimated=True with the estimation_method stored.
  Estimates are labeled ESTIMATED everywhere they are shown.
- Local models: cost = 0 (compute time is tracked separately).
"""

from __future__ import annotations

LOCAL_NA = {"na": True, "reason": "local NNUE: tokens are N/A"}


def record_llm_usage(*, provider: str, model: str, operation: str = "",
                     prompt_tokens=None, completion_tokens=None,
                     prompt_text: str = "", completion_text: str = "",
                     cost: float = None, store=None) -> dict:
    """Record one LLM inference. Prefers real counters; else honest estimate."""
    estimated = False
    method = None
    if prompt_tokens is None or completion_tokens is None:
        # Rough char-based estimate, clearly labeled.
        pt = len(prompt_text) // 4 if prompt_text else 0
        ct = len(completion_text) // 4 if completion_text else 0
        if prompt_tokens is None:
            prompt_tokens = pt
        if completion_tokens is None:
            completion_tokens = ct
        estimated = True
        method = "chars/4"
    try:
        from arena.store import ArenaStore
        st = store or ArenaStore()
        rowid = st.record_tokens(
            provider=provider, model=model,
            prompt_tokens=int(prompt_tokens or 0),
            completion_tokens=int(completion_tokens or 0),
            estimated=estimated, estimation_method=method,
            cost=0.0 if provider in ("ollama", "huggingface", "local") else cost,
            operation=operation)
        return {"ok": True, "id": rowid, "estimated": estimated}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def ollama_counts(response) -> tuple:
    """Extract (prompt_eval_count, eval_count) from an Ollama response."""
    try:
        if isinstance(response, dict):
            return (response.get("prompt_eval_count"),
                    response.get("eval_count"))
        return (getattr(response, "prompt_eval_count", None),
                getattr(response, "eval_count", None))
    except Exception:
        return None, None
