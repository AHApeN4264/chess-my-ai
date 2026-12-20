"""Catalog of real, public Hugging Face causal-LM checkpoints, ordered by size.

Every entry is a genuine, public ``repo_id`` that exists on the Hub. Sizes in
the comment are the model's well-known parameter counts; the ACTUAL count is
measured from the loaded model (or its config) at runtime and shown in the UI,
so a "~10M class" entry can honestly read "11.2M" once loaded.

This is a plain data list. Nothing is hard-coded by size anywhere else: the
registry turns each row into a HuggingFaceAdapter and the UI sorts/filters by
the measured parameter count, so adding a row here (or calling
``ModelRegistry.register(...)``) is all that is needed to add a model.

Deliberately NO chess instructions accompany any of them — the benchmark
measures each model's own pretrained ability.
"""

# id == repo_id; label is a human size class (NOT a promise of exact params).
# Small-model rows below were verified against the Hub API (exist + public).
HF_CATALOG = [
    # ---- very small (< 50M, Hub-verified) --------------------------------
    {"id": "sriksven/sven-10m", "label": "~10M"},
    {"id": "liodon-ai/slm-10m", "label": "~10M"},
    {"id": "SimpleStories/SimpleStories-11M", "label": "~11M"},
    {"id": "basically-ai/Pebble-25M", "label": "~25M"},
    {"id": "harrrshall/BarunLM-35M", "label": "~35M"},
    {"id": "AhiskaAI/AhiskaAI-v0.4-35M-Base", "label": "~35M"},
    {"id": "sz14/cRia-LM-75M", "label": "~75M"},
    {"id": "omurberaisik/NoTokenLM-Gen-4.5", "label": "~?"},
    {"id": "HuggingFaceTB/SmolLM2-135M", "label": "~135M"},
    {"id": "HuggingFaceTB/SmolLM-135M", "label": "~135M"},
    {"id": "Felladrin/Minueza-32M-Base", "label": "~32M"},
    {"id": "Felladrin/Minueza-32M-Chat", "label": "~32M"},
    {"id": "PygmalionAI/pygmalion-350m", "label": "~350M"},
    {"id": "cerebras/Cerebras-GPT-111M", "label": "~111M"},
    {"id": "cerebras/Cerebras-GPT-256M", "label": "~256M"},
    {"id": "cerebras/Cerebras-GPT-590M", "label": "~590M"},
    {"id": "stanford-crfm/alias-gpt2-small-x21", "label": "~124M"},
    {"id": "openai-community/gpt2", "label": "~124M"},
    {"id": "openai-community/gpt2-medium", "label": "~355M"},
    {"id": "distilbert/distilgpt2", "label": "~82M"},

    # ---- ~300M - 1B ------------------------------------------------------
    {"id": "facebook/opt-125m", "label": "~125M"},
    {"id": "facebook/opt-350m", "label": "~350M"},
    {"id": "facebook/opt-1.3b", "label": "~1.3B"},
    {"id": "EleutherAI/pythia-70m", "label": "~70M"},
    {"id": "EleutherAI/pythia-160m", "label": "~160M"},
    {"id": "EleutherAI/pythia-410m", "label": "~410M"},
    {"id": "EleutherAI/pythia-1b", "label": "~1B"},
    {"id": "EleutherAI/gpt-neo-125M", "label": "~125M"},
    {"id": "EleutherAI/gpt-neo-1.3B", "label": "~1.3B"},
    {"id": "microsoft/phi-1_5", "label": "~1.3B"},

    # ---- 1B - 2.5B -------------------------------------------------------
    {"id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "label": "~1.1B"},
    {"id": "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", "label": "~1.1B"},
    {"id": "Qwen/Qwen3-0.6B", "label": "~0.6B"},
    {"id": "Qwen/Qwen3-1.7B", "label": "~1.7B"},
    {"id": "facebook/MobileLLM-R1-950M", "label": "~950M"},
    {"id": "Qwen/Qwen2.5-0.5B", "label": "~500M"},
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "label": "~500M"},
    {"id": "Qwen/Qwen2.5-1.5B", "label": "~1.5B"},
    {"id": "Qwen/Qwen2.5-1.5B-Instruct", "label": "~1.5B"},
    {"id": "Qwen/Qwen2.5-3B", "label": "~3B"},
    {"id": "Qwen/Qwen2.5-3B-Instruct", "label": "~3B"},
    {"id": "Qwen/Qwen2-1.5B", "label": "~1.5B"},
    {"id": "Qwen/Qwen2-1.5B-Instruct", "label": "~1.5B"},
    {"id": "microsoft/phi-2", "label": "~2.7B"},
    {"id": "stabilityai/stablelm-2-1_6b", "label": "~1.6B"},
    {"id": "stabilityai/stablelm-3b-4e1t", "label": "~3B"},
    {"id": "HuggingFaceTB/SmolLM2-360M", "label": "~360M"},
    {"id": "HuggingFaceTB/SmolLM2-360M-Instruct", "label": "~360M"},
    {"id": "HuggingFaceTB/SmolLM2-1.7B", "label": "~1.7B"},
    {"id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "label": "~1.7B"},
    {"id": "google/gemma-2b", "label": "~2.5B"},
    {"id": "google/gemma-2-2b", "label": "~2.6B"},
    {"id": "roneneldan/TinyStories-1M", "label": "~1M"},
    {"id": "roneneldan/TinyStories-3M", "label": "~3M"},
    {"id": "roneneldan/TinyStories-8M", "label": "~8M"},
    {"id": "roneneldan/TinyStories-28M", "label": "~28M"},
    {"id": "roneneldan/TinyStories-33M", "label": "~33M"},
    {"id": "roneneldan/TinyStories-1Layer-21M", "label": "~21M"},

    # ---- misc small/medium worth benchmarking ---------------------------
    {"id": "facebook/mobilellm-r1-360m", "label": "~360M"},
    {"id": "facebook/mobilellm-125m", "label": "~125M"},
    {"id": "state-spaces/mamba-130m-hf", "label": "~130M"},
    {"id": "state-spaces/mamba-370m-hf", "label": "~370M"},
    {"id": "state-spaces/mamba2-130m", "label": "~130M"},
]

# Ollama candidate tags (real tags). Installed ones are detected live.
OLLAMA_CATALOG = [
    {"tag": "qwen2.5:0.5b", "label": "Qwen2.5-0.5B"},
    {"tag": "qwen2.5:1.5b", "label": "Qwen2.5-1.5B"},
    {"tag": "qwen2.5:3b", "label": "Qwen2.5-3B"},
    {"tag": "qwen2.5:7b", "label": "Qwen2.5-7B"},
    {"tag": "qwen3:0.6b", "label": "Qwen3-0.6B"},
    {"tag": "qwen3:1.7b", "label": "Qwen3-1.7B"},
    {"tag": "llama3.2:1b", "label": "Llama-3.2-1B"},
    {"tag": "llama3.2:3b", "label": "Llama-3.2-3B"},
    {"tag": "gemma2:2b", "label": "Gemma2-2B"},
    {"tag": "phi3:mini", "label": "Phi-3-mini"},
    {"tag": "tinyllama:1.1b", "label": "TinyLlama-1.1B"},
]


def dedupe(rows):
    seen = set()
    out = []
    for r in rows:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        out.append(r)
    return out
