"""Adapter for local Hugging Face transformer models.

The adapter is a thin, unified-interface wrapper around
:class:`arena.hf_manager.HuggingFaceModelManager`, which owns dependencies,
download (+ real progress + resume + verification), load/unload and delete.

Rules that matter for an honest benchmark:
  * No model is downloaded implicitly; only an explicit download() does it.
  * A model is never reported as downloaded/ready unless the files are really
    present AND (for "ready") a real health check passed.
  * Inference is local (transformers). As with Ollama we pass ONLY the minimal
    position state (FEN + legal move list); no chess strategy is injected, and
    an illegal answer is a failure, not a substitution.
"""

from __future__ import annotations

import json
import os
import re
import time

import chess

from arena.model import (
    ChessModel,
    ModelInfo,
    ModelStatus,
    IllegalMoveError,
    ModelUnavailableError,
    InferenceError,
)
from arena.hf_manager import (
    HuggingFaceModelManager,
    get_manager,
    local_dir_for as hf_local_dir_for,
    verify_model_dir,
)


# Minimal, format-only instruction - no chess advice.
FORMAT_INSTRUCTION = (
    "The current chess position is given below as a FEN string and a list of "
    "legal moves in UCI notation. Choose one move for the side to move. "
    'Reply with ONLY a JSON object: {"move_uci": "<one legal UCI move>"}'
)


def _is_valid_model_dir(path: str) -> bool:
    ok, _ = verify_model_dir(path)
    return ok


class HuggingFaceAdapter(ChessModel):
    provider = "huggingface"
    category = "HUGGING FACE"

    def __init__(self, model_id: str, local_dir: str = None,
                 display_name: str = None, repo_id: str = None,
                 device: str = None, params_label: str = None, **kwargs):
        super().__init__(
            model_id=f"hf:{model_id}",
            name=display_name or model_id,
        )
        self.hf_id = model_id
        self.repo_id = repo_id or model_id
        self.local_dir = os.path.abspath(local_dir) if local_dir \
            else hf_local_dir_for(self.repo_id)
        self.device = device
        self.params_label = params_label
        self._tokenizer = None
        self._model = None
        self.health = {}
        self.last_inference_ms = 0.0
        self._params = None
        self.manager = get_manager(self.repo_id)

    # ---- presence / dependencies ------------------------------------------

    def downloaded(self) -> bool:
        return self.manager.downloaded()

    def download_progress(self) -> dict:
        return self.manager.progress()

    def check_dependencies(self, auto_install: bool = True) -> dict:
        return self.manager.check_dependencies(auto_install=auto_install)

    def _resolve_params(self):
        # Determine the REAL parameter count: from the loaded model if present,
        # else from the checkpoint's config.json (a tiny, size-only download).
        if self._model is not None:
            try:
                self._params = sum(p.numel() for p in self._model.parameters())
                return
            except Exception:
                pass
        if self.downloaded():
            try:
                from transformers import AutoConfig
                cfg = AutoConfig.from_pretrained(self.local_dir,
                                                 trust_remote_code=True)
                self._params = self._params_from_config(cfg.to_dict())
                return
            except Exception:
                pass
        try:
            from arena.registry import _hf_config_params
            self._params = _hf_config_params(self.repo_id)
        except Exception:
            self._params = None
    @staticmethod
    def _params_from_config(cfg: dict):
        try:
            v = cfg.get("vocab_size")
            h = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
            layers = (cfg.get("num_hidden_layers") or cfg.get("n_layer")
                      or cfg.get("num_layers"))
            inter = (cfg.get("intermediate_size") or cfg.get("n_inner")
                     or cfg.get("ffn_dim"))
            if not (v and h and layers):
                return None
            if not inter:
                inter = 4 * h
            n_heads = cfg.get("num_attention_heads") or 1
            head_dim = h // max(1, n_heads)
            kv = cfg.get("num_key_value_heads") or n_heads
            attn = h * h + 2 * h * (kv * head_dim) + h * h + 4 * h
            mlp = 2 * h * inter + inter + h
            return int(v * h + layers * (attn + mlp) + h)
        except Exception:
            return None

    def download(self, progress_cb=None) -> dict:
        """Download through the manager. Raises ModelUnavailableError only
        when the download genuinely failed verification."""
        from arena.hf_manager import model_download_lock
        with model_download_lock(self.repo_id):
            if self.downloaded():
                self.status = ModelStatus.LOADED.value
                return {"ok": True, "already": True,
                        "local_dir": self.local_dir}
            self.status = ModelStatus.DOWNLOADING.value
            result = self.manager.download_with_progress(
                progress_cb=progress_cb)
            if not result.get("ok"):
                self.status = ModelStatus.ERROR.value
                raise ModelUnavailableError(
                    result.get("error") or "download failed",
                    stage="hf_download")
            self.local_dir = self.manager.local_dir
            self.status = ModelStatus.LOADED.value
            return result

    def prepare(self, auto_download: bool = None,
                progress_cb=None) -> dict:
        """AUTO PREPARE (spec §11): CHECK -> DOWNLOAD -> VERIFY -> LOAD.

        Returns a stage report dict; raises ModelUnavailableError with a
        concrete stage/reason on failure. Never marks READY on failure.
        Respects the global AUTO_DOWNLOAD_HF default unless ``auto_download``
        is passed explicitly. Manual [DOWNLOAD] (adapter.download()) stays
        available as explicit pre-fetch.
        """
        if auto_download is None:
            try:
                from config import AUTO_DOWNLOAD_HF
            except Exception:
                AUTO_DOWNLOAD_HF = True
            auto_download = bool(AUTO_DOWNLOAD_HF)
        stages = {"repo_id": self.repo_id, "auto_download": auto_download}
        # CHECK local cache (real files, not just the directory).
        if self.downloaded():
            stages["cache"] = "hit"
        else:
            stages["cache"] = "miss"
            if not auto_download:
                self.status = ModelStatus.NOT_DOWNLOADED.value
                raise ModelUnavailableError(
                    f"model not downloaded (auto-download OFF): "
                    f"{self.repo_id}",
                    stage="hf_not_downloaded")
            self.download(progress_cb=progress_cb)
            ok, reason = self.manager.verify_download()
            stages["verify"] = reason
            if not ok:
                self.status = ModelStatus.ERROR.value
                raise ModelUnavailableError(
                    f"verification failed: {reason}", stage="hf_verify")
        self.load(auto_download=False)
        stages["status"] = self.status
        return stages

    def ensure_ready(self, auto_download: bool = None) -> dict:
        """DOWNLOAD (if needed) -> LOAD -> HEALTH_CHECK. Returns health report.

        Raises ModelUnavailableError when any stage fails; the model is READY
        only when the real health check passed.
        """
        self.prepare(auto_download=auto_download)
        report = self.health_check()
        self.health = report if isinstance(report, dict) else {}
        if not self.health.get("ready"):
            self.ready = False
            raise ModelUnavailableError(
                self.health.get("stage") or "health check failed",
                stage="hf_health")
        return self.health

    def delete(self) -> dict:
        self.unload()
        return self.manager.delete_model()

    # ---- interface ---------------------------------------------------------

    def load(self, auto_download: bool = None) -> None:
        if auto_download is None:
            try:
                from config import AUTO_DOWNLOAD_HF
            except Exception:
                AUTO_DOWNLOAD_HF = True
            auto_download = bool(AUTO_DOWNLOAD_HF)
        deps = self.manager.check_dependencies(auto_install=True)
        if not deps.get("ok"):
            raise ModelUnavailableError(
                "missing dependencies: " + ", ".join(deps.get("missing", [])) +
                (f" ({deps.get('install_error')})"
                 if deps.get("install_error") else ""),
                stage="hf_import")
        if not self.downloaded():
            if auto_download:
                # AUTO INSTALL on select (spec §1-2): plain load() also
                # self-heals a missing cache instead of forcing a manual
                # Download click first.
                self.download()
            else:
                self.status = ModelStatus.NOT_DOWNLOADED.value
                raise ModelUnavailableError(
                    f"model not downloaded (auto-download OFF, "
                    f"use Download first): {self.repo_id}",
                    stage="hf_not_downloaded")
        try:
            self._model, self._tokenizer = self.manager.load_model(device=self.device)
        except Exception as exc:
            self.ready = False
            self.status = ModelStatus.NOT_READY.value
            raise InferenceError(f"model load failed: {exc}",
                                 stage="hf_load") from exc
        try:
            self.device = str(getattr(self._model, "device",
                                      self.device or "cpu"))
        except Exception:
            self.device = self.device or "cpu"
        try:
            self._params = sum(p.numel() for p in self._model.parameters())
        except Exception:
            self._params = None
        self.ready = True
        self.status = ModelStatus.LOADED.value

    def unload(self) -> None:
        self._tokenizer = None
        self._model = None
        self.ready = False
        self.status = ModelStatus.UNKNOWN.value
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _generate(self, prompt: str) -> str:
        import torch
        if self._model is None or self._tokenizer is None:
            raise ModelUnavailableError("hf model not loaded", stage="inference")
        try:
            text = prompt
            tmpl = getattr(self._tokenizer, "chat_template", None)
            if tmpl and hasattr(self._tokenizer, "apply_chat_template"):
                try:
                    messages = [{"role": "user", "content": prompt}]
                    text = self._tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True)
                except Exception:
                    text = prompt
            inputs = self._tokenizer(text, return_tensors="pt").to(
                self._model.device)
            with torch.no_grad():
                out = self._model.generate(
                    **inputs, max_new_tokens=32, do_sample=False,
                    top_p=None, pad_token_id=self._tokenizer.eos_token_id,
                )
            gen = out[0][inputs["input_ids"].shape[1]:]
            text_out = self._tokenizer.decode(gen, skip_special_tokens=True)
            # §58-64: real tokenizer lengths (exact, not estimated).
            try:
                from arena.tokens import record_llm_usage
                record_llm_usage(
                    provider="huggingface", model=self.repo_id,
                    operation="generate",
                    prompt_tokens=int(inputs["input_ids"].shape[1]),
                    completion_tokens=int(gen.shape[0]))
            except Exception:
                pass
            return text_out
        except Exception as exc:
            raise InferenceError(f"generation failed: {exc}",
                                 stage="hf_generate") from exc

    def predict_move(self, board: chess.Board) -> chess.Move:
        if not self.ready:
            raise ModelUnavailableError("hf model not loaded", stage="inference")
        legal = {m.uci(): m for m in board.legal_moves}
        prompt = (FORMAT_INSTRUCTION + "\nFEN: " + board.fen() +
                  "\nLegal moves: " + ", ".join(legal.keys()))
        t0 = time.perf_counter()
        text = self._generate(prompt)
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        uci = self._extract_move(text)
        if uci is None:
            raise IllegalMoveError(
                f"model returned no parseable move {text[:80]!r}",
                stage="hf_parse")
        if uci not in legal:
            raise IllegalMoveError(
                f"model returned illegal move {uci!r} for {board.fen()}",
                stage="hf_illegal")
        return legal[uci]

    @staticmethod
    def _extract_move(text: str):
        if not text:
            return None
        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                for key in ("move_uci", "move", "best_move_uci", "best_move"):
                    if key in data and data[key]:
                        return str(data[key]).strip().lower()
            except Exception:
                pass
        for tok in re.findall(r"\b[a-h][1-8][a-h][1-8][qrbn]?\b", text.lower()):
            return tok
        return None

    def health_check(self, positions=None) -> dict:
        from arena.health import run_health_check
        return run_health_check(self, positions=positions)

    def get_info(self) -> ModelInfo:
        present = self.downloaded()
        loaded = self._model is not None
        ready = bool(self.ready and self.health.get("ready"))
        if ready:
            status = ModelStatus.READY.value
        elif loaded:
            status = ModelStatus.LOADED.value
        elif present:
            # files are really here, but the model has not been loaded yet
            status = ModelStatus.LOADED.value
        else:
            status = ModelStatus.NOT_DOWNLOADED.value
        return ModelInfo(
            id=self.model_id,
            name=self.name,
            provider=self.provider,
            category=self.category,
            parameters=self._params,
            size_label=self._size_label(),
            path=self.local_dir,
            status=status,
            downloaded=present,
            installed=present,
            loaded=loaded,
            ready=ready,
            device=self.device,
            dtype=("float16" if self.device == "cuda" else "float32"),
            checkpoint=self.repo_id,
            health=dict(self.health),
            extra={
                "hf_id": self.hf_id,
                "repo_id": self.repo_id,
                "local_dir": self.local_dir,
                "download_status": self.manager.progress(),
                "load_status": "loaded" if loaded else "not_loaded",
                "health_status": ("ready" if ready else
                                  ("failed" if self.health else "not_run")),
                "params_label": self.params_label,
            },
        )

    def _size_label(self) -> str:
        if self.params_label:
            return str(self.params_label)
        if self._params is None:
            self._resolve_params()
        if self._params:
            p = self._params
            if p >= 1e9:
                return f"{p / 1e9:.1f}B"
            if p >= 1e6:
                return f"~{round(p / 1e6)}M"
            return str(p)
        if self.params_label:
            return self.params_label
        m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", self.hf_id)
        if m:
            val_b = float(m.group(1))
            if val_b < 1.0:
                return f"~{round(val_b * 1000)}M"
            return f"{val_b}B"
        m = re.search(r"(\d+)\s*[mM]\b", self.hf_id)
        if m:
            return f"~{m.group(1)}M"
        return "?"
