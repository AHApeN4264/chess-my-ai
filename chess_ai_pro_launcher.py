import sys

if __name__ == "__main__" and "--diagnostic-safe-mode" in sys.argv:
    from tools.diagnostic_safe_mode import main as diagnostic_safe_main
    index = sys.argv.index("--diagnostic-safe-mode")
    raise SystemExit(diagnostic_safe_main(sys.argv[index + 1:]))

import os
import base64
import json
import queue
import re
import signal
import subprocess
import sqlite3
import sys
import threading
import time
import ctypes
import shutil
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox, scrolledtext, filedialog
from gui.clipboard import copy_text
import hint_sync_ipc
from uuid import uuid4
from gui.desktop_theme import ACCENT, BORDER, MUTED, RAISED, SURFACE, TEXT, apply_desktop_theme, rook_mark, set_chess_icon, style_card_contents, style_scrolled_text, use_dark_caption

if __name__ == "__main__" and os.environ.get("CHESSNNUE_ENABLE_PYTORCH") != "1":
    os.environ["CHESSNNUE_SAFE_STOCKFISH_ONLY"] = "1"

from screen_autoplay import (ScreenAutoPlayer, install_hotkey,
                             OllamaChessAdviser, GameStateController)
from screen_autoplay import PROFILES, load_profile, save_profile


ALWAYS_ON_TOP_DEFAULT = True

LAUNCHER_SETTINGS_DEFAULTS = {
    "model": "",
    "side": "auto",
    "click_mode": "auto",
    "depth": 25,
    "hint_depth": 12,
    "movetime": 2500,
    "total_limit": 0,
    "analysis_mode": "adaptive",
    "scan": 0.05,
    "delay": 0.0,
    "ollama_model": "",
    "ollama_timeout": 18.0,
    "ollama_weight": 0.20,
    "ollama_auto_pull": True,
    "always_on_top": True,
    "auto_replay": True,
    "performance": False,
}

LAUNCHER_SETTINGS_PATH = (
    Path(__file__).resolve().parent / "data" / "autoplay" / "preferences.json")


def _launcher_choice(value, allowed, default):
    value = str(value or "").strip()
    return value if value in allowed else default


def _launcher_int(value, lo, hi, default):
    try:
        return max(lo, min(hi, int(float(value))))
    except (TypeError, ValueError):
        return default


def _launcher_float(value, lo, hi, default):
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return default


def load_launcher_settings_dict(path=None):
    """Прочитать сохранённые настройки лаунчера (валидированные).

    Возвращает полный словарь поверх LAUNCHER_SETTINGS_DEFAULTS.
    """
    merged = dict(LAUNCHER_SETTINGS_DEFAULTS)
    try:
        target = Path(path) if path is not None else LAUNCHER_SETTINGS_PATH
        data = json.loads(target.read_text(encoding="utf-8"))
        saved = data.get("launcher") if isinstance(data, dict) else None
        if not isinstance(saved, dict):
            return merged
        merged["model"] = str(saved.get("model") or "")
        merged["side"] = _launcher_choice(
            saved.get("side"), ("auto", "white", "black"), "auto")
        merged["click_mode"] = _launcher_choice(
            saved.get("click_mode"), ("auto", "clicks", "drag"), "auto")
        merged["depth"] = _launcher_int(saved.get("depth"), 1, 50, 25)
        merged["hint_depth"] = _launcher_int(saved.get("hint_depth"), 1, 50, 12)
        merged["movetime"] = _launcher_int(
            saved.get("movetime"), 300, 60000, 2500)
        merged["total_limit"] = _launcher_int(
            saved.get("total_limit"), 0, 120000, 0)
        merged["analysis_mode"] = _launcher_choice(
            saved.get("analysis_mode"),
            ("adaptive", "fixed", "auto_depth"),
            "adaptive")
        merged["depth_lo"] = _launcher_int(saved.get("depth_lo"), 1, 50, 10)
        merged["depth_hi"] = _launcher_int(saved.get("depth_hi"), 1, 50, 20)
        merged["manual_budget"] = bool(saved.get("manual_budget", False))
        merged["scan"] = _launcher_float(saved.get("scan"), 0.001, 10.0, 0.05)
        merged["delay"] = _launcher_float(
            saved.get("delay"), 0.0, 10.0, 0.0)
        merged["ollama_model"] = str(saved.get("ollama_model") or "")
        merged["ollama_timeout"] = _launcher_float(
            saved.get("ollama_timeout"), 2.0, 120.0, 18.0)
        merged["ollama_weight"] = _launcher_float(
            saved.get("ollama_weight"), 0.0, 0.60, 0.20)
        merged["ollama_auto_pull"] = bool(saved.get("ollama_auto_pull", True))
        merged["always_on_top"] = bool(saved.get("always_on_top", True))
        merged["auto_replay"] = bool(saved.get("auto_replay", True))
        merged["performance"] = bool(saved.get("performance", False))
    except (OSError, ValueError):
        pass
    return merged


def save_launcher_settings_dict(patch, path=None):
    """Атомарно сохранить настройки лаунчера (merge по ключу launcher)."""
    try:
        target = Path(path) if path is not None else LAUNCHER_SETTINGS_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        previous = {}
        try:
            previous = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(previous, dict):
                previous = {}
        except (OSError, ValueError):
            pass
        section = dict(previous.get("launcher") or {})
        if isinstance(patch, dict):
            section.update(patch)
        previous["launcher"] = section
        temporary = target.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(previous, indent=2, ensure_ascii=False),
            encoding="utf-8")
        os.replace(temporary, target)
        return True
    except Exception:
        return False


def stats_is_stale(snap):
    try:
        if not isinstance(snap, dict):
            return True
        return time.monotonic() - float(snap.get("updated_at", 0.0) or 0.0) > 1.0
    except Exception:
        return True


def format_stats_snapshot(snap):
    try:
        if not isinstance(snap, dict) or int(snap.get("schema", 0) or 0) != 1:
            return ("stats: ожидание данных…", None, True)
        if stats_is_stale(snap):
            return ("stats stale — нет свежих данных", None, True)

        def _hz(value):
            try:
                return f"{float(value):.0f}" if value is not None else "—"
            except Exception:
                return "—"

        def _ms(value):
            try:
                return f"{float(value):.0f}" if value is not None else "—"
            except Exception:
                return "—"

        try:
            _p95 = snap.get("capture_p95_ms")
            _p95_txt = f"{float(_p95):.0f}" if _p95 is not None else "—"
        except Exception:
            _p95_txt = "—"
        _backend = str(snap.get("backend") or "mss").upper()
        main = (f"{snap.get('profile') or '?'} • "
                f"backend {_backend} • "
                f"цель {_hz(snap.get('target_hz'))} Hz • "
                f"экран {_hz(snap.get('display_hz'))} Hz • "
                f"захват {_hz(snap.get('delivered_hz'))} Hz • "
                f"изменения {_hz(snap.get('content_revision_hz'))} Hz • "
                f"анализ {_hz(snap.get('processed_hz'))} Hz • "
                f"p95 {_p95_txt}ms")
        try:
            latency = (f"Last: SF {_ms(snap.get('stockfish_last_ms'))} | "
                       f"input {_ms(snap.get('input_last_ms'))} | "
                       f"verify {_ms(snap.get('verify_last_ms'))} | "
                       f"total {_ms(snap.get('end_to_end_last_ms'))} ms")
        except Exception:
            latency = ""
        try:
            second = (f"{latency} • ходов ИИ "
                      f"{int(snap.get('verified_moves', 0) or 0)} • кликов "
                      f"{int(snap.get('clicks', 0) or 0)}")
        except Exception:
            second = latency
        return (main, second, False)
    except Exception:
        return ("stats: ожидание данных…", None, True)


class ScreenAutoLauncher:

    OLLAMA_MODEL_CHOICES = {
        "Ollama — Gemma 3 12B": "gemma3:12b",
        "Ollama — Qwen3 8B": "qwen3:8b",
        "Ollama — Gemma 3 12B QAT": "gemma3:12b-it-qat",
    }

    def __init__(self, root):
        self.root = root
        apply_desktop_theme(root)
        use_dark_caption(root)
        set_chess_icon(root)
        root.title("Chess AI Pro — Screen Auto Play")


        try:
            _sw = int(root.winfo_screenwidth())
            _sh = int(root.winfo_screenheight())
            _target_w = min(760, max(750, _sw - 40))
            _target_h = min(1320, max(620, _sh - 70))
            _x = max(0, (_sw - _target_w) // 2)
            _y = max(0, (_sh - _target_h) // 2)
            root.geometry(f"{_target_w}x{_target_h}+{_x}+{_y}")
            root.minsize(750, 620)
            root.maxsize(max(_sw, 1200), max(_sh, 1500))
        except Exception:
            root.geometry("760x1150")
            root.minsize(750, 620)
            root.maxsize(1600, 1500)
        root.resizable(True, True)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._previous_sigint = None
        try:
            self._previous_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle_sigint)
        except (ValueError, OSError):
            pass

        self.worker = None
        self.hotkey_worker = None
        self.player = None
        self._board_win = None
        self._board_vars = None
        self._vision_debug_window = None
        self._vision_debug_image = None
        self._vision_debug_info = None
        self._vision_debug_photo = None
        self._vision_debug_rendered_at = None
        self._vision_debug_render_size = None
        self.vision_proc = None
        self._hint_proc = None
        self._hint_engine_proc = None
        self._hint_poll_after_id = None
        self._hint_engine_restart_count = 0
        self._hint_stop_requested = False
        self._hint_overlay_retry_at = 0.0
        self._hint_engine_log_path = None
        self._hint_engine_log_offset = 0
        self._hint_engine_log_partial = b""
        self.running = False




        self._combo_open_until = 0.0
        self.auto_replay_var = tk.BooleanVar(value=True)
        self.always_on_top_var = tk.BooleanVar(value=ALWAYS_ON_TOP_DEFAULT)
        self._pin_before_start = None
        self._topmost_indicator_var = tk.StringVar(value="Topmost: —")
        self._topmost_real_mismatch = 0
        self.realtime_profile_var = tk.StringVar(value=load_profile())
        self.performance_var = tk.BooleanVar(value=False)
        self._match_started_at = None
        self._match_finished_elapsed = None
        self._match_fullmove = 1
        self._match_turn = "white"
        self._match_last_move = None
        self.log_queue = queue.Queue()
        self._terminal_seq = 0
        self._terminal_seq_lock = threading.Lock()
        self._session_log_fh = None
        self._session_log_path = None

        main = ttk.Frame(root, padding=(18, 14))
        main.pack(fill="both", expand=True)

        title_row = ttk.Frame(main)
        title_row.pack(fill="x", pady=(0, 10))
        rook_mark(title_row).pack(side="left", padx=(0, 11))
        brand = ttk.Frame(title_row)
        brand.pack(side="left", anchor="w")
        ttk.Label(brand, text="Chess AI Pro", style="Title.TLabel").pack(anchor="w")
        ttk.Label(brand, text="Панель управления", style="Muted.TLabel").pack(anchor="w")
        self.copy_log_button = ttk.Button(
            title_row, text="Копировать лог", style="Quiet.TButton",
            command=self.copy_all_terminal)
        self.copy_log_button.pack(side="right")
        tk.Frame(main, background=BORDER, height=1).pack(fill="x", pady=(0, 6))

        review = ttk.LabelFrame(main, text="Судья хода · прямая партия", padding=(12, 8),
                                style="Card.TLabelframe")
        review.pack(fill="x", pady=(5, 4))
        self._review_session = None
        self._review_thread = None
        self._review_stop = None
        self._review_player = None
        self._review_status = tk.StringVar(value="Откройте текущую партию и запустите судью")
        self._review_latest = tk.StringVar(value="— / 10")
        self._review_detail = tk.StringVar(value="")
        self._review_line = tk.StringVar(value="")
        self._review_items = []
        self._review_last_report = None
        self._player_style_title = tk.StringVar(value="Профиль стиля загружается…")
        self._player_style_evidence = tk.StringVar(value="")
        self._player_style_share = ""
        review_header = ttk.Frame(review)
        review_header.pack(fill="x")
        ttk.Label(review_header, textvariable=self._review_latest,
                  style="Score.TLabel").pack(side="left")
        self._review_button = ttk.Button(review_header, text="Запустить судью",
                                         command=self.toggle_move_review)
        self._review_button.pack(side="right")
        self._review_report_button = ttk.Button(
            review_header, text="Открыть HTML-разбор", state="disabled",
            command=self._open_live_review_report)
        self._review_report_button.pack(side="right", padx=(0, 8))
        review_status_label = ttk.Label(review, textvariable=self._review_status)
        review_status_label.pack(anchor="w")
        review_detail_label = ttk.Label(review, textvariable=self._review_detail, wraplength=680)
        review_line_label = ttk.Label(review, textvariable=self._review_line, wraplength=680)

        def update_review_labels(*_):
            if self._review_detail.get():
                review_detail_label.pack(anchor="w", after=review_status_label)
            else:
                review_detail_label.pack_forget()
            if self._review_line.get():
                review_line_label.pack(anchor="w", after=review_detail_label
                                       if self._review_detail.get() else review_status_label)
            else:
                review_line_label.pack_forget()

        self._review_detail.trace_add("write", update_review_labels)
        self._review_line.trace_add("write", update_review_labels)
        style_frame = ttk.Frame(review)
        style_frame.pack(fill="x", pady=(7, 0))
        style_info = ttk.Frame(style_frame)
        style_info.pack(fill="x", expand=True)
        ttk.Label(style_info, textvariable=self._player_style_title,
                  style="Accent.TLabel").pack(anchor="w")
        ttk.Label(style_info, textvariable=self._player_style_evidence,
                  style="Card.Muted.TLabel", wraplength=680,
                  justify="left").pack(anchor="w", fill="x")
        style_actions = ttk.Frame(style_frame)
        style_actions.pack(fill="x", pady=(4, 0))
        style_copy = ttk.Button(style_actions, text="Скопировать профиль",
                                command=self.copy_player_style)
        style_copy.pack(side="right")
        style_refresh = ttk.Button(style_actions, text="Обновить",
                                   command=self.refresh_player_style)
        style_refresh.pack(side="right", padx=(0, 6))
        self.root.after_idle(self.refresh_player_style)
        settings = ttk.LabelFrame(main, text="Настройки", padding=10, style="Card.TLabelframe")
        settings.pack(fill="x")

        self.model_var = tk.StringVar()
        self.side_var = tk.StringVar(value="auto")
        self.click_mode_var = tk.StringVar(value="auto")
        self.depth_var = tk.IntVar(value=25)
        self.hint_depth_var = tk.IntVar(value=12)
        self.movetime_var = tk.IntVar(value=2500)
        self.depth_var.trace_add("write", self._on_depth_changed)
        self.total_limit_var = tk.IntVar(value=0)
        self.analysis_mode_var = tk.StringVar(value="adaptive")
        self.unlimited_analysis_var = tk.BooleanVar(value=True)
        # Ручной диапазон авто-глубины и ручной бюджет времени.
        self.depth_lo_var = tk.IntVar(value=10)
        self.depth_hi_var = tk.IntVar(value=20)
        self.manual_budget_var = tk.BooleanVar(value=False)
        self.scan_var = tk.DoubleVar(value=0.05)
        self.delay_var = tk.DoubleVar(value=0.0)
        self.ollama_model_var = tk.StringVar(value="")
        self.ollama_mode_var = tk.StringVar(value="off")
        self.ollama_timeout_var = tk.DoubleVar(value=18.0)
        self.ollama_weight_var = tk.DoubleVar(value=0.20)
        self.ollama_auto_pull_var = tk.BooleanVar(value=True)
        self.ollama_status_var = tk.StringVar(value="")
        self._ollama_setup_thread = None
        self._model_specs = {}
        self._base_nnue_path = None

        ttk.Label(settings, text="Модель:").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        self.model_box = ttk.Combobox(settings, textvariable=self.model_var, width=29, state="readonly")
        self.model_box.grid(row=0, column=1, columnspan=2, sticky="ew", pady=4)
        self.model_box.bind("<<ComboboxSelected>>", self._on_model_selected, add="+")

        self.model_box.bind("<ButtonPress-1>", self._combo_drop_begin, add="+")
        self.model_box.bind(
            "<<ComboboxSelected>>", self._combo_drop_end, add="+")
        self.model_box.bind("<Escape>", self._combo_drop_end, add="+")
        self.model_box.bind("<FocusOut>", self._combo_drop_focus, add="+")
        ttk.Button(settings, text="Обновить", command=self.refresh_models).grid(row=0, column=3, padx=(8, 0), pady=4)

        ttk.Label(settings, text="Играет за:").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        side_choices = ttk.Frame(settings)
        side_choices.grid(row=1, column=1, columnspan=3, sticky="w", pady=4)
        ttk.Radiobutton(
            side_choices, text="Авто (нижняя сторона)",
            variable=self.side_var, value="auto", style="Segment.TRadiobutton"
        ).pack(side="left", padx=(0, 4))
        ttk.Radiobutton(
            side_choices, text="Белых",
            variable=self.side_var, value="white", style="Segment.TRadiobutton"
        ).pack(side="left", padx=(0, 4))
        ttk.Radiobutton(
            side_choices, text="Чёрных",
            variable=self.side_var, value="black", style="Segment.TRadiobutton"
        ).pack(side="left")

        advanced_window = tk.Toplevel(root)
        advanced_window.withdraw()
        use_dark_caption(advanced_window)
        advanced_window.title("Chess AI Pro — Параметры")
        advanced_window.transient(root)
        advanced_window.protocol("WM_DELETE_WINDOW", advanced_window.withdraw)
        advanced_settings = ttk.Frame(advanced_window, padding=16)
        advanced_settings.pack(fill="both", expand=True)
        ttk.Label(advanced_settings, text="Параметры расчёта", style="Accent.TLabel").grid(
            row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))

        ttk.Label(advanced_settings, text="Глубина:").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Spinbox(advanced_settings, from_=1, to=50, increment=1, textvariable=self.depth_var, width=8).grid(row=2, column=1, sticky="w", pady=4)
        self.manual_budget_chk = ttk.Checkbutton(
            advanced_settings, text="свой бюджет", variable=self.manual_budget_var,
            command=self._on_manual_budget_changed)
        ttk.Label(advanced_settings, text="Бюджет времени (мс):").grid(row=8, column=0, sticky="w", padx=(0, 8), pady=4)
        self.manual_budget_chk.grid(row=8, column=1, sticky="w", padx=(0, 4))
        self.movetime_box = ttk.Spinbox(advanced_settings, from_=300, to=60000, increment=250,
                                        textvariable=self.movetime_var, width=10)
        self.movetime_box.grid(row=8, column=2, sticky="w", pady=4)

        ttk.Label(advanced_settings, text="Диапазон авто-глубины:").grid(row=3, column=0, sticky="w", padx=(0, 8), pady=4)
        _range_frame = ttk.Frame(advanced_settings)
        _range_frame.grid(row=3, column=1, columnspan=2, sticky="w", pady=4)
        ttk.Label(_range_frame, text="от:").pack(side="left")
        self.depth_lo_box = ttk.Spinbox(_range_frame, from_=1, to=50, increment=1,
                                        textvariable=self.depth_lo_var, width=5)
        self.depth_lo_box.pack(side="left", padx=(4, 10))
        ttk.Label(_range_frame, text="до:").pack(side="left")
        self.depth_hi_box = ttk.Spinbox(_range_frame, from_=1, to=50, increment=1,
                                        textvariable=self.depth_hi_var, width=5)
        self.depth_hi_box.pack(side="left", padx=(4, 0))

        mode_label = ttk.Label(advanced_settings, text="Режим расчёта:")
        mode_label.grid(row=4, column=0, sticky="w", padx=(0, 8), pady=4)
        self.total_limit_box = ttk.Spinbox(advanced_settings, from_=0, to=120000, increment=500,
                                           textvariable=self.total_limit_var, width=8)
        self.total_limit_box.grid(row=10, column=1, sticky="w", pady=4)
        ttk.Label(advanced_settings, text="Лимит ответа (мс):").grid(row=10, column=0, sticky="w", padx=(0, 8), pady=4)
        mode_frame = ttk.Frame(advanced_settings)
        mode_frame.grid(row=4, column=1, columnspan=3, sticky="w", pady=4)
        ttk.Radiobutton(mode_frame, text="Авто до уверенности",
                        variable=self.analysis_mode_var, value="adaptive",
                        command=self._on_analysis_mode_changed).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(mode_frame, text="Умный (авто)",
                        variable=self.analysis_mode_var, value="smart",
                        command=self._on_analysis_mode_changed).grid(row=0, column=1, sticky="w", padx=(10, 0))
        ttk.Radiobutton(mode_frame, text="Авто-глубина (от–до)",
                        variable=self.analysis_mode_var, value="auto_depth",
                        command=self._on_analysis_mode_changed).grid(row=1, column=0, sticky="w")
        ttk.Radiobutton(mode_frame, text="Фикс. время",
                        variable=self.analysis_mode_var, value="fixed",
                        command=self._on_analysis_mode_changed).grid(row=1, column=1, sticky="w", padx=(10, 0))
        mode_label.grid_remove()
        mode_frame.grid_remove()

        ttk.Label(advanced_settings, text="Повтор поиска доски (с):").grid(row=5, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Spinbox(advanced_settings, from_=0.10, to=3.00, increment=0.05, textvariable=self.scan_var, width=8).grid(row=5, column=1, sticky="w", pady=4)
        ttk.Label(advanced_settings, text="Задержка после хода (с):").grid(row=9, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Spinbox(advanced_settings, from_=0.00, to=3.00, increment=0.05, textvariable=self.delay_var, width=8).grid(row=9, column=1, sticky="w", pady=4)

        ttk.Label(advanced_settings, text="Ввод хода:").grid(row=6, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Radiobutton(
            advanced_settings, text="Авто",
            variable=self.click_mode_var, value="auto"
        ).grid(row=6, column=1, sticky="w", pady=4)
        ttk.Radiobutton(
            advanced_settings, text="2 клика",
            variable=self.click_mode_var, value="clicks"
        ).grid(row=6, column=2, sticky="w", pady=4)
        ttk.Radiobutton(
            advanced_settings, text="1 нажатие (drag)",
            variable=self.click_mode_var, value="drag"
        ).grid(row=6, column=3, sticky="w", pady=4)

        ttk.Label(advanced_settings, text="Глубина подсказок:").grid(row=7, column=0, sticky="w", padx=(0, 8), pady=4)
        self.hint_depth_box = ttk.Spinbox(
            advanced_settings, from_=1, to=50, increment=1,
            textvariable=self.hint_depth_var, width=5)
        self.hint_depth_box.grid(row=7, column=1, sticky="w", pady=4)

        for col in range(4):
            settings.columnconfigure(col, weight=1 if col == 1 else 0)

        def toggle_advanced_settings():
            advanced_window.deiconify()
            advanced_window.lift()
            advanced_window.focus_set()

        utility_row = ttk.Frame(main)
        advanced_button = ttk.Button(utility_row, text="Расширенные параметры", style="Quiet.TButton",
                                     command=toggle_advanced_settings)
        advanced_button.pack(side="left", padx=(0, 4))


        profile_frame = ttk.LabelFrame(main, text="Захват экрана", padding=10,
                                       style="Card.TLabelframe")
        profile_frame.pack(fill="x", pady=(7, 0))
        ttk.Label(profile_frame, text="Профиль ответа:", font=("Segoe UI", 10, "bold")).pack(side="left", padx=(0, 14))
        for name in PROFILES:
            ttk.Radiobutton(profile_frame, text=name, value=name, variable=self.realtime_profile_var,
                            style="Segment.TRadiobutton",
                            command=self._on_realtime_profile_changed).pack(side="left", padx=10)
        self.realtime_effective_var = tk.StringVar(value="Фактическая частота появится после запуска")
        ttk.Label(main, textvariable=self.realtime_effective_var, style="Muted.TLabel").pack(fill="x")

        actions = ttk.Frame(main)
        actions.pack(fill="x", pady=(7, 4), before=review)
        primary_actions = ttk.Frame(actions)
        primary_actions.pack(fill="x")
        secondary_actions = ttk.Frame(actions)
        secondary_actions.pack(fill="x", pady=(4, 0))
        self.start_btn = ttk.Button(primary_actions, text="Запустить автоигру", style="Primary.TButton", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(primary_actions, text="Стоп", style="Danger.TButton", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.hint_btn = ttk.Button(primary_actions, text="Подсказки", command=self.start_hints)
        self.hint_btn.pack(side="left", padx=8)
        ttk.Button(secondary_actions, text="Очистить всё",
                   command=self.clear_all_overlays).pack(side="left", padx=(0, 8))
        utility_row.pack(fill="x", pady=(4, 2))
        tools_toggle = ttk.Button(utility_row, text="Инструменты", style="Quiet.TButton",
                                  command=lambda: self._term_nb.select(self._tools_page))
        tools_toggle.pack(side="left")

        self.status = tk.StringVar(value="Готов. По умолчанию: адаптивный режим до уверенности; время хода в нём игнорируется.")
        session = ttk.Frame(main, padding=(12, 8), style="Card.TFrame")
        session.pack(fill="x", pady=(6, 4))
        session.columnconfigure(1, weight=1)
        ttk.Label(session, text="Сессия", style="Card.Accent.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 12))
        ttk.Label(session, textvariable=self.status, anchor="e", wraplength=530,
                  style="Card.Muted.TLabel").grid(row=0, column=1, sticky="ew")
        self.match_var = tk.StringVar(value="Матч: ход 1 • очередь белых • 00:00")
        ttk.Label(
            session, textvariable=self.match_var, anchor="w",
            wraplength=680, style="Card.TLabel"
        ).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.stats_var = tk.StringVar(value="Статистика: ходов ИИ 0 | среднее обдумывание — | средний полный ход — | обнаружение соперника —")
        self.elo_main_var = tk.StringVar(value="ELO: — | Партий: 0 (0W-0D-0L)")
        self.elo_live_var = tk.StringVar(value="Соперник: —")
        self.elo_cal_var = tk.StringVar(value="Калибровка: —")
        ttk.Label(session, textvariable=self.elo_main_var, anchor="w",
                  style="Card.Muted.TLabel").grid(row=2, column=0, columnspan=2, sticky="ew")

        self._term_nb = ttk.Notebook(main)
        self._term_nb.pack(fill="both", expand=True, pady=(4, 8))

        term_page = ttk.Frame(self._term_nb, padding=4)
        self._term_nb.add(term_page, text="Терминал")
        self.terminal = scrolledtext.ScrolledText(
            term_page, width=68, height=14, wrap="none", font=("Consolas", 9),
            state="normal", exportselection=True, undo=False)
        style_scrolled_text(self.terminal)


        self.terminal.bind("<Control-KeyPress>", self._terminal_control_key, add="+")
        self.terminal.bind("<<Copy>>", self._terminal_virtual_copy, add="+")
        self.terminal.bind("<KeyPress>", self._terminal_readonly_key, add="+")
        self.terminal.bind("<Button-3>", self._terminal_popup)
        self._terminal_menu = tk.Menu(self.root, tearoff=0)
        self._terminal_menu.add_command(label="Копировать", command=self.copy_terminal_selection)
        self._terminal_menu.add_command(label="Выделить всё", command=self.select_all_terminal)
        self._terminal_menu.add_command(label="Копировать всё", command=self.copy_all_terminal)
        terminal_actions = ttk.Frame(term_page)
        terminal_actions.pack(side="bottom", fill="x", pady=(3, 0))
        ttk.Button(terminal_actions, text="Копировать всё", command=self.copy_all_terminal).pack(side="left")
        ttk.Button(terminal_actions, text="Очистить терминал", command=self.clear_terminal).pack(side="left", padx=6)
        ttk.Button(terminal_actions, text="Прокрутка вниз", command=self.scroll_terminal).pack(side="left", padx=6)
        self.terminal.pack(fill="both", expand=True)

        elo_page = ttk.Frame(self._term_nb, padding=4)
        self._term_nb.add(elo_page, text="ELO")
        self._build_elo_tab(elo_page)
        for var in (self.elo_live_var, self.elo_cal_var, self.stats_var):
            ttk.Label(elo_page, textvariable=var, anchor="w",
                      wraplength=680, style="Muted.TLabel").pack(fill="x")
        review_page = ttk.Frame(self._term_nb, padding=4)
        self._term_nb.add(review_page, text="Судья")
        self._review_history = tk.Listbox(review_page, height=5, exportselection=False,
                                          background=SURFACE, foreground=TEXT,
                                          selectbackground=RAISED, selectforeground=ACCENT,
                                          relief="flat", borderwidth=0)
        self._review_history.bind("<<ListboxSelect>>", self._show_review_selection)
        review_scroll = ttk.Scrollbar(review_page, command=self._review_history.yview)
        self._review_history.configure(yscrollcommand=review_scroll.set)
        review_scroll.pack(side="right", fill="y")
        self._review_history.pack(side="left", fill="both", expand=True)
        self._tools_page = ttk.Frame(self._term_nb, padding=12)
        self._term_nb.add(self._tools_page, text="Инструменты")
        tools_actions = ttk.Frame(self._tools_page)
        tools_actions.pack(fill="x", pady=(0, 8))
        self.vision_btn = ttk.Button(tools_actions, text="Vision WS", command=self.start_vision_server)
        self.vision_btn.pack(side="left", padx=(0, 8))
        self.board_btn = ttk.Button(tools_actions, text="Внутренняя доска", command=self.toggle_board_window)
        self.board_btn.pack(side="left", padx=(0, 8))
        ttk.Button(tools_actions, text="Vision Debug", command=self.toggle_vision_debug_window).pack(side="left")
        ttk.Button(tools_actions, text="Разобрать партию", command=self.open_game_review).pack(side="left", padx=(8, 0))
        options_actions = ttk.Frame(self._tools_page)
        options_actions.pack(fill="x", pady=(0, 8))
        ttk.Checkbutton(options_actions, text="Поверх всех окон", variable=self.always_on_top_var,
                        command=self._apply_window_pin).pack(side="left", padx=(0, 8))
        ttk.Label(options_actions, textvariable=self._topmost_indicator_var,
                  style="Muted.TLabel").pack(side="left", padx=(4, 8))
        ttk.Checkbutton(options_actions, text="Автоповтор партий", variable=self.auto_replay_var,
                        command=self._on_auto_replay_changed).pack(side="left", padx=(4, 8))
        ttk.Checkbutton(options_actions, text="Быстрый режим", variable=self.performance_var).pack(side="left")
        self.manual_win_btn = ttk.Button(secondary_actions, text="Засчитать победу",
                                         command=self.record_manual_win, state="disabled")
        self.manual_hint_turn_btn = ttk.Button(
            secondary_actions, text="Мой ход · синхронизация",
            command=self.request_hint_turn_sync, state="disabled")
        self.manual_hint_turn_btn.pack(side="left", padx=(0, 8))
        self.force_repair_btn = ttk.Button(
            secondary_actions, text="Исправить / перезагрузить",
            command=self.force_repair)
        self.force_repair_btn.pack(side="left", padx=(0, 8))
        try:
            self._term_nb.bind(
                "<<NotebookTabChanged>>", self._on_term_tab_changed, add="+")
        except Exception:
            pass

        ttk.Label(main, text="F8 — глобальный стоп • все 64 клетки должны быть видимы", style="Muted.TLabel").pack(anchor="w", pady=(0, 2))

        for card in (review, settings, profile_frame):
            style_card_contents(card)

        self.refresh_models()
        self._load_launcher_settings()
        self._on_analysis_mode_changed()
        self._apply_window_pin()
        self._tick_match_clock()
        try:
            self.root.bind("<Map>", lambda _e: self._apply_window_pin(), add="+")
            self.root.bind("<Visibility>", lambda _e: self._apply_window_pin(), add="+")
            self.root.bind("<FocusOut>", lambda _e: self.root.after(25, self._apply_window_pin), add="+")
            self.root.bind("<<TopmostPin>>", lambda _e: self._apply_window_pin(), add="+")
        except Exception:
            pass
        self.root.after(750, self._topmost_watchdog)
        self.root.after(80, self._poll_log_queue)
        self.root.after(2000, self._poll_elo)
        self._watch_setting_vars()
        self.root.after(400, lambda: threading.Thread(
            target=self._cleanup_stale_overlay_processes,
            name="stale-overlay-cleanup", daemon=True).start())

    def _collect_launcher_settings(self):
        def _get(var, default=None):
            try:
                return var.get()
            except Exception:
                return default
        return {
            "model": str(_get(self.model_var, "") or ""),
            "side": str(_get(self.side_var, "auto") or "auto"),
            "click_mode": str(_get(self.click_mode_var, "auto") or "auto"),
            "depth": _get(self.depth_var, 25),
            "hint_depth": _get(self.hint_depth_var, 12),
            "movetime": _get(self.movetime_var, 2500),
            "total_limit": _get(self.total_limit_var, 0),
            "analysis_mode": self._normalize_analysis_mode(
                str(_get(self.analysis_mode_var, "adaptive") or "adaptive")),
            "depth_lo": _get(self.depth_lo_var, 10),
            "depth_hi": _get(self.depth_hi_var, 20),
            "manual_budget": bool(_get(self.manual_budget_var, False)),
            "scan": _get(self.scan_var, 0.05),
            "delay": _get(self.delay_var, 0.0),
            "ollama_model": str(_get(self.ollama_model_var, "") or ""),
            "ollama_timeout": _get(self.ollama_timeout_var, 18.0),
            "ollama_weight": _get(self.ollama_weight_var, 0.20),
            "ollama_auto_pull": bool(_get(self.ollama_auto_pull_var, True)),
            "always_on_top": bool(_get(self.always_on_top_var, True)),
            "auto_replay": bool(_get(self.auto_replay_var, True)),
            "performance": bool(_get(self.performance_var, False)),
        }

    def _save_launcher_settings(self):
        try:
            return bool(save_launcher_settings_dict(
                self._collect_launcher_settings()))
        except Exception:
            return False

    def _schedule_settings_save(self, *_):
        try:
            pending = getattr(self, "_settings_save_after_id", None)
            if pending is not None:
                try:
                    self.root.after_cancel(pending)
                except Exception:
                    pass
            self._settings_save_after_id = self.root.after(
                400, self._save_launcher_settings)
        except Exception:
            pass

    def _watch_setting_vars(self):
        try:
            watched = (
                self.model_var, self.side_var, self.click_mode_var,
                self.depth_var, self.movetime_var, self.total_limit_var,
                self.hint_depth_var,
                self.analysis_mode_var, self.scan_var, self.delay_var,
                self.ollama_model_var, self.ollama_timeout_var,
                self.ollama_weight_var, self.ollama_auto_pull_var,
                self.always_on_top_var, self.auto_replay_var,
                self.performance_var, self.realtime_profile_var,
                self.depth_lo_var, self.depth_hi_var, self.manual_budget_var,
            )
            for var in watched:
                try:
                    var.trace_add("write", self._schedule_settings_save)
                except Exception:
                    pass
        except Exception:
            pass

    def _load_launcher_settings(self, path=None):
        try:
            saved = load_launcher_settings_dict(path)
            if not isinstance(saved, dict):
                return False

            self.side_var.set(saved["side"])
            self.click_mode_var.set(saved["click_mode"])
            self.depth_var.set(saved["depth"])
            self.hint_depth_var.set(saved["hint_depth"])
            self.movetime_var.set(saved["movetime"])
            self.total_limit_var.set(saved["total_limit"])
            # Миграция: старые режимы авто-глубины -> единый auto_depth.
            self.analysis_mode_var.set(self._normalize_analysis_mode(
                saved["analysis_mode"]))
            try:
                self.depth_lo_var.set(int(saved.get("depth_lo", 10)))
            except Exception:
                self.depth_lo_var.set(10)
            try:
                self.depth_hi_var.set(int(saved.get("depth_hi", 20)))
            except Exception:
                self.depth_hi_var.set(20)
            self.manual_budget_var.set(bool(saved.get("manual_budget", False)))
            self.scan_var.set(saved["scan"])
            self.delay_var.set(saved["delay"])
            if saved.get("ollama_model"):
                self.ollama_model_var.set(saved["ollama_model"])
            self.ollama_timeout_var.set(saved["ollama_timeout"])
            self.ollama_weight_var.set(saved["ollama_weight"])
            self.ollama_auto_pull_var.set(saved["ollama_auto_pull"])
            self.always_on_top_var.set(saved["always_on_top"])
            self.auto_replay_var.set(saved["auto_replay"])
            self.performance_var.set(saved["performance"])
            try:
                label = str(saved.get("model") or "").strip()
                if label and label in getattr(self, "_model_specs", {}):
                    self.model_var.set(label)
                    self._on_model_selected()
            except Exception:
                pass
            return True
        except Exception:
            return False

    def _hard_stop_player(self, reason: str):
        player = self.player
        if player is None:
            self._worker_log(f"[terminal] {reason} -> autoplay не запущен")
            return False
        self._worker_log(f"[terminal] {reason} -> остановка Screen Auto Play")
        try:
            if hasattr(player, "request_stop"):
                player.request_stop(reason)
            else:
                player.stop_event.set()
        except Exception:
            pass
        try:
            self.status.set("Останавливаю...")
        except Exception:
            pass


        worker = self.worker
        stopped_cleanly = True
        if worker is not None and worker.is_alive():
            import time as _t
            deadline = _t.monotonic() + 6.0
            while worker.is_alive() and _t.monotonic() < deadline:
                try:
                    self.root.update()
                except Exception:
                    pass
                worker.join(timeout=0.25)
            if worker.is_alive():
                stopped_cleanly = False
                self._worker_log("[terminal] stage=worker-join "
                                 "reason=thread still alive after 6s "
                                 "action=detached (daemon); stop_event is "
                                 "set so polling/search exit on their own; "
                                 "no new clicks will happen")

        if not stopped_cleanly:
            self.status.set("Остановка запрошена, но рабочий поток ещё завершается. Новый запуск заблокирован, чтобы не было двух автоплееров одновременно.")
            self.start_btn.config(state="disabled")
            self.stop_btn.config(state="normal")
            return False
        return True

    def _stop_from_ctrl_c(self):
        return self._hard_stop_player("Ctrl+C")

    def _clipboard_set(self, text):
        if text is None:
            return False
        try:
            copy_text(self.root, text)
            return True
        except Exception as exc:
            try:
                self.status.set(f"Ошибка копирования: {exc}")
            except Exception:
                pass
            return False

    def copy_terminal_selection(self):
        try:
            ranges = self.terminal.tag_ranges("sel")
            if ranges:
                selected = self.terminal.get("sel.first", "sel.last")
                if self._clipboard_set(selected):
                    self.status.set("Выделенный текст терминала скопирован.")
                    return True


            return self.copy_all_terminal()
        except Exception:
            return self.copy_all_terminal()

    def copy_all_terminal(self):
        try:
            text = self.terminal.get("1.0", "end-1c")
            if not text.strip():
                self._copy_log_feedback("Лог пока пуст")
                return False
            if self._clipboard_set(text):
                self.status.set("Весь терминал скопирован в буфер обмена.")
                self._copy_log_feedback("Скопировано")
                return True
            self._copy_log_feedback("Ошибка копирования")
            return False
        except Exception as exc:
            self.status.set(f"Ошибка копирования: {exc}")
            self._copy_log_feedback("Ошибка копирования")
            return False

    def _copy_log_feedback(self, message):
        button = getattr(self, "copy_log_button", None)
        if button is None:
            return
        try:
            button.configure(text=message)
            previous = getattr(self, "_copy_log_reset", None)
            if previous is not None:
                self.root.after_cancel(previous)
            self._copy_log_reset = self.root.after(
                2200, lambda: button.configure(text="Копировать лог"))
        except tk.TclError:
            pass

    def select_all_terminal(self):
        try:
            self.terminal.focus_set()
            self.terminal.tag_add("sel", "1.0", "end-1c")
            self.terminal.mark_set("insert", "end-1c")
            self.terminal.see("insert")
            return True
        except Exception:
            return False

    def _terminal_control_key(self, event=None):
        if event is None:
            return "break"
        key = str(getattr(event, "keysym", "") or "").lower()
        ch = str(getattr(event, "char", "") or "").lower()
        code = int(getattr(event, "keycode", 0) or 0)
        if key in ("c", "с") or ch in ("c", "с") or code == 67:
            self.copy_terminal_selection()
            return "break"
        if key in ("a", "ф") or ch in ("a", "ф") or code == 65:
            self.select_all_terminal()
            return "break"

        if key in ("v", "м", "x", "ч") or code in (86, 88):
            return "break"
        return None

    def _terminal_virtual_copy(self, event=None):
        self.copy_terminal_selection()
        return "break"

    def _terminal_readonly_key(self, event=None):
        if event is None:
            return "break"

        if int(getattr(event, "state", 0) or 0) & 0x4:
            return None
        key = str(getattr(event, "keysym", "") or "")

        allowed = {
            "Left", "Right", "Up", "Down", "Home", "End", "Prior",
            "Next", "Shift_L", "Shift_R", "Control_L", "Control_R",
            "Escape", "Tab"
        }
        if key in allowed:
            return None

        return "break"


    def _terminal_popup(self, event=None):
        try:
            self.terminal.focus_set()
            self._terminal_menu.tk_popup(event.x_root, event.y_root)
        finally:
            try:
                self._terminal_menu.grab_release()
            except Exception:
                pass
        return "break"


    @staticmethod
    def _format_elapsed(seconds):
        seconds = max(0, int(seconds or 0))
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    def _update_match_display(self):
        try:
            if self._match_finished_elapsed is not None:
                elapsed = float(self._match_finished_elapsed)
            elif self._match_started_at is not None:
                elapsed = time.monotonic() - float(self._match_started_at)
            else:
                elapsed = 0.0
            side = "белых" if self._match_turn == "white" else "чёрных"
            last = f" • последний {self._match_last_move}" if self._match_last_move else ""
            self.match_var.set(
                f"Матч: ход {max(1, int(self._match_fullmove or 1))} • "
                f"очередь {side} • {self._format_elapsed(elapsed)}{last}"
            )
        except Exception:
            pass

    def _tick_match_clock(self):
        self._update_match_display()
        try:
            if self.root.winfo_exists():
                self.root.after(250, self._tick_match_clock)
        except tk.TclError:
            pass

    def _combo_drop_begin(self, _event=None):
        try:
            import time as _t
            self._combo_open_until = _t.monotonic() + 8.0
        except Exception:
            self._combo_open_until = 0.0
        try:
            self.root.attributes("-topmost", False)
        except Exception:
            pass
        if os.name == "nt":
            try:
                import ctypes as _ct
                hwnd = int(self.root.winfo_id())
                try:
                    _root_hwnd = int(_ct.windll.user32.GetAncestor(hwnd, 2))
                    if _root_hwnd:
                        hwnd = _root_hwnd
                except Exception:
                    pass
                _ct.windll.user32.SetWindowPos(
                    hwnd, -2, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010 | 0x0040)
            except Exception:
                pass
    def _combo_drop_end(self, _event=None):
        try:
            self._combo_open_until = 0.0
        except Exception:
            pass
        try:
            self._apply_window_pin()
        except Exception:
            pass

    def _combo_drop_focus(self, _event=None):


        try:
            import time as _t3
            self._combo_open_until = _t3.monotonic() + 4.0
        except Exception:
            pass

    def _on_realtime_profile_changed(self):
        name = self.realtime_profile_var.get()
        try:
            save_profile(name)
        except OSError as exc:
            self._worker_log(f"[realtime] profile persistence failed: {exc}")
            return
        if self.player is not None and self.running:
            self.player.request_realtime_profile(name)
            self.status.set(f"{name}: смена применится между транзакциями хода")
        else:
            self.status.set(f"{name}: сохранён для следующего запуска")

    def _apply_window_pin(self):
        try:
            import time as _t0
            if _t0.monotonic() < float(
                    getattr(self, "_combo_open_until", 0.0) or 0.0):
                return
        except Exception:
            pass
        enabled = bool(self.always_on_top_var.get())
        try:
            self.root.attributes("-topmost", enabled)
        except Exception:
            pass
        if os.name == "nt":
            try:
                self.root.update_idletasks()
                hwnd = int(self.root.winfo_id())
                try:
                    GA_ROOT = 2
                    root_hwnd = int(ctypes.windll.user32.GetAncestor(hwnd, GA_ROOT))
                    if root_hwnd:
                        hwnd = root_hwnd
                except Exception:
                    pass
                HWND_TOPMOST = -1
                HWND_NOTOPMOST = -2
                SWP_NOSIZE = 0x0001
                SWP_NOMOVE = 0x0002
                SWP_NOACTIVATE = 0x0010
                ctypes.windll.user32.SetWindowPos(
                    hwnd,
                    HWND_TOPMOST if enabled else HWND_NOTOPMOST,
                    0, 0, 0, 0,
                    SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE
                )
            except Exception:
                pass
        try:
            debug_window = getattr(self, "_vision_debug_window", None)
            if debug_window is not None and debug_window.winfo_exists():
                debug_window.attributes("-topmost", enabled)
                if enabled and debug_window.state() != "iconic":
                    debug_window.lift()
        except Exception:
            pass

    def _keep_launcher_visible_for_autoplay(self):
        # Пользователь просил: окно НЕ должно перемещаться во время само-игры.
        # Поэтому позицию/размер не трогаем — только topmost-пин.
        # Старое поведение (сдвиг в правый верхний угол) включается только
        # явным opt-in: CHESS_LAUNCHER_AUTO_MOVE=1.
        try:
            allow_move = str(os.environ.get("CHESS_LAUNCHER_AUTO_MOVE", "0")).strip() == "1"
        except Exception:
            allow_move = False
        if not allow_move:
            try:
                self.always_on_top_var.set(True)
            except Exception:
                pass
            try:
                self._apply_window_pin()
            except Exception:
                pass
            return
        self.always_on_top_var.set(True)
        self.root.update_idletasks()
        width = max(
            int(self.root.winfo_width() or 0),
            int(self.root.winfo_reqwidth() or 0), 1)
        screen_width = max(int(self.root.winfo_screenwidth() or 0), width)
        x = max(0, screen_width - width - 18)
        self.root.geometry(f"+{x}+18")
        self.root.update_idletasks()
        self._apply_window_pin()

    def _topmost_watchdog(self):
        try:
            if self.root.winfo_exists():
                try:
                    import time as _t2
                    _combo_open = _t2.monotonic() < float(
                        getattr(self, "_combo_open_until", 0.0) or 0.0)
                except Exception:
                    _combo_open = False
                if bool(self.always_on_top_var.get()) and not _combo_open and self.root.state() != "withdrawn":
                    self._apply_window_pin()
                self.root.after(750, self._topmost_watchdog)
        except tk.TclError:
            pass


    def _build_elo_tab(self, page):
        self._elo_sum_var = tk.StringVar(value="ELO: —")
        ttk.Label(page, textvariable=self._elo_sum_var, anchor="w",
                  font=("Segoe UI", 10, "bold")).pack(fill="x")
        self._elo_tot_var = tk.StringVar(value="Партий пока нет")
        ttk.Label(page, textvariable=self._elo_tot_var, anchor="w",
                  wraplength=640, style="Accent.TLabel").pack(fill="x")
        self._elo_extra_var = tk.StringVar(value="")
        ttk.Label(page, textvariable=self._elo_extra_var, anchor="w",
                  wraplength=640, style="Muted.TLabel").pack(fill="x", pady=(0, 4))

        cols = ("n", "time", "res", "opp", "delta", "rating")
        self._elo_tree = ttk.Treeview(page, columns=cols, show="headings",
                                      height=12)
        self._elo_tree.heading("n", text="#")
        self._elo_tree.heading("time", text="Время")
        self._elo_tree.heading("res", text="Результат")
        self._elo_tree.heading("opp", text="Соперник")
        self._elo_tree.heading("delta", text="Δ ELO")
        self._elo_tree.heading("rating", text="Рейтинг")
        self._elo_tree.column("n", width=36, anchor="center", stretch=False)
        self._elo_tree.column("time", width=118, anchor="center", stretch=False)
        self._elo_tree.column("res", width=92, anchor="center", stretch=False)
        self._elo_tree.column("opp", width=90, anchor="center", stretch=False)
        self._elo_tree.column("delta", width=70, anchor="center", stretch=False)
        self._elo_tree.column("rating", width=80, anchor="center", stretch=False)
        try:
            self._elo_tree.tag_configure("win", foreground=ACCENT)
            self._elo_tree.tag_configure("draw", foreground=MUTED)
            self._elo_tree.tag_configure("loss", foreground="#e87579")
        except Exception:
            pass
        _sb = ttk.Scrollbar(page, orient="vertical",
                            command=self._elo_tree.yview)
        self._elo_tree.configure(yscrollcommand=_sb.set)
        _box = ttk.Frame(page)
        _box.pack(fill="both", expand=True)
        self._elo_tree.pack(in_= _box, side="left", fill="both", expand=True)
        _sb.pack(in_= _box, side="right", fill="y")

        _row = ttk.Frame(page)
        _row.pack(fill="x", pady=(4, 0))
        ttk.Button(_row, text="Обновить",
                   command=self._refresh_elo_tab_now).pack(side="left")
        ttk.Button(_row, text="Копировать таблицу",
                   command=self._copy_elo_table).pack(side="left", padx=6)
        ttk.Button(_row, text="Анализ партии",
                   command=self.toggle_analysis_window).pack(side="left", padx=6)
        self._elo_sig = None
        self._analysis_win = None
        self._analysis_vars = None

    def toggle_analysis_window(self):
        try:
            win = getattr(self, "_analysis_win", None)
            if win is not None:
                try:
                    if int(win.winfo_exists()):
                        win.destroy()
                except Exception:
                    pass
                self._analysis_win = None
                self._analysis_vars = None
                return
        except Exception:
            pass
        try:
            win = tk.Toplevel(self.root)
            win.title("Анализ партии — ELO и позиция")
            win.geometry("620x640")
            names = ("ai", "opp", "pos", "moves")
            vars_ = {}
            for key in names:
                var = tk.StringVar(value="—")
                vars_[key] = var
                row = ttk.Frame(win)
                row.pack(fill="x", padx=8, pady=1)
                ttk.Label(row, text=key + ":", width=6, foreground="#555").pack(side="left", anchor="n")
                ttk.Label(row, textvariable=var, anchor="w", justify="left",
                          wraplength=540, font=("Consolas", 9)).pack(side="left", fill="x", expand=True)
            ttk.Button(win, text="Скрыть", command=self.toggle_analysis_window).pack(pady=6)
            self._analysis_win = win
            self._analysis_vars = vars_
            try:
                win.protocol("WM_DELETE_WINDOW", self.toggle_analysis_window)
            except Exception:
                pass
            self._refresh_analysis_window()
        except Exception:
            pass

    def _refresh_analysis_window(self):
        try:
            win = getattr(self, "_analysis_win", None)
            vars_ = getattr(self, "_analysis_vars", None)
            if win is None or vars_ is None:
                return
            try:
                if not int(win.winfo_exists()):
                    return
            except Exception:
                return
            player = getattr(self, "player", None)
            ai_txt, opp_txt, pos_txt, moves_txt = "—", "—", "—", "—"
            try:
                p = Path(__file__).resolve().parent / "data" / "autoplay" / "inner_elo.json"
                st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                rating = float((st or {}).get("rating", 1500.0))
                games = int((st or {}).get("games", 0) or 0)
                ai_txt = "рейтинг %.0f | партий %d | " % (rating, games)
            except Exception:
                ai_txt = ""
            try:
                analyzer = getattr(player, "_strength_analyzer", None) if player is not None else None
                if analyzer is None:
                    try:
                        from inner_elo import OpponentStrengthAnalyzer as _OSA
                        analyzer = _OSA()
                    except Exception:
                        analyzer = None
                if analyzer is not None:
                    try:
                        ai_sum = analyzer.summarize("ai:self")
                    except Exception:
                        ai_sum = {}
                    try:
                        if player is not None:
                            oid = player._elo_opponent_id()
                        else:
                            oid = "unknown"
                    except Exception:
                        oid = "unknown"
                    try:
                        if oid in (None, "unknown"):
                            p2 = Path(__file__).resolve().parent / "data" / "autoplay" / "inner_elo.json"
                            st2 = json.loads(p2.read_text(encoding="utf-8")) if p2.exists() else {}
                            oid = ((st2 or {}).get("live") or {}).get("oid") or oid
                    except Exception:
                        pass
                    try:
                        opp_sum = analyzer.summarize(oid)
                    except Exception:
                        opp_sum = {}
                    ai_txt += ("ACPL %(acpl)s | acc %(acc)s%% (%(m)s) | "
                              "best %(top1)s | mistakes %(mi)s | blunders %(bl)s | ходов %(n)s") % {
                        "acpl": ai_sum.get("acpl", "—"), "acc": ai_sum.get("accuracy", "—"),
                        "m": ai_sum.get("accuracy_method", "—"), "top1": ai_sum.get("top1_rate", "—"),
                        "mi": ai_sum.get("mistake_rate", "—"), "bl": ai_sum.get("blunder_rate", "—"),
                        "n": ai_sum.get("meaningful", "—")}
                    try:
                        _an = ((getattr(player, "_elo_live_moves", {}) or {}).get("analyzed", None)
                               if player is not None else None)
                        if _an is None:
                            p3 = Path(__file__).resolve().parent / "data" / "autoplay" / "inner_elo.json"
                            st3 = json.loads(p3.read_text(encoding="utf-8")) if p3.exists() else {}
                            _an = ((st3 or {}).get("live") or {}).get("analyzed", "—")
                    except Exception:
                        _an = "—"
                    opp_txt = ("оценка %(lo)s–%(hi)s conf=%(c)s (%(w)s) | ACPL %(acpl)s | acc %(acc)s%% | "
                               "best %(top1)s | mistakes %(mi)s | blunders %(bl)s | ходов %(n)s "
                               "| проанализировано %(an)s") % {
                        "lo": opp_sum.get("band_lo", "—"), "hi": opp_sum.get("band_hi", "—"),
                        "c": opp_sum.get("confidence", "—"), "w": opp_sum.get("warning", "—"),
                        "acpl": opp_sum.get("acpl", "—"), "acc": opp_sum.get("accuracy", "—"),
                        "top1": opp_sum.get("top1_rate", "—"), "mi": opp_sum.get("mistake_rate", "—"),
                        "bl": opp_sum.get("blunder_rate", "—"), "n": opp_sum.get("meaningful", "—"),
                        "an": _an}
                    try:
                        _opps = getattr(analyzer, "opponents", {}) or {}
                        _rec = _opps.get(oid, {}) or {}
                        _ml = _rec.get("moves", []) or []
                        _last = _ml[-8:]
                        if _last:
                            moves_txt = "соперник: " + ", ".join(
                                "%s(%s)" % (m.get("uci", "?"), m.get("label", "?")) for m in _last)
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                controller = getattr(player, "_realtime_controller", None) if player is not None else None
                diag = (getattr(controller, "_last_search_diag", None) or {}) if controller is not None else {}
                info = (diag.get("diag", {}) or {})
                sync = getattr(controller, "synchronizer", None) if controller is not None else None
                sstate = (sync.snapshot().get("state") if sync is not None else "—")
                clk = None
                try:
                    clk = player._own_clock_seconds(max_age_s=8.0) if player is not None else None
                except Exception:
                    clk = None
                pos_txt = ("best %(b)s | pv %(pv)s | depth %(d)s/%(s)s | nodes %(n)s | score %(sc)s | "
                           "время поиска %(t)s мс | часы %(clk)s | sync %(sync)s | режим %(mode)s") % {
                    "b": info.get("bestmove", "—"), "pv": "+".join(info.get("pv", []) or []) or "—",
                    "d": info.get("depth", "—"), "s": info.get("seldepth", "—"),
                    "n": info.get("nodes", "—"), "sc": info.get("score_cp", info.get("score_mate", "—")),
                    "t": diag.get("think_ms", "—"),
                    "clk": ("%.0fс" % clk) if clk else "—",
                    "sync": sstate, "mode": info.get("mode", "—")}
            except Exception:
                pass
            for key, val in (("ai", ai_txt), ("opp", opp_txt), ("pos", pos_txt), ("moves", moves_txt)):
                try:
                    vars_[key].set(val)
                except Exception:
                    pass
            try:
                self.root.after(2000, self._refresh_analysis_window)
            except Exception:
                pass
        except Exception:
            pass

    def _on_term_tab_changed(self, _event=None):
        try:
            if str(self._term_nb.select()) == str(self._term_nb.tabs()[1]):
                self._refresh_elo_tab_now()
        except Exception:
            pass

    def _refresh_elo_tab_now(self):
        try:
            from analysis.elo_summary import load_display_summary
            st = load_display_summary(Path(__file__).resolve().parent / "data" / "autoplay")
        except Exception:
            st = None
        self._refresh_elo_tab(st)

    @staticmethod
    def _elo_fmt_span(seconds):
        try:
            seconds = max(0, int(seconds))
        except Exception:
            return "—"
        h, rem = divmod(seconds, 3600)
        m, _ = divmod(rem, 60)
        if h:
            return f"{h}ч {m:02d}м"
        if m:
            return f"{m}м"
        return f"{seconds}с"

    def _refresh_elo_tab(self, st):
        tree = getattr(self, "_elo_tree", None)
        if tree is None:
            return
        try:
            hist = list((st or {}).get("history") or [])
            rating = float((st or {}).get("rating", 1500.0))
            live = (st or {}).get("live") or {}
            sig = (len(hist), round(rating, 1),
                   hist[-1].get("ts") if hist else None,
                   str(live.get("opp_elo")), str(live.get("S")))
            if sig == getattr(self, "_elo_sig", None):
                return
            self._elo_sig = sig
            for row in tree.get_children():
                tree.delete(row)
            if not hist and not int((st or {}).get("games", 0) or 0):
                self._elo_sum_var.set("ELO: 1500 (ещё нет партий)")
                self._elo_tot_var.set("")
                self._elo_extra_var.set("")
                return
            import datetime as _dt
            total_delta = rating - 1500.0
            span = (self._elo_fmt_span(
                (hist[-1].get("ts", 0) or 0) - (hist[0].get("ts", 0) or 0))
                    if hist else "—")
            w = int((st or {}).get("wins", 0) or 0)
            d = int((st or {}).get("draws", 0) or 0)
            l = int((st or {}).get("losses", 0) or 0)
            n = int((st or {}).get("games", 0) or 0)
            winrate = 100.0 * (w + 0.5 * d) / max(1, n)
            streak, i = 0, len(hist) - 1
            while i >= 0 and (hist[i].get("score", 0) or 0) == 1.0:
                streak += 1
                i -= 1
            opps = [e.get("opp_elo") for e in hist
                    if isinstance(e.get("opp_elo"), (int, float))]
            avg_opp = sum(opps) / len(opps) if opps else None
            best = max(hist, key=lambda e: float(e.get("delta", 0) or 0)) if hist else {}
            last5 = hist[-5:]
            l5w = sum(1 for e in last5 if (e.get("score", 0) or 0) == 1.0)
            legacy_games = int((st or {}).get("legacy_games", 0) or 0)
            legacy_text = (f"  • Подсказки ELO: {float((st or {}).get('legacy_rating', 1500.0)):.0f} "
                           f"({legacy_games} партий)" if legacy_games else "")
            self._elo_sum_var.set(
                f"ELO авто: {rating:.0f} ({total_delta:+.0f} за всё время, {span}){legacy_text}")
            total_w = w + int((st or {}).get("legacy_wins", 0) or 0)
            total_d = d + int((st or {}).get("legacy_draws", 0) or 0)
            total_l = l + int((st or {}).get("legacy_losses", 0) or 0)
            total_n = n + int((st or {}).get("legacy_games", 0) or 0)
            total_winrate = 100.0 * (total_w + 0.5 * total_d) / max(1, total_n)
            self._elo_tot_var.set(
                f"Партий всего: {total_n} ({n} авто + {total_n-n} подсказки)  •  "
                f"Побед: {total_w}  •  Ничьих: {total_d}  •  "
                f"Поражений: {total_l}  •  Набрано: {total_winrate:.0f}%  •  "
                f"Серия побед: {streak}")
            extra = (f"Средний соперник: ~{avg_opp:.0f}" if avg_opp else
                     "Средний соперник: —")
            if hist:
                extra += (f"  •  Лучшая партия: {best.get('delta', 0):+.0f} "
                          f"vs ~{best.get('opp_elo', '—')}  •  "
                          f"Последние {len(last5)}: {l5w}W")
            try:
                _s = live.get("S", None)
                _oe = live.get("opp_elo", None)
                if _s is not None:
                    extra += (f"  •  Сейчас против ~{_oe} "
                              f"(сила S={float(_s):.2f})")
            except Exception:
                pass
            self._elo_extra_var.set(extra)
            for idx, e in enumerate(hist, 1):
                try:
                    t = _dt.datetime.fromtimestamp(
                        float(e.get("ts", 0) or 0)).strftime("%d.%m %H:%M")
                except Exception:
                    t = "—"
                sc = e.get("score", 0) or 0
                if sc == 1.0:
                    res, tag = "1-0 • победа", "win"
                elif sc == 0.5:
                    res, tag = "½-½ • ничья", "draw"
                else:
                    res, tag = "0-1 • поражение", "loss"
                tree.insert("", "end", values=(
                    idx, t, res,
                    f"~{e.get('opp_elo', '—')}",
                    f"{float(e.get('delta', 0) or 0):+.1f}",
                    f"{float(e.get('rating_after', 0) or 0):.0f}"),
                    tags=(tag,))
            try:
                kids = tree.get_children()
                if kids:
                    tree.see(kids[-1])
            except Exception:
                pass
        except Exception:
            pass

    def _copy_elo_table(self):
        try:
            lines = [self._elo_sum_var.get(), self._elo_tot_var.get(),
                     self._elo_extra_var.get(), ""]
            tree = getattr(self, "_elo_tree", None)
            if tree is not None:
                lines.append("#\tВремя\tРезультат\tСоперник\tΔ ELO\tРейтинг")
                for row in tree.get_children():
                    lines.append("\t".join(
                        str(v) for v in tree.item(row, "values")))
            self.root.clipboard_clear()
            self.root.clipboard_append("\n".join(lines))
            self.status.set("ELO-таблица скопирована в буфер обмена.")
        except Exception as exc:
            self.status.set(f"Не скопировалось: {exc}")

    def _append_terminal(self, text):
        self.terminal.insert("end", self._number_terminal_line(text) + "\n")
        self.terminal.see("end")

    def _number_terminal_line(self, text):
        with self._terminal_seq_lock:
            self._terminal_seq += 1
            sequence = self._terminal_seq
        return f"[#{sequence:06d}] {text}"

    def _poll_log_queue(self):
        batch = []
        try:
            while len(batch) < 500:
                batch.append(self.log_queue.get_nowait())
        except queue.Empty:
            pass
        if batch:
            numbered = [self._number_terminal_line(line) for line in batch]
            self.terminal.insert("end", "\n".join(numbered) + "\n")
            try:
                lines = int(self.terminal.index("end-1c").split(".")[0])
                if lines > 6000:
                    self.terminal.delete("1.0", f"{lines - 5000}.0")
            except Exception:
                pass
            self.terminal.see("end")
        try:
            if self.root.winfo_exists():
                controller = getattr(self.player, "_realtime_controller", None)
                if controller is not None and (
                        time.monotonic() - float(getattr(
                            self, "_realtime_label_at", 0.0) or 0.0)) >= 0.25:
                    self._realtime_label_at = time.monotonic()
                    try:
                        snap = controller.refresh_stats_snapshot()
                    except Exception:
                        snap = {}
                    _main, _second, _stale = format_stats_snapshot(snap)
                    self.realtime_effective_var.set(_main)
                    if _second:
                        try:
                            self.stats_var.set(_second)
                        except Exception:
                            pass
                    try:
                        _real = self._topmost_real_state()
                        if _real is None:
                            self._topmost_indicator_var.set("Topmost: —")
                        elif _real.get("topmost"):
                            self._topmost_indicator_var.set("Topmost: ON")
                            self._topmost_real_mismatch = 0
                        else:
                            self._topmost_real_mismatch = int(
                                getattr(self, "_topmost_real_mismatch", 0) or 0) + 1
                            self._topmost_indicator_var.set("Topmost: OFF — восстанавливаю…")
                            if self.running:
                                self._apply_window_pin()
                    except Exception:
                        pass
                self.root.after(40 if batch else 80, self._poll_log_queue)
        except tk.TclError:
            pass

    def _live_opponent_strength_text(self):
        try:
            root = Path(__file__).resolve().parent / "data" / "autoplay"
            hint_proc = getattr(self, "_hint_engine_proc", None)
            active = []
            if self.running:
                active.append((root, os.getpid()))
            if hint_proc is not None and hint_proc.poll() is None:
                active.insert(0, (root / "hints", hint_proc.pid))
            for directory, pid in active:
                label_path = directory / "player_labels.json"
                if label_path.exists():
                    label = json.loads(label_path.read_text(encoding="utf-8"))
                    opponent = label.get("opponent") or {}
                    if label.get("pid") == pid and opponent.get("rating"):
                        suffix = "?" if opponent.get("provisional") else ""
                        return (f"Соперник: {opponent.get('name') or '—'} · "
                                f"ELO на экране {opponent['rating']}{suffix}")
        except (OSError, ValueError, TypeError):
            pass
        try:
            p = Path(__file__).resolve().parent / "data" / "autoplay" / "inner_elo.json"
            st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            live = (st or {}).get("live") or {}
        except Exception:
            live = {}
        try:
            s = live.get("S", None)
            oe = live.get("opp_elo", None)
            seen = int(live.get("seen", 0) or 0)
            analyzed = int(live.get("analyzed", 0) or 0)
            pending = int(live.get("pending", 0) or 0)
            blunders = int(live.get("blunders", 0) or 0)
            meaningful = int(live.get("meaningful", 0) or 0)
            moves = int(live.get("moves", 0) or 0)
            if oe is None and s is None:
                return None
            if oe is None:
                return (f"Соперник: ELO известен: нет • индекс S={float(s):.2f} "
                        f"(предварительно) • анализ {analyzed} (очередь {pending})")
            lo = live.get("opp_lo", None)
            hi = live.get("opp_hi", None)
            conf = live.get("conf", None)
            prov = bool(live.get("provisional", False) or seen < 6)
            band = (f"{lo}–{hi}" if lo is not None and hi is not None
                    else "—")
            acpl = live.get("acpl", None)
            acc = live.get("accuracy", None)
            parts = [f"Соперник: ELO известен: нет",
                     f"оценка ~{int(oe)} [{band}]"
                     + (" (предварительно, не рейтинг)" if prov else ""),
                     f"conf={conf}" if conf is not None else None,
                     f"S={float(s):.2f}" if s is not None else None,
                     f"ACPL {acpl}" if acpl is not None else None,
                     f"acc {acc}%" if acc is not None else None,
                     f"ходы {meaningful}/{moves}" if moves else None,
                     f"анализ {analyzed} (очередь {pending})",
                     f"зевки {blunders}"]
            return " • ".join(x for x in parts if x)
        except Exception:
            return None

    def _poll_elo(self):
        try:
            from analysis.elo_summary import load_display_summary
            st = load_display_summary(Path(__file__).resolve().parent / "data" / "autoplay")
            if st:
                r = float(st.get("rating", 1500.0))
                g = int(st.get("total_games", st.get("games", 0)) or 0)
                w = int(st.get("total_wins", st.get("wins", 0)) or 0)
                d = int(st.get("total_draws", st.get("draws", 0)) or 0)
                l = int(st.get("total_losses", st.get("losses", 0)) or 0)
                dl = float(st.get("last_delta", 0.0) or 0.0)
                lr = str(st.get("last_result") or "—")
                ds = f"{dl:+.1f}" if dl else "±0"
                self.elo_main_var.set(
                    f"ELO авто: {r:.1f} ({ds} за {lr}) | Всего партий: {g} "
                    f"({w}W-{d}D-{l}L)")
                live = st.get("live") or {}
                live_text = self._live_opponent_strength_text()
                if live_text is not None:
                    self.elo_live_var.set(live_text)
                else:
                    self.elo_live_var.set("Соперник: оценка ожидается")
                up = int(st.get("upsets", 0) or 0)
                upp = int(st.get("upset_penalties", 0) or 0)
                ov = int(st.get("overestimates", 0) or 0)
                ovp = int(st.get("over_penalties", 0) or 0)
                thr = float(st.get("fast_threshold", 0.65) or 0.65)
                self.elo_cal_var.set(
                    f"Ошибки оценки: считал слабым и проиграл — {up} "
                    f"(штраф {upp}) • считал сильным, а он слабый — {ov} "
                    f"(штраф {ovp}) • порог fast {thr:.2f}")
                self._refresh_elo_tab(st)
            else:
                self.elo_main_var.set("ELO: 1500 (ещё нет партий)")
                self.elo_live_var.set(self._live_opponent_strength_text() or "Соперник: оценка ожидается")
                self.elo_cal_var.set("Калибровка: —")
                self._refresh_elo_tab(None)
        except Exception:
            pass
        try:
            if self.root.winfo_exists():
                self.root.after(2000, self._poll_elo)
        except tk.TclError:
            pass

    def _tk_handle(self):
        try:
            return int(self.root.winfo_id() or 0)
        except Exception:
            return 0

    def _tk_pin_event(self):
        try:
            self.root.event_generate("<<TopmostPin>>", when="tail")
        except Exception:
            pass

    def _topmost_real_state(self):
        try:
            if os.name != "nt":
                return None
            hwnd = self._tk_handle()
            if not hwnd:
                return None
            root_hwnd = int(ctypes.windll.user32.GetAncestor(hwnd, 2) or 0) or hwnd
            style = int(ctypes.windll.user32.GetWindowLongW(root_hwnd, -20))
            return {"hwnd": root_hwnd, "topmost": bool(style & 0x8)}
        except Exception:
            return None

    def _terminal_message(self, message):
        payload = re.sub(r"^\[\d{2}:\d{2}:\d{2}\.\d{3}\] \[\+[^]]+\] \[#\d+\] \[[^]]+\] ", "", str(message)).strip()
        if payload.startswith(("[diag]", "[perf]", "[dpi]", "[board-diag]")):
            return None
        hint = re.match(r"\[hint\] ([a-h][1-8][a-h][1-8][qrbn]?) .*depth=(\d+)", payload)
        if hint:
            compact = f"Подсказка: {hint.group(1)} · глубина {hint.group(2)}"
        elif payload.startswith("[repair]"):
            compact = "Восстановление: " + payload[len("[repair]"):][:210]
        elif payload.startswith("[move-review] "):
            compact = "Судья · " + payload[len("[move-review] "):][:220]
        elif payload.startswith("[hint] ты сыграл "):
            move = payload.split()[3]
            compact = f"Твой ход принят: {move}"
        elif payload.startswith("[hint] жду твой ход"):
            return None
        elif payload == "BOARD FOUND":
            compact = "Доска найдена."
        elif payload.startswith("[screen-auto] Доска не найдена"):
            compact = "Ищу доску…"
        elif payload.startswith("[realtime] INPUT SAFE-HOLD"):
            match = re.search(r"verdict=([^\s]+)", payload)
            compact = ("Ожидание: позиция не сходится"
                       + (f" ({match.group(1)})" if match else ""))
        elif "Соперник сдался" in payload:
            compact = "Соперник сдался — ваша победа!"
        elif payload.startswith("[auto-side] determining "):
            try:
                _m = re.search(r"elapsed=([0-9.]+)", payload)
                _el = float(_m.group(1)) if _m else 0.0
            except Exception:
                _el = 0.0
            if _el >= 12.0:
                compact = ("Сторона не определяется — перезапустите "
                           "с ручной стороной")
            else:
                compact = "Определяю вашу сторону…"
        elif payload.startswith("[opponent] move="):
            compact = "Ход соперника: " + payload.split("san=", 1)[-1]
        elif payload.startswith("[autoplay] selected "):
            match = re.search(
                r"\[autoplay\] selected (\S+) (\S+) uci=(\S+) side=(\S+) source=(\S+) depth=(\d+) score_cp=(\S+)",
                payload)
            compact = (f"ИИ выбрал ход: {match.group(1)} {match.group(2)} "
                       f"({match.group(3)}) · {match.group(5)}, глубина {match.group(6)}, "
                       f"оценка {match.group(7)}"
                       if match else payload[:220])
        elif payload.startswith("[autoplay] source click sent"):
            compact = "Ход ИИ: " + payload[len("[autoplay] "):]
        elif payload.startswith("[autoplay] source selection confirmed"):
            compact = "Ход ИИ: " + payload[len("[autoplay] "):]
        elif payload.startswith("[autoplay] destination click sent"):
            compact = "Ход ИИ: " + payload[len("[autoplay] "):]
        elif payload.startswith("[autoplay] drag sent") or payload.startswith("[autoplay] drag fallback sent"):
            compact = "Ход ИИ: " + payload[len("[autoplay] "):]
        elif payload.startswith("[realtime] input-hold "):
            compact = "Автоплей ждёт подтверждения хода: " + payload[len("[realtime] input-hold "):]
        elif payload.startswith("[realtime] watch-only "):
            compact = "Автоплей проверяет уже отправленный ход: " + payload[len("[realtime] watch-only "):]
        elif payload.startswith("[realtime] candidate confirmed "):
            match = re.search(r"candidate confirmed (\S+) (\S+) uci=(\S+)", payload)
            compact = (f"На доске распознан ход: {match.group(1)} {match.group(2)} ({match.group(3)})"
                       if match else payload[:220])
        elif payload.startswith("[realtime] CONFIRMED "):
            match = re.search(r"CONFIRMED (\S+) (\S+) uci=(\S+)", payload)
            compact = (f"Ход ИИ подтверждён: {match.group(1)} {match.group(2)} ({match.group(3)})"
                       if match else payload[:220])
        elif payload.startswith("[realtime] forced-loss continuation "):
            compact = "ИИ продолжает единственным легальным ходом: " + payload[len("[realtime] forced-loss continuation "):]
        elif payload.startswith("[realtime] safety-fallback-unavailable"):
            compact = "ИИ продолжает легальный ход: безопасный запасной ход не найден."
        elif " ERROR id=" in payload:
            error = re.search(
                r"\[([a-z_-]+)\] ERROR id=(\S+) stage=(\S+) "
                r"what=\"([^\"]*)\" cause=\"([^\"]*)\" "
                r"how=\"([^\"]*)\" action=\"([^\"]*)\"",
                payload)
            compact = (
                f"Ошибка {error.group(2)} ({error.group(3)}): "
                f"{error.group(4)}. Причина: {error.group(5)}. "
                f"Как возникла: {error.group(6)}. "
                f"Что проверить: {error.group(7)}"
                if error else payload[:220])
        elif payload.startswith("[ERROR]"):
            error = re.search(r"type=(\S+) message=(.*?) action=", payload)
            compact = (f"Ошибка: {error.group(1)}: {error.group(2)}" if error else payload[:220])
        elif payload.startswith("[launcher] game mode:"):
            compact = "Режим: подсказки." if "HINT_ONLY" in payload else "Режим: автоплей."
        elif payload.startswith("[control] stop requested"):
            compact = "Остановка."
        elif payload.startswith("[resume] MANUAL POSITION CONFIRMATION REQUIRED"):
            compact = (
                "Автоплей остановлен: позиция не подтверждена. "
                "Сверьте расстановку, сторону хода, рокировку и взятие "
                "на проходе вручную, затем запустите снова.")
        elif "GAME OVER" in payload or payload.startswith("[auto-new-game] MATCH_STARTED"):
            compact = payload[:220]
        elif payload.startswith("[resume] current board not yet proven"):
            compact = "Проверяю позицию на доске…"
        elif payload.startswith("[skin-visibility]"):
            compact = payload.split("]", 1)[-1].strip()
        elif not payload.startswith("[") and not re.match(r"^(x:|y:|width:|height:|Square size:|Confidence:|=)", payload):
            compact = payload[:220]
        elif any(word in payload.lower() for word in ("error", "failed", "ошиб", "не найден")):
            compact = payload[:220]
        else:
            return None
        now = time.monotonic()
        recent = getattr(self, "_terminal_recent", None)
        if recent is None:
            recent = {}
            self._terminal_recent = recent
        interval = 15.0 if (compact in ("Доска найдена.", "Ищу доску…", "Проверяю позицию на доске…", "Определяю вашу сторону…", "Сторона не определяется — перезапустите с ручной стороной") or compact.startswith("Ожидание: позиция не сходится")) else 5.0
        if now - recent.get(compact, -1000.0) < interval:
            return None
        if len(recent) >= 128:
            recent.clear()
        recent[compact] = now
        return f"[{time.strftime('%H:%M:%S')}] {compact}"

    def _worker_log(self, message):
        text = str(message)
        visible = self._terminal_message(text)
        if visible:
            self.log_queue.put(visible)

        if '"event": "position"' in text:
            try:
                fm = re.search(r'"fullmove"\s*:\s*(\d+)', text)
                turn = re.search(r'"turn"\s*:\s*"(white|black)"', text)
                last = re.search(r'"last_move"\s*:\s*"([^"]+)"', text)
                if fm:
                    self._match_fullmove = max(1, int(fm.group(1)))
                if turn:
                    self._match_turn = turn.group(1)
                if last:
                    self._match_last_move = last.group(1)
                self.root.after(0, self._update_match_display)
            except Exception:
                pass

        if "[auto-new-game] MATCH_STARTED" in text:
            try:
                idx_m = re.search(r"index=(\d+)", text)
                side_m = re.search(r"side=(white|black)", text)
                idx = int(idx_m.group(1)) if idx_m else 1
                side = side_m.group(1) if side_m else None

                def _reset_for_new_match():
                    self._match_started_at = time.monotonic()
                    self._match_finished_elapsed = None
                    self._match_fullmove = 1
                    self._match_turn = "white"
                    self._match_last_move = None
                    side_ru = (
                        "белые" if side == "white" else
                        "чёрные" if side == "black" else "авто"
                    )
                    self.status.set(
                        f"Новая партия #{idx} запущена автоматически • "
                        f"сторона: {side_ru}"
                    )
                    self._update_match_display()

                self.root.after(0, _reset_for_new_match)
            except Exception:
                pass

        if "[auto-new-game] FOUND button" in text:
            try:
                self.root.after(
                    0, lambda: self.status.set(
                        "Партия окончена. Найдена кнопка «New 3 min» — "
                        "запускаю следующую игру…"
                    )
                )
            except Exception:
                pass

        if "[auto-side] LOCKED side=" in text:
            try:
                m = re.search(r"\[auto-side\] LOCKED side=(white|black).*?confidence=([0-9.]+)", text)
                if m:
                    side_ru = "Белые" if m.group(1) == "white" else "Чёрные"
                    conf = float(m.group(2))
                    self.root.after(
                        0,
                        lambda side_ru=side_ru, conf=conf: self.status.set(
                            f"Авто-сторона определена: {side_ru} снизу "
                            f"(уверенность {conf:.0%}). LIVE SCREEN активен."
                        )
                    )
            except Exception:
                pass

        if "GAME OVER CONFIRMED" in text or "[screen-auto] Игра завершена:" in text:
            try:
                if self._match_started_at is not None and self._match_finished_elapsed is None:
                    self._match_finished_elapsed = max(
                        0.0, time.monotonic() - float(self._match_started_at))
                self.root.after(0, self._update_match_display)
            except Exception:
                pass

        if "[stats]" in text:
            try:
                if getattr(self.player, "_realtime_controller", None) is not None:
                    return
            except Exception:
                pass
            try:
                vals = dict(re.findall(
                    r"(ai_moves|avg_think|avg_total|p95_total|avg_input|avg_verify|avg_opponent_detect|avg_opponent_reaction)=([^\s]+)",
                    text))
                summary = (
                    f"Статистика: ходов ИИ {vals.get('ai_moves','0')} | "
                    f"ср. обдумывание {vals.get('avg_think','—')} | "
                    f"ср. полный ход {vals.get('avg_total','—')} | "
                    f"p95 {vals.get('p95_total','—')} | "
                    f"реакция vision {vals.get('avg_opponent_reaction','—')}")
                self.root.after(0, lambda summary=summary: self.stats_var.set(summary))
            except Exception as exc:
                self.log_queue.put(f"[launcher-error] stats parse failed: {type(exc).__name__}: {exc}")

    def _ensure_ollama_background(self, pull_missing=None):
        if self._ollama_setup_thread is not None and self._ollama_setup_thread.is_alive():
            self._worker_log("[ollama] проверка/загрузка уже выполняется")
            return
        model = self.ollama_model_var.get().strip() or "gemma3:12b"
        timeout = max(2.0, float(self.ollama_timeout_var.get() or 18.0))
        do_pull = (bool(self.ollama_auto_pull_var.get())
                   if pull_missing is None else bool(pull_missing))

        def set_status(text):
            try:
                def _apply():
                    self.ollama_status_var.set(text)
                    selected = self._selected_model_spec()
                    if selected and selected.get("kind") == "ollama":
                        self.status.set(text)
                self.root.after(0, _apply)
            except Exception:
                pass

        def worker():
            set_status(f"Проверяю Ollama и {model}...")
            client = OllamaChessAdviser(model=model, timeout=min(timeout, 4.0),
                                        log=self._worker_log)
            names = client.list_models()
            wanted = model.lower()
            present = any(str(n).lower() == wanted for n in names)
            if present:
                msg = f"Готово: {model} установлена и Ollama отвечает."
                set_status(msg)
                self._worker_log(f"[ollama] {msg}")
                return
            if names:
                self._worker_log(f"[ollama] модель {model} не найдена; установлены: " +
                                 ", ".join(names[:12]))
            elif client.last_error:
                self._worker_log(f"[ollama] API пока недоступен: {client.last_error}")
            if not do_pull:
                set_status(f"{model} не найдена. Нажмите «Проверить / скачать модель».")
                return
            exe = shutil.which("ollama")
            if not exe:
                set_status("Ollama CLI не найден в PATH. Установите Ollama и повторите.")
                self._worker_log("[ollama] executable 'ollama' not found in PATH")
                return
            set_status(f"Скачиваю {model} через ollama pull...")
            self._worker_log(f"[ollama] RUN: {exe} pull {model}")
            try:
                proc = subprocess.Popen(
                    [exe, "pull", model], stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", bufsize=1)
                if proc.stdout is not None:
                    for line in proc.stdout:
                        line = line.rstrip()
                        if line:
                            self._worker_log(f"[ollama-pull] {line}")
                rc = proc.wait()
                if rc == 0:
                    set_status(f"Готово: {model} скачана. Adviser доступен.")
                    self._worker_log(f"[ollama] pull complete model={model}")
                else:
                    set_status(f"Ошибка ollama pull (код {rc}). См. терминал.")
                    self._worker_log(f"[ollama] pull failed rc={rc}")
            except Exception as exc:
                set_status(f"Ошибка Ollama: {type(exc).__name__}: {exc}")
                self._worker_log(f"[ollama] setup error: {type(exc).__name__}: {exc}")

        self._ollama_setup_thread = threading.Thread(
            target=worker, daemon=True, name="ollama-chess-adviser-setup")
        self._ollama_setup_thread.start()

    def clear_terminal(self):
        self.terminal.delete("1.0", "end")

    def scroll_terminal(self):
        self.terminal.see("end")

    def _preferred_nnue_model(self):
        root_dir = Path(__file__).resolve().parent
        models_dir = root_dir / "models"
        preferred = models_dir / "v15_100m_a01.pt"
        if preferred.exists() and preferred.is_file():
            return str(preferred)
        fallback = models_dir / "v8_3m_strong.pt"
        if fallback.exists() and fallback.is_file():
            return str(fallback)
        paths = [spec.get("path") for spec in getattr(self, "_model_specs", {}).values()
                 if spec.get("kind") == "nnue" and spec.get("path")]
        return paths[0] if paths else None

    def _selected_model_spec(self):
        return getattr(self, "_model_specs", {}).get(self.model_var.get().strip())

    def open_game_review(self):
        if getattr(self, "_game_report_running", False):
            messagebox.showinfo("Разбор партии", "Разбор уже выполняется.")
            return
        executable = self._find_stockfish_exe()
        if not executable:
            messagebox.showerror("Разбор партии", "Stockfish не найден.")
            return
        root = Path(__file__).resolve().parent
        folders = (root / "data" / "game_library" / "games",
                   root / "data" / "autoplay" / "hints" / "game_library" / "games")
        candidates = [p for folder in folders if folder.is_dir() for p in folder.glob("*.json")]
        initial = max(candidates, key=lambda p: p.stat().st_mtime).parent if candidates else root
        source = filedialog.askopenfilename(
            title="Выберите запись партии", initialdir=str(initial),
            filetypes=[("Записи партий", "*.json *.pgn"), ("Все файлы", "*.*")])
        if not source:
            return
        game_source = source
        if Path(source).suffix.lower() == ".json":
            try:
                archive = json.loads(Path(source).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                archive = None
            if isinstance(archive, list):
                games = [g for g in archive if isinstance(g, dict) and g.get("moves")]
                games.sort(key=lambda g: float(g.get("started_epoch") or 0), reverse=True)
                if not games:
                    messagebox.showinfo("Разбор партии", "В архиве пока нет записей с ходами.")
                    return
                dialog = tk.Toplevel(self.root)
                dialog.title("Выберите партию")
                dialog.geometry("620x430")
                dialog.transient(self.root)
                dialog.grab_set()
                ttk.Label(dialog, text="Партии сохранены отдельно для каждого режима").pack(
                    anchor="w", padx=12, pady=(12, 6))
                listing = tk.Listbox(dialog, height=16, exportselection=False)
                listing.pack(fill="both", expand=True, padx=12)
                for game in games:
                    listing.insert(
                        "end", f"{game.get('started_local', '—')} · "
                        f"{game.get('status', '?')} · {len(game.get('moves', []))} ходов · "
                        f"{game.get('result', '*')}")
                listing.selection_set(0)
                selected = []
                actions = ttk.Frame(dialog)
                actions.pack(fill="x", padx=12, pady=12)
                def choose_game():
                    current = listing.curselection()
                    if current:
                        selected.append(games[current[0]])
                    dialog.destroy()
                ttk.Button(actions, text="Разобрать", command=choose_game).pack(side="right")
                ttk.Button(actions, text="Отмена", command=dialog.destroy).pack(
                    side="right", padx=(0, 8))
                listing.bind("<Double-Button-1>", lambda _event: choose_game())
                self.root.wait_window(dialog)
                if not selected:
                    return
                game_source = selected[0]
        destination = filedialog.asksaveasfilename(
            title="Сохранить разбор", initialfile=Path(source).stem + "_review.html",
            defaultextension=".html", filetypes=[("HTML", "*.html")])
        if not destination:
            return
        self._game_report_running = True
        self._review_status.set("Разбор партии · запуск")

        def run():
            try:
                from analysis.game_report import analyse_game
                def progress(current, total):
                    self.root.after(0, self._review_status.set, f"Разбор · {current}/{total}")
                output = analyse_game(game_source, executable, destination, progress)
                self.root.after(0, self._game_report_done, str(output), None)
            except Exception as exc:
                self.root.after(0, self._game_report_done, None, str(exc))

        threading.Thread(target=run, name="game-report", daemon=True).start()

    def _game_report_done(self, output, error):
        self._game_report_running = False
        self._review_status.set("Разбор завершён" if output else "Разбор не завершён")
        if error:
            messagebox.showerror("Разбор партии", error)
        elif output:
            import webbrowser
            webbrowser.open(Path(output).resolve().as_uri())

    def _find_stockfish_exe(self):
        configured = os.environ.get("CHESS_STOCKFISH_PATH", "").strip()
        if configured and Path(configured).expanduser().is_file():
            return str(Path(configured).expanduser().resolve())
        found = shutil.which("stockfish")
        if found:
            return found
        root_dir = Path(__file__).resolve().parent
        candidates = []
        for base in (root_dir / "stockfish", root_dir):
            if not base.exists():
                continue
            try:
                candidates.extend(p for p in base.rglob("stockfish*.exe") if p.is_file())
            except OSError:
                pass
        if not candidates:
            return None
        def rank(path):
            n = path.name.lower()
            if "avx2" in n:
                pref = 0
            elif "vnni" in n or "bmi2" in n:
                pref = 1
            elif "universal" in n:
                pref = 2
            else:
                pref = 3
            return (pref, len(str(path)), str(path).lower())
        return str(sorted(candidates, key=rank)[0])

    def refresh_models(self):
        root_dir = Path(__file__).resolve().parent
        models_dir = root_dir / "models"
        stockfish_only = os.environ.get("CHESSNNUE_SAFE_STOCKFISH_ONLY") == "1"
        nnue_models = []
        if models_dir.exists() and not stockfish_only:
            for path in sorted(models_dir.rglob("*.pt"),
                               key=lambda p: (str(p.parent.relative_to(models_dir)).lower(),
                                              p.name.lower())):
                try:
                    if not path.is_file() or path.stat().st_size <= 0:
                        continue
                except OSError:
                    continue
                rel = path.relative_to(models_dir)
                label = f"ChessNNUE — {rel.as_posix()}"
                nnue_models.append((label, str(path)))

        previous = self.model_var.get().strip()
        specs = {}
        labels = []

        for label, path in nnue_models:
            specs[label] = {"kind": "nnue", "path": path, "ollama_model": None}
            labels.append(label)

        stockfish_path = self._find_stockfish_exe()
        sf_label = None
        if stockfish_path:
            sf_label = "Stockfish 19 — LIVE SCREEN (экран → Stockfish)"
            specs[sf_label] = {
                "kind": "stockfish",
                "path": stockfish_path,
                "ollama_model": None,
            }
            labels.insert(0, sf_label)

        if not stockfish_only:
            for label, model_name in self.OLLAMA_MODEL_CHOICES.items():
                specs[label] = {"kind": "ollama", "path": None, "ollama_model": model_name}
                labels.append(label)

        self._model_specs = specs
        self._model_paths = {label: spec["path"] for label, spec in specs.items()
                             if spec.get("kind") == "nnue"}
        self.model_box["values"] = labels

        preferred_path = None
        preferred_label = None
        preferred = models_dir / "v15_100m_a01.pt"
        if not preferred.exists():
            preferred = models_dir / "v8_3m_strong.pt"
        if preferred.exists():
            preferred_path = str(preferred)
            try:
                preferred_label = f"ChessNNUE — {preferred.relative_to(models_dir).as_posix()}"
            except ValueError:
                preferred_label = None
        if preferred_path is None and nnue_models:
            preferred_label, preferred_path = nnue_models[0]
        self._base_nnue_path = preferred_path

        if previous in specs:
            self.model_var.set(previous)
        elif sf_label and sf_label in specs:
            self.model_var.set(sf_label)
        elif preferred_label in specs:
            self.model_var.set(preferred_label)
        elif labels:
            self.model_var.set(labels[0])
        else:
            self.model_var.set("")

        spec = self._selected_model_spec()
        if spec and spec.get("kind") == "ollama":
            self.ollama_model_var.set(spec["ollama_model"])
            self.ollama_mode_var.set("always")
        else:
            self.ollama_mode_var.set("off")

        sf_count = 1 if stockfish_path else 0
        if stockfish_only and stockfish_path:
            self.status.set(
                "PyTorch отключён текущим безопасным режимом запуска. "
                "Доступен Stockfish.")
        elif not nnue_models and not stockfish_path:
            self.status.set(
                "Не найдены ни .pt модели, ни Stockfish.exe. Проверьте models/ и stockfish/.")
        else:
            self.status.set(
                f"Доступно: {len(nnue_models)} NNUE + {sf_count} Stockfish + "
                f"{len(self.OLLAMA_MODEL_CHOICES)} Ollama. Stockfish LIVE SCREEN читает "
                "позицию заново с экрана перед каждым поиском.")

    def _on_model_selected(self, _event=None):
        spec = self._selected_model_spec()
        if not spec:
            return

        if spec.get("kind") == "stockfish":
            self.ollama_mode_var.set("off")
            sf_path = spec.get("path")
            if self.running:
                self.status.set(
                    "Stockfish LIVE SCREEN выбран. Для смены типа движка остановите текущую "
                    "сессию и запустите её снова.")
            else:
                self.status.set(
                    f"Выбран Stockfish REALTIME / FAST: легальная история + свежие ROI-кадры, "
                    f"цель полного цикла 900 мс. Файл: {Path(sf_path).name if sf_path else 'не найден'}")
            return

        if spec.get("kind") == "ollama":
            model = spec.get("ollama_model") or "gemma3:12b"
            self.ollama_model_var.set(model)
            self.ollama_mode_var.set("always")
            self.status.set(
                f"Выбрана {model}. При запуске она будет использовать встроенный "
                "шахматный prompt; NNUE останется внутренним legal/search слоем.")

            if self.running and self.player is not None:
                try:
                    base = self._base_nnue_path or self._preferred_nnue_model()
                    if base and Path(base).exists():
                        self.player.request_model_switch(base)
                    self.player.ollama_model = model
                    self.player.ollama_mode = "always"
                    self.player._ollama_adviser = OllamaChessAdviser(
                        model=model,
                        timeout=max(2.0, float(self.ollama_timeout_var.get() or 18.0)),
                        log=self._worker_log,
                    )
                    self._worker_log(
                        f"[model] unified live switch -> Ollama {model}; "
                        f"NNUE base={base}")
                    self._ensure_ollama_background(
                        pull_missing=bool(self.ollama_auto_pull_var.get()))
                except Exception as exc:
                    self._worker_log(
                        f"[model] Ollama live switch error: {type(exc).__name__}: {exc}")
            return

        self.ollama_mode_var.set("off")
        model_path = spec.get("path")
        if self.running and self.player is not None and model_path:
            try:
                self.player.ollama_mode = "off"
                self.player._ollama_adviser = None
                ok = bool(self.player.request_model_switch(model_path))
            except Exception as exc:
                ok = False
                self._worker_log(
                    f"[model] live switch request error: {type(exc).__name__}: {exc}")
            if ok:
                self.status.set(
                    "NNUE переключается без сброса партии; Ollama отключена. "
                    "Текущая FEN/позиция сохранена.")
        else:
            self.status.set("Выбрана обычная NNUE-модель; Ollama для этой сессии отключена.")


    def _recommended_movetime(self, depth):
        depth = min(50, max(1, int(depth)))
        return max(300, depth * 250)

    def _on_depth_changed(self, *_):
        try:
            if self.analysis_mode_var.get() != "fixed":
                return
            depth = min(50, max(1, int(self.depth_var.get())))
            target = self._recommended_movetime(depth)
            if int(self.movetime_var.get()) < target:
                self.movetime_var.set(target)
        except Exception:
            pass

    def _normalize_analysis_mode(self, mode):
        """Миграция: auto_depth_fast/micro больше нет — единый auto_depth."""
        mode = str(mode or "adaptive").strip().lower()
        if mode in ("auto_depth_fast", "auto_depth_micro"):
            mode = "auto_depth"
        if mode not in ("adaptive", "auto_depth", "smart", "fixed"):
            mode = "adaptive"
        return mode

    def _on_manual_budget_changed(self, *_):
        try:
            self._schedule_settings_save()
        except Exception:
            pass
        self._on_analysis_mode_changed()

    def _on_analysis_mode_changed(self, *_):
        try:
            mode = self.analysis_mode_var.get()
            mode = self._normalize_analysis_mode(mode)
            adaptive = mode in ("adaptive", "auto_depth", "smart")
            self.unlimited_analysis_var.set(mode != "fixed")
            if adaptive:
                self.total_limit_var.set(0)
            # Диапазон авто-глубины: поля активны только в auto_depth
            # (в smart движок выбирает сам).
            depth_state = ("normal" if mode == "auto_depth" else "disabled")
            if hasattr(self, "depth_lo_box"):
                self.depth_lo_box.configure(state=depth_state)
            if hasattr(self, "depth_hi_box"):
                self.depth_hi_box.configure(state=depth_state)
            # Ручной бюджет: флажок активен только в auto_depth; значение
            # редактируемо в fixed всегда и в auto_depth при флажке.
            chk_state = ("normal" if mode == "auto_depth" else "disabled")
            if hasattr(self, "manual_budget_chk"):
                self.manual_budget_chk.configure(state=chk_state)
            manual_budget = bool(self.manual_budget_var.get())
            movetime_state = ("normal" if mode == "fixed"
                              or (mode == "auto_depth" and manual_budget)
                              else "disabled")
            if hasattr(self, "movetime_box"):
                self.movetime_box.configure(state=movetime_state)
            if hasattr(self, "total_limit_box"):
                self.total_limit_box.configure(
                    state="normal" if mode == "fixed" else "disabled")
            if mode == "auto_depth":
                lo = self.depth_lo_var.get()
                hi = self.depth_hi_var.get()
                self.status.set(
                    f"Авто-глубина {lo}–{hi} · "
                    + (f"бюджет {self.movetime_var.get()} мс"
                       if manual_budget else "автоматический бюджет"))
            elif mode == "smart":
                self.status.set("Умный режим · глубина и время выбираются автоматически")
            elif adaptive:
                self.status.set("Адаптивный режим.")
            else:
                self.status.set("Фиксированный режим.")
        except Exception:
            pass

    def _on_unlimited_changed(self):
        self.analysis_mode_var.set(
            "adaptive" if bool(self.unlimited_analysis_var.get()) else "fixed")
        self._on_analysis_mode_changed()

    def _analysis_mode_label(self, analysis_mode):
        analysis_mode = self._normalize_analysis_mode(analysis_mode)
        return {"adaptive": "AUTO-CONVERGENCE",
                "auto_depth": "AUTO-DEPTH",
                "smart": "SMART",
                }.get(analysis_mode, f"{self.movetime_var.get()} ms")

    def _numeric_args(self):
        depth = min(50, max(1, int(self.depth_var.get())))
        if int(self.depth_var.get()) != depth:
            self.depth_var.set(depth)
        analysis_mode = self._normalize_analysis_mode(
            self.analysis_mode_var.get())
        self.analysis_mode_var.set(analysis_mode)
        unlimited_analysis = analysis_mode in ("adaptive", "auto_depth", "smart")
        if analysis_mode == "fixed":
            movetime = max(self._recommended_movetime(depth), int(self.movetime_var.get()))
            if int(self.movetime_var.get()) != movetime:
                self.movetime_var.set(movetime)
        else:
            movetime = max(300, int(self.movetime_var.get()))
        # Ручной диапазон авто-глубины (от–до), только в auto_depth.
        depth_lo, depth_hi, manual_budget = self._manual_depth_range()
        if analysis_mode == "auto_depth":
            # Потолок синхронизируется с «до» диапазона.
            if depth != min(depth, depth_hi):
                depth = depth_hi
                self.depth_var.set(depth)
        scan = max(0.001, float(self.scan_var.get()))
        delay = max(0.0, float(self.delay_var.get()))
        self.unlimited_analysis_var.set(unlimited_analysis)
        total_limit = 0 if unlimited_analysis else max(0, int(self.total_limit_var.get()))
        if analysis_mode == "fixed" and 0 < total_limit < movetime + 450:
            total_limit = movetime + 450
            self.total_limit_var.set(total_limit)
        return (depth, movetime, scan, delay, total_limit,
                unlimited_analysis, analysis_mode,
                depth_lo, depth_hi, manual_budget)

    def _manual_depth_range(self):
        lo = min(50, max(1, int(self.depth_lo_var.get())))
        hi = min(50, max(1, int(self.depth_hi_var.get())))
        if lo > hi:
            lo, hi = hi, lo
        if lo == hi:
            hi = min(50, lo + 1)
        if int(self.depth_lo_var.get()) != lo:
            self.depth_lo_var.set(lo)
        if int(self.depth_hi_var.get()) != hi:
            self.depth_hi_var.set(hi)
        manual_budget = bool(self.manual_budget_var.get())
        return lo, hi, manual_budget

    def _on_auto_replay_changed(self):
        enabled = bool(self.auto_replay_var.get())
        try:
            if getattr(self, "_run_mode", "") == "HINT_ONLY":
                enabled = False
        except Exception:
            pass
        player = self.player
        if player is not None:
            try:
                player.set_auto_new_game_enabled(enabled)
            except Exception as exc:
                self._worker_log(
                    f"[launcher-error] auto repeat toggle failed: "
                    f"{type(exc).__name__}: {exc}"
                )
        state = "ВКЛ" if enabled else "ВЫКЛ"
        self.status.set(
            f"Автоповтор партий: {state}. "
            + (
                "После окончания будет автоматически нажата новая партия."
                if enabled
                else "После окончания новая партия нажиматься не будет."
            )
        )

    def _realtime_status_suffix(self):
        """Суффикс статуса из активного realtime-профиля (Гц и бюджет)."""
        try:
            _prof = PROFILES.get(self.realtime_profile_var.get())
            if _prof is None:
                _prof = PROFILES.get("165 Hz Ultra")
            _hz = int(getattr(_prof, "target_capture_hz", 165) or 165)
            _budget = int(getattr(_prof, "target_end_to_end_ms", 900) or 900)
        except Exception:
            _hz, _budget = 165, 900
        try:
            _am = str(self.analysis_mode_var.get() or "")
            if _am == "auto_depth":
                if bool(self.manual_budget_var.get()):
                    _budget_note = ("бюджет поиска — «свой бюджет», часы "
                                    "и RT-профиль его не режут")
                else:
                    _budget_note = ("бюджет поиска — по уровню глубины "
                                    "(от–до), часы его не режут")
                return (f"ROI до {_hz} Гц; авто-глубина: {_budget_note}; "
                        f"подтверждение свежими кадрами. ")
            if _am == "smart":
                return (f"ROI до {_hz} Гц; умный режим: глубина и бюджет "
                        f"согласованы сами, потолок 3 с (тратится по "
                        f"тактике), часы не режут. ")
        except Exception:
            pass
        return (f"ROI до {_hz} Гц; общий бюджет {_budget} мс; "
                f"подтверждение свежими кадрами. ")

    def start(self, hint_mode=False):
        if self.running:
            return
        os.environ["CHESS_NATIVE_ADAPTER"] = "0"


        global ScreenAutoPlayer, install_hotkey, OllamaChessAdviser
        try:
            import importlib as _il
            import screen_autoplay as _sa
            _sa = _il.reload(_sa)
            ScreenAutoPlayer = _sa.ScreenAutoPlayer
            try:
                install_hotkey = _sa.install_hotkey
            except Exception:
                pass
            try:
                OllamaChessAdviser = _sa.OllamaChessAdviser
            except Exception:
                pass
            try:
                import hashlib as _hl
                _md5 = _hl.md5(
                    Path(_sa.__file__).read_bytes()).hexdigest()[:10]
            except Exception:
                _md5 = "unknown"
            self._worker_log(
                f"[launcher] engine reloaded from {_sa.__file__} "
                f"build={_md5}")
        except Exception as _rexc:
            self._worker_log(
                f"[launcher] engine reload failed "
                f"(running possibly stale code): {_rexc}")
        label = self.model_var.get().strip()
        spec = self._selected_model_spec()
        if not spec:
            messagebox.showerror("Модель не выбрана", "Выберите модель в общем списке.")
            return

        selected_kind = spec.get("kind")
        selected_ollama = spec.get("ollama_model") if selected_kind == "ollama" else None
        stockfish_path = spec.get("path") if selected_kind == "stockfish" else None
        if selected_kind == "nnue":
            model_path = spec.get("path")
            self.ollama_mode_var.set("off")
        elif selected_kind == "stockfish":
            model_path = self._base_nnue_path or self._preferred_nnue_model()
            self.ollama_mode_var.set("off")
            if not stockfish_path or not Path(stockfish_path).exists():
                messagebox.showerror(
                    "Stockfish не найден",
                    "Не найден stockfish*.exe в папке stockfish/. Распакуйте Stockfish 19 "
                    "в папку проекта или нажмите «Обновить» после добавления файла.")
                return
        else:
            model_path = self._base_nnue_path or self._preferred_nnue_model()
            self.ollama_model_var.set(selected_ollama or "gemma3:12b")
            self.ollama_mode_var.set("always")

        if selected_kind != "stockfish" and (not model_path or not Path(model_path).exists()):
            messagebox.showerror(
                "Базовая NNUE не найдена",
                "Для NNUE/Ollama режима нужна хотя бы одна .pt модель в папке models/." )
            return

        try:
            self._worker_log("[launcher] realtime profiles "
                             f"profiles={sorted(_sa.PROFILES)}")
        except Exception as _rexc:
            self._worker_log(
                f"[launcher] realtime profiles unavailable: {_rexc}")
        try:
            if not hint_mode:
                self.always_on_top_var.set(True)
            self._pin_before_start = bool(self.always_on_top_var.get())
        except Exception:
            self._pin_before_start = None
        try:
            if hint_mode:
                self._apply_window_pin()
        except Exception:
            pass
        self._worker_log(
            "[launcher] hint mode: topmost preference is preserved; the control window is moved clear of the board after detection."
            if hint_mode else
            "[launcher] AUTO_PLAY launcher stays where the user left it (no auto-move); only topmost pin is applied.")

        try:
            (depth, movetime, scan, delay, total_limit, unlimited_analysis,
             analysis_mode, depth_lo, depth_hi, manual_budget
             ) = self._numeric_args()
        except (TypeError, ValueError):
            messagebox.showerror("Некорректные настройки", "Проверьте глубину, время и интервалы.")
            return

        kwargs = dict(
            model_path=model_path,
            side=self.side_var.get(),
            click_mode=self.click_mode_var.get(),
            depth=depth,
            movetime=movetime,
            scan_interval=scan,
            move_delay=delay,
            total_move_limit_ms=total_limit,
            unlimited_analysis=unlimited_analysis,
            analysis_mode=analysis_mode,
            depth_lo=depth_lo,
            depth_hi=depth_hi,
            manual_budget=manual_budget,
            ollama_model=(selected_ollama or self.ollama_model_var.get().strip() or "gemma3:12b"),
            ollama_mode=("always" if selected_kind == "ollama" else "off"),
            ollama_timeout=max(2.0, float(self.ollama_timeout_var.get() or 18.0)),
            ollama_weight=min(0.60, max(0.0, float(self.ollama_weight_var.get() or 0.20))),
            engine_mode=("stockfish" if selected_kind == "stockfish" else "native"),
            autoplay_profile="realtime",
            realtime_profile=self.realtime_profile_var.get(),
            stockfish_path=stockfish_path,
            stockfish_threads=max(1, min(4, (os.cpu_count() or 4) // 2)),
            stockfish_hash_mb=128,
            hint_mode=bool(hint_mode),
            blitz3=bool(hint_mode),
            think_max_s=(2.5 if hint_mode else 3.0),
            screen_fresh_each_turn=True,
            strict_live_screen=True,
            auto_new_game=bool(self.auto_replay_var.get()),
            human_clicks=os.environ.get("CHESS_HUMAN_CLICKS", "0") != "0",
            think_spread=os.environ.get("CHESS_THINK_SPREAD", "0") != "0",
            turbo=os.environ.get("CHESS_TURBO", "0") == "1",
            performance=bool(self.performance_var.get()),
            vision_backend=(
                os.environ.get("CHESS_VISION_BACKEND", "hybrid").strip().lower()
                if selected_kind == "stockfish" else "builtin"
            ),
            chess_vision_url=os.environ.get(
                "CHESS_VISION_URL", "ws://127.0.0.1:9001"),
            chess_vision_key=os.environ.get(
                "CHESS_VISION_KEY", "chess_secret_2024"),
            log=self._worker_log,
            control_hwnd=self._tk_handle(),
            control_window_topmost=bool(self.always_on_top_var.get()),
        )

        if not hint_mode:
            try:
                self._keep_launcher_visible_for_autoplay()
            except Exception as exc:
                try:
                    if self._pin_before_start is not None:
                        self.always_on_top_var.set(bool(self._pin_before_start))
                    self.show_window()
                    self._apply_window_pin()
                except Exception:
                    pass
                self._pin_before_start = None
                messagebox.showerror(
                    "Auto Play", f"Не удалось освободить доску для кликов: {exc}")
                return


        try:
            self.player = ScreenAutoPlayer(**kwargs)
            self._attach_hint_geometry_cache(self.player)
            debug_window = getattr(self, "_vision_debug_window", None)
            try:
                self.player._vision_debug_enabled = bool(
                    debug_window is not None and debug_window.winfo_exists())
            except Exception:
                self.player._vision_debug_enabled = False
        except Exception as exc:
            import traceback as _tb
            self._worker_log(f"[launcher-error] player init failed: {type(exc).__name__}: {exc}")
            self._worker_log("".join(_tb.format_exception(type(exc), exc, exc.__traceback__))[-6000:])
            try:
                if self._pin_before_start is not None:
                    self.always_on_top_var.set(bool(self._pin_before_start))
                self._pin_before_start = None
                self.show_window()
                self._apply_window_pin()
            except Exception:
                pass
            messagebox.showerror("Не удалось запустить", str(exc))
            self.player = None
            return


        try:
            manager = getattr(self.player, "_control_window", None)
            if manager is not None and hasattr(manager, "set_tk_pinner"):
                manager.set_tk_pinner(self._tk_pin_event)
        except Exception:
            pass

        if selected_kind == "ollama":
            self._ensure_ollama_background(
                pull_missing=bool(self.ollama_auto_pull_var.get()))

        try:
            import time as _time
            _logdir = Path(__file__).resolve().parent / "logs" / "autoplay"
            _logdir.mkdir(parents=True, exist_ok=True)
            self._session_log_path = _logdir / f"{_time.strftime('%Y%m%d_%H%M%S')}_launcher.log"
            self._session_log_fh = open(self._session_log_path, "a", encoding="utf-8")
            self.player._file_log = self._session_log_fh
            self._worker_log(f"[launcher] session_log={self._session_log_path}")
            self._worker_log(
                f"[launcher] unified_selection={label!r} kind={selected_kind} "
                f"base_nnue={model_path} side={self.side_var.get()} "
                f"click_mode={self.click_mode_var.get()} "
                f"depth={depth} movetime_ms={movetime} "
                f"analysis_mode={analysis_mode} "
                f"auto_range={depth_lo}-{depth_hi} manual_budget={manual_budget} "
                f"user_movetime_used={manual_budget or analysis_mode == 'fixed'} "
                f"unlimited_analysis={unlimited_analysis} total_limit_ms={total_limit} "
                f"scan_s={scan} delay_s={delay} "
                f"engine_mode={'stockfish' if selected_kind == 'stockfish' else 'native'} "
                f"stockfish={stockfish_path if selected_kind == 'stockfish' else None} "
                f"live_screen_required={selected_kind == 'stockfish'} "
                f"vision_backend={os.environ.get('CHESS_VISION_BACKEND', 'hybrid') if selected_kind == 'stockfish' else 'builtin'} "
                f"vision_ws={os.environ.get('CHESS_VISION_URL', 'ws://127.0.0.1:9001') if selected_kind == 'stockfish' else None} "
                f"ollama_model={selected_ollama if selected_kind == 'ollama' else None} "
                f"ollama_mode={'always' if selected_kind == 'ollama' else 'off'} "
                f"ollama_timeout={self.ollama_timeout_var.get()} "
                f"ollama_weight={self.ollama_weight_var.get()}")
        except Exception as _log_exc:
            self._session_log_fh = None
            self._worker_log(f"[resume] session log unavailable: {_log_exc}")

        if selected_kind == "stockfish" and kwargs["vision_backend"] in ("hybrid", "external"):
            try:
                def prepare_vision():
                    _vok, _vdetail = self._ensure_vision_server()
                    self._worker_log(f"[launcher] vision WS background start: ok={_vok} {_vdetail}")
                threading.Thread(target=prepare_vision, daemon=True,
                                 name="vision-bootstrap").start()
            except Exception as _vexc:
                self._worker_log(
                    f"[launcher] vision WS auto-start failed: {_vexc}")

        self.running = True
        self._match_started_at = time.monotonic()
        self._match_finished_elapsed = None
        self._match_fullmove = 1
        self._match_turn = "white"
        self._match_last_move = None
        self._update_match_display()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.manual_win_btn.config(state="normal")
        if selected_kind == "stockfish":
            _side_msg = (
                "Сторона AUTO. "
                if self.side_var.get() == "auto" else
                f"Сторона: {'белые' if self.side_var.get() == 'white' else 'чёрные'}. "
            )
            self.status.set(
                "Запущен Stockfish REALTIME / FAST. " + _side_msg +
                self._realtime_status_suffix() + "F8 — стоп.")
        elif selected_kind == "ollama":
            self.status.set(
                f"Запущено с {selected_ollama}: встроенный chess prompt активен, "
                "NNUE работает внутри как legal/search слой. F8 — стоп.")
        else:
            self.status.set(
                "Запущено с NNUE. Ollama отключена. Автодетект доски активен. F8 — стоп.")
        if hint_mode:
            self.status.set(
                "💡 Режим подсказок (блиц-профиль): мышь НЕ трогаем, лучший ход "
                "рисуем зелёной стрелкой, прогноз ответа соперника — синей. "
                "Ходите сами. F8 — стоп.")
        try:
            self._run_mode = "HINT_ONLY" if bool(hint_mode) else "AUTO_PLAY"
            self._worker_log(f"[launcher] game mode: {self._run_mode}")
        except Exception:
            pass


        try:
            _mode_tag = "HINT_ONLY" if bool(hint_mode) else "AUTO_PLAY"
            try:
                _cur_status = str(self.status.get() or "")
            except Exception:
                _cur_status = ""
            if _mode_tag not in _cur_status:
                try:
                    self.status.set("[" + _mode_tag + "] " + _cur_status)
                except Exception:
                    pass
        except Exception:
            pass

        def _hotkey_stop(reason="F8"):
            player = self.player
            if player is None:
                return
            try:
                player.request_stop(reason)
            except Exception:
                pass
            self._worker_log(f"[hotkey] {reason} -> graceful stop requested")
            try:
                self.root.after(0, lambda: self.status.set(
                    "F8: останавливаю Screen Auto Play..."))
            except Exception:
                pass

        self.hotkey_worker = threading.Thread(
            target=install_hotkey,
            args=(self.player.stop_event, _hotkey_stop, None),
            daemon=True, name="screen-autoplay-hotkey")
        self.hotkey_worker.start()

        try:
            self.root.bind_all("<F8>",
                               lambda event: (_hotkey_stop("F8") or "break"),
                               add="+")
        except Exception:
            pass

        self.worker = threading.Thread(target=self._run_worker, daemon=True)
        self.worker.start()

    def _run_worker(self):
        try:
            rc = self.player.run() if self.player is not None else 1
        except BaseException as exc:
            import traceback as _tb
            self._worker_log(f"[screen-auto] Критическая ошибка рабочего потока: {type(exc).__name__}: {exc}")
            self._worker_log("".join(_tb.format_exception(type(exc), exc, exc.__traceback__))[-6000:])
            rc = 2
            self.root.after(0, lambda exc=exc: self.status.set(f"Ошибка Screen Auto Play: {type(exc).__name__}: {exc}"))
        self.root.after(0, lambda rc=rc: self._worker_finished(rc))

    def _worker_finished(self, rc):
        self.running = False
        self.start_btn.config(state="normal")
        self.manual_win_btn.config(state="disabled")
        try:
            if self._session_log_fh is not None:
                self._session_log_fh.flush()
                self._session_log_fh.close()
        except Exception:
            pass
        self._session_log_fh = None
        log_path = self._session_log_path
        self._session_log_path = None
        self.player = None
        if self._match_started_at is not None and self._match_finished_elapsed is None:
            self._match_finished_elapsed = max(
                0.0, time.monotonic() - float(self._match_started_at))
        self._update_match_display()
        try:
            if self._pin_before_start is not None:
                self.always_on_top_var.set(bool(self._pin_before_start))
        except Exception:
            pass
        self._pin_before_start = None
        self.show_window()
        self._apply_window_pin()
        if rc == 0:
            status = "Screen Auto Play остановлен (F8/Стоп, конец партии или безопасное завершение)."
        else:
            status = f"Screen Auto Play завершён с кодом {rc}. Проверьте терминал."
        if self._hint_engine_alive():
            status += " Независимые подсказки продолжают работать."
        self.status.set(status)
        if log_path is not None:
            self._append_terminal(f"[launcher] session finished rc={rc} log={log_path}")
        self._sync_hint_controls()
        if rc != 0 and not self._hint_engine_alive():
            run_mode = str(getattr(self, "_run_mode", "AUTO_PLAY") or "AUTO_PLAY")
            self._worker_log(
                f"[launcher] {run_mode} exited with rc={rc}; "
                "no other mode was started automatically")

    def refresh_player_style(self):
        try:
            from analysis.player_style import analyze_player_style
            directory = Path(__file__).resolve().parent / "data" / "game_library" / "games"
            profile = analyze_player_style(directory)
            self._player_style_title.set("Ваш стиль: " + profile["title"])
            self._player_style_evidence.set(profile["evidence"])
            self._player_style_share = profile["share"]
        except Exception as exc:
            self._player_style_title.set("Стиль пока не определён")
            self._player_style_evidence.set(f"Не удалось прочитать архив партий: {type(exc).__name__}")
            self._player_style_share = ""

    def copy_player_style(self):
        text = str(getattr(self, "_player_style_share", "") or "")
        if not text:
            self.refresh_player_style()
            text = str(getattr(self, "_player_style_share", "") or "")
        if not text:
            self.status.set("Профиль стиля пока нельзя скопировать: недостаточно данных.")
            return
        try:
            copy_text(self.root, text)
            self.status.set("Профиль стиля скопирован — можно прислать его для разбора.")
        except Exception as exc:
            self.status.set(f"Не удалось скопировать профиль стиля: {type(exc).__name__}")

    def force_repair(self):
        """Safely re-check the live board and rebuild the observer."""
        players = []
        for player in (
                getattr(self, "player", None),
                getattr(self, "_review_player", None)):
            if player is not None and player not in players:
                players.append(player)
        player = next(
            (p for p in players if callable(
                getattr(p, "request_force_repair", None))),
            None,
        )
        if player is None:
            self.status.set(
                "Ремонт недоступен: сначала запустите автоплей, подсказки или судью.")
            return
        try:
            accepted = bool(player.request_force_repair("launcher-button"))
        except Exception as exc:
            accepted = False
            self._worker_log(
                f"[repair] request failed: {type(exc).__name__}: {exc}")
        if accepted:
            self.status.set(
                "Запрошено восстановление: проверяю захват, геометрию и позицию. "
                "Ходы заблокированы до подтверждения.")
            self._worker_log("[repair] launcher repair request accepted")
        else:
            self.status.set(
                "Ремонт отклонён: процесс останавливается или уже завершён.")

    def toggle_move_review(self):
        from analysis.move_reviewer import MoveReviewer

        if self._review_session is not None:
            self._stop_move_review()
            return
        configured = os.environ.get("CHESS_STOCKFISH_PATH", "").strip()
        stockfish = (configured or shutil.which("stockfish") or self._find_stockfish_exe())
        if not stockfish or not Path(stockfish).is_file():
            self._review_status.set("Укажите Stockfish через CHESS_STOCKFISH_PATH")
            return
        review_dir = ScreenAutoPlayer._resolve_runtime_data_dir(
            Path(__file__).resolve().parent, hint_mode=False)
        review_path = review_dir / f"review_{os.getpid()}_{time.time_ns()}.json"
        try:
            reviewer = MoveReviewer(stockfish, overlay_path=review_path)
        except (OSError, sqlite3.Error) as exc:
            self._review_status.set(f"Не удалось открыть журнал судьи: {exc}")
            return
        self._review_overlay_proc = None
        try:
            env = dict(os.environ, CHESS_REVIEW_FILE=str(review_path),
                       CHESS_OVERLAY_PARENT_PID=str(os.getpid()))
            overlay = Path(__file__).resolve().parent / "gui" / "hint_overlay.py"
            self._review_overlay_proc = subprocess.Popen(
                [sys.executable, str(overlay), "--review"], env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self._worker_log(f"[move-review] overlay unavailable: {exc}")
        self._review_session = reviewer
        self._review_done = False
        stop = self._review_stop = threading.Event()
        side = str(self.side_var.get() or "auto")
        self._review_latest.set("— / 10")
        self._review_detail.set("")
        self._review_line.set("")
        self._review_items.clear()
        self._review_history.delete(0, "end")
        self._review_status.set("Ищу доску…")
        self._review_button.configure(text="Остановить судью")
        self._sync_hint_controls()

        def track_board():
            last_status = None
            player = None

            def review_log(message):
                nonlocal last_status
                status = None
                if message.endswith("[move-review] syncing live position"):
                    status = "Доска найдена · распознаю текущую позицию…"
                elif message.endswith("[move-review] board ready") or (
                        "[screen] Окно с доской активно" in message):
                    color = {"white": "белые", "black": "чёрные"}.get(player.side, "обе стороны")
                    status = f"Жду ваш ход · {color}"
                elif "[screen] Пауза:" in message:
                    status = "Пауза · вернитесь к окну с доской"
                elif "[move-review] queued confirmed move=" in message:
                    status = "Судья оценивает подтверждённый ход…"
                elif "[move-review] confirmed move ignored by side filter" in message:
                    status = "Ход подтверждён, но не входит в выбранную сторону судьи"
                elif "[screen-first] REJECT" in message:
                    status = "Сверяю позицию · ожидаю подтверждения доски"
                elif "[board] detected" in message:
                    status = "Доска найдена · синхронизация…"
                if status is not None and status != last_status:
                    last_status = status
                    reviewer.results.put(status)
                    try:
                        board_box = (player._input_board_box()
                                     if player is not None else None)
                        reviewer.publish_status(
                            status, board_box=board_box,
                            flipped=bool(player.flipped) if player is not None else False,
                            board_hwnd=getattr(player, "_detected_board_hwnd", None)
                            if player is not None else None)
                    except Exception as exc:
                        self._worker_log(
                            f"[move-review] overlay status update failed: "
                            f"{type(exc).__name__}: {exc}")
                    self._worker_log(f"[move-review] {status}")
            try:
                player = ScreenAutoPlayer(
                    side=side, engine_mode="stockfish", stockfish_path=stockfish,
                    auto_new_game=False, idle_mouse=False, ollama_mode="off",
                    control_window_topmost=False, move_review=reviewer, log=review_log)
                self._review_player = player
                if stop.is_set():
                    player.stop_event.set()
                result = player.run()
                if result:
                    reviewer.results.put("Наблюдение остановилось. Проверьте видимость доски.")
            except Exception as exc:
                reviewer.results.put(f"Наблюдение · {exc}")
            finally:
                self._review_player = None
                try:
                    reviewer.publish_board_hidden()
                except Exception:
                    pass
                reviewer.finish()

        self._review_thread = threading.Thread(
            target=track_board, daemon=True, name="move-review-screen")
        self._review_thread.start()
        self._review_poll_id = self.root.after(100, self._poll_move_review)

    def _stop_review_overlay(self):
        proc = getattr(self, "_review_overlay_proc", None)
        self._review_overlay_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            except OSError:
                pass

    def _stop_move_review(self):
        if getattr(self, "_review_session", None) is None:
            self._stop_review_overlay()
            return
        self._review_stop.set()
        player = self._review_player
        if player is not None:
            player.stop_event.set()
        try:
            if not self._review_session.close():
                self._worker_log("[move-review] shutdown timed out; journal retained")
        except Exception as exc:
            self._worker_log(f"[move-review] shutdown failed: {exc}")
        finally:
            self._stop_review_overlay()
        self._review_button.configure(text="Останавливаю…", state="disabled")

    def _poll_move_review(self):
        self._review_poll_id = None
        if getattr(self, "_closing", False):
            return
        reviewer = self._review_session
        if reviewer is None:
            return
        while True:
            try:
                item = reviewer.results.get_nowait()
            except queue.Empty:
                break
            if item is None:
                self._review_done = True
            elif isinstance(item, str):
                self._review_status.set(item)
                if any(token in item.lower() for token in (
                        "stockfish ·", "не удалось", "ошибка", "не заверш",
                        "не обновлено", "наблюдение остановилось")):
                    self._worker_log(f"[move-review] {item}")
                if item.startswith("Отчёт судьи сохранён:"):
                    report = Path(item.partition(":")[2].strip())
                    if report.is_file():
                        self._review_last_report = report
                        self._review_report_button.configure(state="normal")
            elif not self._review_stop.is_set():
                rating = f"{item.rating}/10 · {item.category}"
                self._worker_log(f"[move-review] {item.move} · {rating} · {item.detail}"
                                 + (f" · {item.better_line}" if item.better_line else ""))
                self._review_items.insert(0, item)
                self._review_history.insert(0, f"{item.move}    {rating}")
                self._review_history.selection_clear(0, "end")
                self._review_history.selection_set(0)
                self._review_history.see(0)
                self._show_review_selection()
                if self._review_status.get().startswith(("Stockfish", "Считаю")):
                    self._review_status.set("Ход оценён · жду следующий")
        if self._review_done or self._review_stop.is_set():
            if self._review_thread.is_alive():
                if self._review_player is not None:
                    self._review_player.stop_event.set()
            else:
                if self._review_stop.is_set():
                    self._review_status.set("Судья остановлен")
                elif not self._review_status.get().startswith(("Stockfish", "Наблюдение")):
                    self._review_status.set("Наблюдение завершено")
                reviewer.close()
                self._stop_review_overlay()
                self._review_session = None
                self.refresh_player_style()
                self._review_button.configure(text="Запустить судью", state="normal")
                self._sync_hint_controls()
                return
        self._review_poll_id = self.root.after(100, self._poll_move_review)

    def _open_live_review_report(self):
        report = getattr(self, "_review_last_report", None)
        if report is None or not Path(report).is_file():
            self._review_status.set("HTML-разбор ещё не создан")
            self._review_report_button.configure(state="disabled")
            return
        import webbrowser
        webbrowser.open(Path(report).resolve().as_uri())

    def _show_review_selection(self, _event=None):
        selection = self._review_history.curselection()
        if selection:
            item = self._review_items[selection[0]]
            self._review_latest.set(f"{item.rating}/10 · {item.category}")
            self._review_detail.set(f"{item.move} · {item.detail}")
            self._review_line.set(f"Вариант Stockfish · {item.better_line}"
                                  if item.better_line else "Сыгран первый вариант Stockfish")

    def start_hints(self):
        if self._hint_engine_alive():
            stopped = self._stop_hint_engine()
            if not stopped and self._hint_engine_alive():
                self._schedule_hint_poll()
                self.status.set("Не удалось остановить подсказки; процесс ещё работает.")
                self._sync_hint_controls()
                return
            self._stop_hint_overlay()
            self._release_hint_owner()
            self._cancel_hint_poll()
            self._worker_log("[launcher] independent hint engine stopped by user")
            self.status.set(
                "Независимые подсказки остановлены." +
                (" Автоплей продолжает работать." if self.running else ""))
            self._sync_hint_controls()
            return
        try:
            pin_before_start = bool(self.always_on_top_var.get())
        except Exception:
            pin_before_start = None
        # Окно НЕ сворачиваем: пользователь просил не закрывать/не прятать
        # окно в режиме подсказок. Только topmost-пин, позиция не меняется.
        try:
            self._apply_window_pin()
        except Exception as exc:
            try:
                if pin_before_start is not None:
                    self.always_on_top_var.set(pin_before_start)
                self.show_window()
            except Exception:
                pass
            messagebox.showerror(
                "Подсказки", f"Не удалось подготовить окно подсказок: {exc}")
            return
        if not self._acquire_hint_owner():
            self.status.set(
                "Подсказки уже запущены в другом окне программы. "
                "Используйте тот лаунчер, который их запустил.")
            self._sync_hint_controls()
            messagebox.showerror(
                "Подсказки",
                "Подсказки уже запущены в другом окне программы. "
                "Остановите их в том окне или продолжайте пользоваться им.")
            return
        try:
            self._hint_engine_restart_count = 0
            self._hint_stop_requested = False
            if not self._start_hint_engine():
                raise RuntimeError("Движок подсказок не запустился")
            if not self._start_hint_overlay():
                raise RuntimeError("Не удалось запустить оверлей подсказок")
            self._schedule_hint_poll()
            self._worker_log(
                "[launcher] independent HINT_ONLY process started; "
                f"autoplay_running={bool(self.running)}")
            self.status.set(
                "Независимые подсказки работают отдельно от автоплея. "
                "F8 или «Стоп» остановит активные режимы.")
            self._sync_hint_controls()
        except Exception as exc:
            self._stop_hint_engine()
            self._stop_hint_overlay()
            self._release_hint_owner()
            self._worker_log(
                f"[launcher-error] hint startup failed: "
                f"{type(exc).__name__}: {exc}")
            try:
                if pin_before_start is not None:
                    self.always_on_top_var.set(pin_before_start)
                self.show_window()
                self._apply_window_pin()
            except Exception:
                pass
            self.status.set(f"Подсказки не запущены: {type(exc).__name__}: {exc}")
            self._sync_hint_controls()
            messagebox.showerror(
                "Подсказки", f"Не удалось запустить режим подсказок: "
                f"{type(exc).__name__}: {exc}")
            return

    def _hint_process_environment(self):
        root = Path(__file__).resolve().parent
        autoplay_data_dir = root / "data" / "autoplay"
        data_dir = autoplay_data_dir / "hints"
        data_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["CHESS_AUTOPLAY_DATA_DIR"] = str(autoplay_data_dir)
        env["CHESS_HINT_DATA_DIR"] = str(data_dir)
        env["CHESS_ELO_DIR"] = str(data_dir)
        env["CHESS_HINT_FILE"] = str(data_dir / "hint.json")
        env["CHESS_HINT_STOP_FILE"] = str(data_dir / "stop.request")
        env["CHESS_HINT_TURN_SYNC_FILE"] = str(
            data_dir / "manual-turn-sync.request")
        env["CHESS_STOCKFISH_PONDER"] = "1"
        env["CHESS_NATIVE_ADAPTER"] = "0"
        return root, data_dir, env

    def _acquire_hint_owner(self):
        lock_file = getattr(self, "_hint_owner_lock_file", None)
        if lock_file is not None and not lock_file.closed:
            return True
        lock_file = None
        try:
            _, data_dir, _ = self._hint_process_environment()
            lock_file = open(data_dir / "hint-engine.lock", "a+b")
            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._hint_owner_lock_file = lock_file
            return True
        except Exception as exc:
            try:
                if lock_file is not None:
                    lock_file.close()
            except Exception:
                pass
            self._worker_log(
                f"[launcher-warning] hint ownership lock unavailable: "
                f"{type(exc).__name__}: {exc}")
            return False

    def _release_hint_owner(self):
        lock_file = getattr(self, "_hint_owner_lock_file", None)
        if lock_file is None:
            return
        self._hint_owner_lock_file = None
        try:
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint ownership unlock failed: "
                f"{type(exc).__name__}: {exc}")
        finally:
            try:
                lock_file.close()
            except Exception:
                pass

    def _attach_hint_geometry_cache(self, player):
        try:
            _, data_dir, _ = self._hint_process_environment()
            cache_path = data_dir / "board_geometry.json"
            player._shared_geometry_cache_path = cache_path
            self._worker_log(
                f"[launcher] shared recent hint board geometry: {cache_path}")
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint geometry reuse unavailable: "
                f"{type(exc).__name__}: {exc}")

    def _hint_command(self):
        root = Path(__file__).resolve().parent
        script = root / "screen_autoplay.py"
        spec = self._selected_model_spec()
        if not spec:
            raise ValueError("Модель не выбрана")
        selected_kind = str(spec.get("kind") or "")
        stockfish_path = spec.get("path") if selected_kind == "stockfish" else None
        if selected_kind == "nnue":
            model_path = spec.get("path")
        elif selected_kind == "stockfish":
            model_path = self._base_nnue_path or self._preferred_nnue_model()
            if not stockfish_path or not Path(stockfish_path).exists():
                raise FileNotFoundError("Stockfish не найден")
        elif selected_kind == "ollama":
            model_path = self._base_nnue_path or self._preferred_nnue_model()
        else:
            raise ValueError(f"Неизвестный тип модели: {selected_kind or '—'}")
        if selected_kind != "stockfish" and (
                not model_path or not Path(model_path).exists()):
            raise FileNotFoundError("Базовая NNUE не найдена")
        (_, _, scan, delay, _, _, _, _, _, _) = self._numeric_args()
        hint_depth = min(50, max(1, int(self.hint_depth_var.get())))
        side = str(self.side_var.get() or "auto")
        command = [
            sys.executable or "python", str(script),
            "--hint", "--blitz3", "--side", side,
            "--depth", str(hint_depth), "--movetime", "1000",
            "--scan-interval", str(scan), "--move-delay", str(delay),
            "--total-move-limit-ms", "0",
            "--analysis-mode", "fixed",
            "--autoplay-profile", "realtime",
            "--realtime-profile", str(self.realtime_profile_var.get()),
            "--think-max-s", "1.25",
            "--ollama-mode", "off",
            "--click-mode", str(self.click_mode_var.get() or "auto"),
        ]
        control_hwnd = self._tk_handle()
        if control_hwnd:
            command.extend(["--control-hwnd", str(control_hwnd)])
        if not bool(self.always_on_top_var.get()):
            command.append("--no-control-window-topmost")
        if model_path:
            command.extend(["--model", str(model_path)])
        if selected_kind == "stockfish":
            command.extend([
                "--engine", "stockfish", "--stockfish", str(stockfish_path),
                "--stockfish-threads",
                str(max(1, min(4, (os.cpu_count() or 4) // 2))),
                "--stockfish-hash", "128",
            ])
            vision_backend = os.environ.get(
                "CHESS_VISION_BACKEND", "hybrid").strip().lower()
            if vision_backend not in ("builtin", "chess-vision", "hybrid"):
                vision_backend = "hybrid"
            command.extend([
                "--vision-backend", vision_backend,
                "--chess-vision-url", os.environ.get(
                    "CHESS_VISION_URL", "ws://127.0.0.1:9001"),
            ])
        else:
            command.extend(["--engine", "native", "--vision-backend", "builtin"])
        if selected_kind == "ollama":
            command.extend([
                "--ollama-model",
                str(spec.get("ollama_model") or "gemma3:12b"),
                "--ollama-timeout", str(max(
                    2.0, float(self.ollama_timeout_var.get() or 18.0))),
                "--ollama-weight", str(min(
                    0.60, max(0.0, float(
                        self.ollama_weight_var.get() or 0.20)))),
            ])
        if bool(self.performance_var.get()):
            command.append("--performance")
        if os.environ.get("CHESS_TURBO", "0") == "1":
            command.append("--turbo")
        if os.environ.get("CHESS_HUMAN_CLICKS", "0") == "0":
            command.append("--no-human-clicks")
        if os.environ.get("CHESS_THINK_SPREAD", "0") == "0":
            command.append("--no-think-spread")
        return command

    def _start_hint_engine(self):
        if self._hint_engine_alive():
            return True
        root, _, env = self._hint_process_environment()
        stop_file = Path(env["CHESS_HINT_STOP_FILE"])
        try:
            stop_file.unlink()
        except FileNotFoundError:
            pass
        try:
            Path(env["CHESS_HINT_FILE"]).unlink()
        except FileNotFoundError:
            pass
        turn_sync_file = str(env.get("CHESS_HINT_TURN_SYNC_FILE", "") or "")
        if turn_sync_file:
            try:
                Path(turn_sync_file).unlink()
            except FileNotFoundError:
                pass
        command = self._hint_command()
        log_dir = root / "logs" / "autoplay"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{time.time_ns()}_hints.log"
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with open(log_path, "ab") as log_file:
            proc = subprocess.Popen(
                command, cwd=str(root), env=env, stdout=log_file,
                stderr=subprocess.STDOUT, creationflags=creation)
        self._hint_engine_proc = proc
        self._hint_engine_log_path = log_path
        self._hint_engine_log_offset = 0
        self._hint_engine_log_partial = b""
        self._worker_log(
            f"[launcher] independent hint engine started "
            f"pid={self._hint_engine_proc.pid} log={log_path}")
        return True

    def _drain_hint_engine_log(self, final=False):
        path = getattr(self, "_hint_engine_log_path", None)
        if path is None:
            return
        try:
            with open(path, "rb") as log_file:
                log_file.seek(int(getattr(self, "_hint_engine_log_offset", 0) or 0))
                data = log_file.read()
                self._hint_engine_log_offset = log_file.tell()
        except FileNotFoundError:
            return
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint log read failed: "
                f"{type(exc).__name__}: {exc}")
            return
        pending = bytes(getattr(self, "_hint_engine_log_partial", b"") or b"") + data
        parts = pending.split(b"\n")
        if final:
            complete = parts
            self._hint_engine_log_partial = b""
        else:
            complete = parts[:-1]
            self._hint_engine_log_partial = parts[-1]
        for raw_line in complete:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
            if line:
                self.log_queue.put("[hints] " + line)
        if final:
            self._hint_engine_log_path = None

    def _hint_engine_alive(self):
        proc = getattr(self, "_hint_engine_proc", None)
        if proc is None:
            return False
        try:
            return proc.poll() is None
        except Exception:
            return True

    def _stop_hint_engine(self):
        proc = getattr(self, "_hint_engine_proc", None)
        if proc is None:
            return False
        try:
            if proc.poll() is None:
                self._hint_stop_requested = True
                try:
                    _, _, env = self._hint_process_environment()
                    Path(env["CHESS_HINT_STOP_FILE"]).write_text(
                        "stop\n", encoding="utf-8")
                except Exception as exc:
                    self._worker_log(
                        f"[launcher-warning] hint stop request failed: "
                        f"{type(exc).__name__}: {exc}")
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        proc.kill()
                        proc.wait(timeout=0.5)
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint process stop failed: "
                f"{type(exc).__name__}: {exc}")
            return False
        self._drain_hint_engine_log(final=True)
        try:
            Path(self._hint_process_environment()[2][
                "CHESS_HINT_STOP_FILE"]).unlink(missing_ok=True)
        except Exception:
            pass
        self._hint_engine_proc = None
        return True

    def _schedule_hint_poll(self):
        if getattr(self, "_hint_engine_proc", None) is None:
            return
        if getattr(self, "_hint_poll_after_id", None) is not None:
            return
        try:
            self._hint_poll_after_id = self.root.after(
                250, self._poll_hint_engine)
        except Exception:
            self._hint_poll_after_id = None

    def _cancel_hint_poll(self):
        after_id = getattr(self, "_hint_poll_after_id", None)
        self._hint_poll_after_id = None
        if after_id is not None:
            try:
                self.root.after_cancel(after_id)
            except Exception:
                pass

    def _poll_hint_engine(self):
        self._hint_poll_after_id = None
        proc = getattr(self, "_hint_engine_proc", None)
        if proc is None:
            self._sync_hint_controls()
            return
        try:
            self._drain_hint_engine_log()
            rc = proc.poll()
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint process poll failed: "
                f"{type(exc).__name__}: {exc}")
            self._schedule_hint_poll()
            return
        if rc is None:
            self._poll_hint_sync_result()
            self._poll_hint_overlay()
            self._schedule_hint_poll()
            return
        self._drain_hint_engine_log(final=True)
        self._hint_sync_pending = None
        self._hint_engine_proc = None
        self._stop_hint_overlay()
        self._worker_log(f"[launcher] independent hint process finished rc={rc}")
        restart_count = int(getattr(self, "_hint_engine_restart_count", 0) or 0)
        if (rc != 0 and not bool(getattr(self, "_hint_stop_requested", False))
                and restart_count < 1):
            self._hint_engine_restart_count = restart_count + 1
            self._worker_log(
                "[launcher-warning] hint engine exited unexpectedly; "
                "restarting once")
            try:
                if not self._start_hint_engine():
                    raise RuntimeError("движок подсказок не запустился")
                if not self._start_hint_overlay():
                    raise RuntimeError("оверлей подсказок не запустился")
                self._schedule_hint_poll()
                self.status.set(
                    "Подсказки перезапущены после сбоя; повторный перезапуск "
                    "ограничен. " +
                    ("Автоплей продолжает работать." if self.running else ""))
                self._sync_hint_controls()
                return
            except Exception as exc:
                self._worker_log(
                    f"[launcher-error] hint restart failed: "
                    f"{type(exc).__name__}: {exc}")
                self._stop_hint_engine()
                self._stop_hint_overlay()
        if rc != 0:
            if bool(getattr(self, "_hint_stop_requested", False)):
                self.status.set("Независимые подсказки остановлены.")
            else:
                self.status.set(
                    f"Процесс подсказок завершился с кодом {rc}. Проверьте лог." +
                    (" Автоплей продолжает работать." if self.running else ""))
        elif not self.running:
            self.status.set("Процесс независимых подсказок завершён.")
        self._release_hint_owner()
        self._sync_hint_controls()

    def _poll_hint_overlay(self):
        proc = getattr(self, "_hint_proc", None)
        if proc is not None:
            try:
                overlay_rc = proc.poll()
            except Exception as exc:
                self._worker_log(
                    f"[launcher-warning] hint overlay poll failed: "
                    f"{type(exc).__name__}: {exc}")
                self._hint_overlay_retry_at = time.monotonic() + 5.0
                return
            if overlay_rc is None:
                self._hint_overlay_retry_at = 0.0
                return
            self._worker_log(
                f"[launcher-warning] hint overlay exited rc={overlay_rc}; "
                "restart delayed")
            self._hint_proc = None
            self._hint_overlay_retry_at = time.monotonic() + 5.0
        if time.monotonic() < float(
                getattr(self, "_hint_overlay_retry_at", 0.0) or 0.0):
            return
        if self._start_hint_overlay():
            self._hint_overlay_retry_at = 0.0
            self._worker_log("[launcher] hint overlay recovered")
            return
        self._hint_overlay_retry_at = time.monotonic() + 5.0
        if not self.running:
            self.status.set("Движок подсказок работает; оверлей повторит запуск через 5 секунд.")

    def _sync_hint_controls(self):
        active = bool(self.running or self._hint_engine_alive()
                      or getattr(self, "_review_session", None))
        hints_active = self._hint_engine_alive()
        try:
            self.hint_btn.config(
                state="normal",
                text=("💡 Стоп подсказок"
                      if self._hint_engine_alive() else "💡 Подсказки"))
        except Exception:
            pass
        try:
            self.manual_hint_turn_btn.config(
                state="normal" if hints_active else "disabled")
        except Exception:
            pass
        try:
            self.stop_btn.config(state="normal" if active else "disabled")
        except Exception:
            pass

    def request_hint_turn_sync(self):
        if not self._hint_engine_alive():
            self.status.set("Сначала запустите подсказки.")
            return False
        try:
            _, _, env = self._hint_process_environment()
            request_path = Path(env["CHESS_HINT_TURN_SYNC_FILE"])
            self._poll_hint_sync_result()
            if getattr(self, "_hint_sync_pending", None) is not None:
                return False
            request_id = uuid4().hex
            payload = {"requested_at": time.time(), "request": "sync_live_turn",
                       "request_id": request_id, "force_own_turn": True}
            hint_sync_ipc.write_message(request_path, payload)
            self._hint_sync_pending = (request_id, request_path, time.monotonic())
            self._worker_log(
                "[launcher] manual own-turn request queued for live-board resync")
            self.status.set(
                "Перепроверяю живую доску; подсказка появится после подтверждения моего хода.")
            return True
        except Exception as exc:
            self._worker_log(
                f"[launcher-error] own-turn sync request failed: "
                f"{type(exc).__name__}: {exc}")
            self.status.set(f"Не удалось запросить синхронизацию: {exc}")
            return False

    def _poll_hint_sync_result(self):
        pending = getattr(self, "_hint_sync_pending", None)
        if pending is None:
            return
        request_id, path, started = pending
        try:
            reply = hint_sync_ipc.read_message(hint_sync_ipc.response_path(path))
        except (OSError, ValueError):
            reply = {}
        if reply.get("request_id") == request_id:
            state = reply.get("status")
            messages = {
                "received": "Запрос синхронизации получен.",
                "checking": "Проверяю положение на доске…",
                "confirmed": "Синхронизация подтверждена: ваш ход.",
                "forced_own_turn": "Позиция проверена; очередь установлена на ваш ход.",
                "opponent_turn": "Синхронизация подтверждена: ход соперника.",
                "unconfirmed_turn": "Очередь хода не подтверждена.",
                "unconfirmed_position": "Позиция не подтверждена или неоднозначна.",
                "error": "Ошибка синхронизации; проверьте журнал.",
            }
            if isinstance(state, str) and state in messages:
                self.status.set(messages[state])
                if state not in hint_sync_ipc.ACTIVE:
                    self._hint_sync_pending = None
                    return
        if time.monotonic() - started >= hint_sync_ipc.TIMEOUT:
            self._hint_sync_pending = None
            self.status.set("Движок не подтвердил синхронизацию вовремя.")

    def _start_hint_overlay(self):
        try:
            self._stop_hint_overlay()
            root = Path(__file__).resolve().parent
            ov = root / "gui" / "hint_overlay.py"
            if not ov.exists():
                self._worker_log("[launcher-error] hint_overlay.py not found")
                return False
            creation = 0
            try:
                creation = subprocess.CREATE_NO_WINDOW
            except Exception:
                creation = 0
            root, _, env = self._hint_process_environment()
            env["CHESS_OVERLAY_PARENT_PID"] = str(os.getpid())
            self._hint_proc = subprocess.Popen(
                [sys.executable, str(ov)], cwd=str(root), env=env,
                creationflags=creation)
            self._worker_log(
                f"[launcher] hint overlay started pid={self._hint_proc.pid}")
            return True
        except Exception as exc:
            self._worker_log(
                f"[launcher-error] hint overlay failed: "
                f"{type(exc).__name__}: {exc}")
            return False

    def _stop_hint_overlay(self):
        try:
            proc = getattr(self, "_hint_proc", None)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=1.0)
            self._hint_proc = None
        except Exception:
            self._worker_log("[launcher-warning] hint overlay stop failed")

    def toggle_vision_debug_window(self):
        window = getattr(self, "_vision_debug_window", None)
        try:
            if window is not None and window.winfo_exists():
                window.destroy()
                self._vision_debug_window = None
                self._vision_debug_image = None
                self._vision_debug_info = None
                self._vision_debug_photo = None
                self._vision_debug_rendered_at = None
                self._vision_debug_render_size = None
                player = getattr(self, "player", None)
                if player is not None:
                    player._vision_debug_enabled = False
                    player._vision_debug_snapshot = None
                self._apply_window_pin()
                return
        except Exception:
            self._vision_debug_window = None
        try:
            window = tk.Toplevel(self.root)
            apply_desktop_theme(window)
            use_dark_caption(window)
            window.title("VISION DEBUG — Screen Recognition")
            window.geometry("1160x880")
            window.minsize(760, 600)
            window.transient(self.root)
            window.attributes("-topmost", bool(self.always_on_top_var.get()))
            window.lift()
            ttk.Label(window, text="Live screen capture with board grid and per-square recognition",
                      font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=8, pady=(8, 3))
            self._vision_debug_image = ttk.Label(
                window, anchor="center", background="#151515", foreground="#aaa69e")
            self._vision_debug_image.pack(fill="both", expand=True, padx=8, pady=4)
            self._vision_debug_info = scrolledtext.ScrolledText(
                window, height=14, wrap="none", font=("Consolas", 9), state="disabled")
            style_scrolled_text(self._vision_debug_info)
            self._vision_debug_info.pack(fill="x", padx=8, pady=(2, 8))
            self._vision_debug_window = window
            player = getattr(self, "player", None)
            if player is not None:
                player._vision_debug_enabled = True
                player._vision_debug_snapshot = None
            window.protocol("WM_DELETE_WINDOW", self.toggle_vision_debug_window)
            self._refresh_vision_debug_window()
        except Exception:
            self._vision_debug_window = None
            self._vision_debug_image = None
            self._vision_debug_info = None

    def _refresh_vision_debug_window(self):
        window = getattr(self, "_vision_debug_window", None)
        try:
            if window is None or not window.winfo_exists():
                return
            player = getattr(self, "player", None)
            snapshot = getattr(player, "_vision_debug_snapshot", None) if player else None
            if not isinstance(snapshot, dict):
                self._vision_debug_image.configure(
                    image="", text="Waiting for a fresh screen frame…",
                    font=("Segoe UI", 14), foreground="#aaa69e",
                    background="#151515")
                self._vision_debug_photo = None
                self._set_vision_debug_text(
                    "Source: screen capture\n"
                    "State: waiting for a fresh frame\n"
                    "Start Screen Auto Play to capture a board. This window does not send input.")
            else:
                self._render_vision_debug_snapshot(snapshot)
            window.after(250, self._refresh_vision_debug_window)
        except tk.TclError:
            pass
        except Exception:
            try:
                window.after(500, self._refresh_vision_debug_window)
            except Exception:
                pass

    def _set_vision_debug_text(self, value):
        widget = getattr(self, "_vision_debug_info", None)
        if widget is None:
            return
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", value)
        widget.configure(state="disabled")

    def _render_vision_debug_snapshot(self, snapshot):
        import cv2 as _cv2
        import numpy as _np
        frame = _np.asarray(snapshot.get("frame"))
        if frame.ndim == 2:
            bgr = _cv2.cvtColor(frame.astype(_np.uint8), _cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] >= 3:
            bgr = frame[:, :, :3].astype(_np.uint8, copy=True)
        else:
            self._set_vision_debug_text("Source: screen capture\nState: invalid frame shape")
            return
        frame_height, frame_width = bgr.shape[:2]
        target_width = max(640, int(self._vision_debug_image.winfo_width()) - 16)
        target_height = max(360, int(self._vision_debug_image.winfo_height()) - 16)
        scale = min(target_width / max(1, frame_width),
                    target_height / max(1, frame_height), 1.0)
        display_width = max(1, int(round(frame_width * scale)))
        display_height = max(1, int(round(frame_height * scale)))
        rendered_at = snapshot.get("captured_at")
        render_size = (display_width, display_height)
        if (rendered_at == getattr(self, "_vision_debug_rendered_at", None)
                and render_size == getattr(self, "_vision_debug_render_size", None)):
            self._update_vision_debug_text(snapshot)
            return
        image = _cv2.resize(bgr, render_size, interpolation=_cv2.INTER_AREA)
        geometry = snapshot.get("geometry")
        mismatch_reasons = list(snapshot.get("mismatch_reasons") or [])
        try:
            left = int(round(float(geometry.left) * scale))
            top = int(round(float(geometry.top) * scale))
            size = int(round(float(geometry.size) * scale))
            if (left < 0 or top < 0 or size < 8
                    or left + size > display_width or top + size > display_height):
                raise ValueError("board-geometry-outside-frame")
            cell_size = size / 8.0
            by_visual = {(int(cell["row"]), int(cell["col"])): cell
                         for cell in snapshot.get("cells") or []}
            for edge in range(9):
                x = int(round(left + edge * cell_size))
                y = int(round(top + edge * cell_size))
                _cv2.line(image, (x, top), (x, top + size), (0, 220, 255), 2,
                          _cv2.LINE_AA)
                _cv2.line(image, (left, y), (left + size, y), (0, 220, 255), 2,
                          _cv2.LINE_AA)
            for row in range(8):
                for col in range(8):
                    cell = by_visual.get((row, col))
                    if cell is None:
                        continue
                    x1 = int(round(left + col * cell_size))
                    y1 = int(round(top + row * cell_size))
                    x2 = int(round(left + (col + 1) * cell_size))
                    label = str(cell.get("label") or "unknown")
                    symbol = "." if label == "empty" else "?" if label == "unknown" else label
                    percent = int(round(100 * float(cell.get("confidence", 0.0))))
                    marker = "+" if cell.get("confirmed") else "?"
                    text = f"{cell.get('square')} {symbol} {percent}%{marker}"
                    color = ((70, 255, 100) if cell.get("confirmed")
                             else (0, 220, 255))
                    band_bottom = min(y1 + 19, int(round(top + (row + 1) * cell_size)))
                    _cv2.rectangle(image, (x1 + 2, y1 + 2),
                                   (max(x1 + 3, x2 - 2), max(y1 + 3, band_bottom)),
                                   (20, 20, 20), -1)
                    font_scale = max(0.22, min(0.42, cell_size / 140.0))
                    _cv2.putText(image, text, (x1 + 4, y1 + 15),
                                 _cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                                 color, 1, _cv2.LINE_AA)
        except Exception as exc:
            mismatch_reasons.append(str(exc))
        rgb = _cv2.cvtColor(image, _cv2.COLOR_BGR2RGB)
        ok, encoded = _cv2.imencode(".png", rgb)
        if ok:
            self._vision_debug_photo = tk.PhotoImage(
                data=base64.b64encode(encoded.tobytes()).decode("ascii"))
            self._vision_debug_image.configure(image=self._vision_debug_photo, text="")
        self._vision_debug_rendered_at = rendered_at
        self._vision_debug_render_size = render_size
        snapshot["mismatch_reasons"] = mismatch_reasons
        self._update_vision_debug_text(snapshot)

    def _update_vision_debug_text(self, snapshot):
        captured_at = float(snapshot.get("captured_at", 0.0) or 0.0)
        age_ms = max(0, int((time.monotonic() - captured_at) * 1000))
        turn = "white" if snapshot.get("turn") else "black"
        orientation = "flipped" if snapshot.get("flipped") else "normal"
        orientation_state = "confirmed" if snapshot.get("orientation_confirmed") else "candidate"
        recognized_fen = snapshot.get("fen") or "NOT CONFIRMED"
        lines = [
            f"Source: live screen capture | age={age_ms} ms",
            f"Side: {snapshot.get('side')} | side-to-move hypothesis: {turn}",
            f"Orientation: {orientation} ({orientation_state}) | vision={snapshot.get('method')} confidence={snapshot.get('confidence', 0.0):.3f}",
            f"Recognized FEN: {recognized_fen}",
            f"Internal FEN: {snapshot.get('internal_fen') or '—'}",
            "Mismatch reasons: " + ("; ".join(snapshot.get("mismatch_reasons") or []) or "none"),
            "Cells: coordinate, label, confidence, stable frames, confirmation, ambiguity",
        ]
        for cell in snapshot.get("cells") or []:
            ambiguity = cell.get("ambiguity_reason") or "—"
            lines.append(
                f"{cell.get('square'):>2}  {cell.get('label'):<7} "
                f"{float(cell.get('confidence', 0.0)):.3f}  "
                f"stable={int(cell.get('stable_frames', 0) or 0)}  "
                f"confirmed={bool(cell.get('confirmed'))}  {ambiguity}")
        self._set_vision_debug_text("\n".join(lines))

    def toggle_board_window(self):
        try:
            win = getattr(self, "_board_win", None)
            if win is not None:
                try:
                    if int(win.winfo_exists()):
                        win.destroy()
                except Exception:
                    pass
                self._board_win = None
                self._board_vars = None
                self._board_canvas = None
                return
        except Exception:
            pass
        try:
            win = tk.Toplevel(self.root)
            apply_desktop_theme(win)
            use_dark_caption(win)
            win.title("Внутренняя доска — REAL vs INTERNAL")
            win.configure(background="#151515")
            win.geometry("560x860")
            if not hasattr(self, "_board_flip_view"):
                self._board_flip_view = False
            top = ttk.Frame(win)
            top.pack(fill="x", padx=8, pady=4)
            ttk.Button(top, text="Перевернуть", command=self._board_flip_toggle).pack(side="left")
            ttk.Button(top, text="Закрыть", command=self.toggle_board_window).pack(side="right")
            canvas = tk.Canvas(win, width=480, height=480, background="#151515",
                               highlightthickness=1, highlightbackground="#383838")
            canvas.pack(padx=8, pady=4)
            self._board_canvas = canvas
            names = ("move", "turn", "fen", "sync", "rev", "div", "check",
                     "events", "cycle", "pgn", "source", "native", "latency", "diff",
                     "phase", "site_opp")
            vars_ = {}
            for key in names:
                var = tk.StringVar(value="—")
                vars_[key] = var
                row = ttk.Frame(win)
                row.pack(fill="x", padx=8, pady=1)
                ttk.Label(row, text=key + ":", width=7, foreground="#aaa69e").pack(side="left")
                ttk.Label(row, textvariable=var, anchor="w", justify="left",
                          wraplength=460, font=("Consolas", 9)).pack(side="left", fill="x", expand=True)
            self._board_win = win
            self._board_vars = vars_
            try:
                win.protocol("WM_DELETE_WINDOW", self.toggle_board_window)
            except Exception:
                pass
            self._refresh_board_window()
        except Exception:
            pass

    def _board_flip_toggle(self):
        try:
            self._board_flip_view = not bool(getattr(self, "_board_flip_view", False))
        except Exception:
            pass
        try:
            self._refresh_board_window()
        except Exception:
            pass

    def _gather_board_data(self):
        try:
            player = getattr(self, "player", None)
            manager = getattr(player, "internal_board", None) if player is not None else None
            snap = dict(manager.snapshot()) if manager is not None else {}
        except Exception:
            snap = {}
            manager = None
            player = getattr(self, "player", None)
        native = {}
        try:
            ad = getattr(player, "_native_adapter_obj", None) if player is not None else None
            st = getattr(ad, "_last", None) if ad is not None else None
            if isinstance(st, dict) and st.get("fen"):
                native = dict(st)
        except Exception:
            native = {}
        screen_fen = ""
        try:
            screen_fen = player.board.fen() if player is not None and getattr(player, "board", None) is not None else ""
        except Exception:
            screen_fen = ""
        real_fen = str(native.get("fen") or "") if native else screen_fen
        real_source = "NATIVE" if native else "SCREEN"
        internal_fen = str(snap.get("fen") or "")
        diff = []
        cause = ""
        try:
            import chess as _ch
            rb = _ch.Board(real_fen) if real_fen else None
            ib = _ch.Board(internal_fen) if internal_fen else None
            if rb is not None and ib is not None:
                for sq in _ch.SQUARES:
                    if rb.piece_at(sq) != ib.piece_at(sq):
                        diff.append(sq)
                if diff and native:
                    try:
                        nat = float(native.get("at", 0.0) or 0.0)
                        iat = float(snap.get("at", 0.0) or 0.0)
                        cause = "NATIVE новее" if nat >= iat else "INTERNAL новее"
                    except Exception:
                        cause = "расхождение"
                elif diff:
                    cause = "экран vs internal"
        except Exception:
            pass
        opp = {}
        try:
            ad = getattr(player, "_native_adapter_obj", None) if player is not None else None
            if ad is not None:
                try:
                    opp = dict(ad.opponent_status() or {})
                except Exception:
                    opp = {}
        except Exception:
            opp = {}
        phase = "—"
        try:
            own = {}
            try:
                if player is not None:
                    own = player.turn_ownership() or {}
            except Exception:
                own = {}
            mode = str(getattr(player, "game_mode", "") or "") if player is not None else ""
            state = str(getattr(player, "state", "") or "") if player is not None else ""
            if isinstance(own, dict) and own.get("expect") == "GAME_OVER":
                phase = "GAME_OVER"
            elif mode == "HINT_ONLY":
                try:
                    sess = player._hint_session() if player is not None else {}
                    phase = "HINT " + str((sess or {}).get("state") or "—")
                except Exception:
                    phase = "HINT"
            elif mode == "OBSERVE_ONLY":
                phase = "OBSERVE"
            elif state in ("EXECUTE_MOVE", "REALTIME_INPUT", "REALTIME_VERIFY"):
                phase = "AUTO_MOVING"
            elif isinstance(own, dict) and own.get("expect") == "THINK":
                phase = "AUTO_THINKING"
            elif isinstance(own, dict) and (own.get("sync_status") in ("UNCERTAIN", "RESYNC_REQUIRED")
                                            or own.get("expect") == "HOLD_RESYNC"):
                phase = "SYNCING"
            else:
                tasks = (opp.get("tasks") or []) if isinstance(opp, dict) else []
                running = [t for t in tasks if isinstance(t, dict)
                           and t.get("state") in ("queued", "running", "retry")]
                if running:
                    phase = "SITE_OPPONENT_THINKING"
                else:
                    phase = "WAITING_SITE_OPPONENT"
        except Exception:
            pass
        return {"snap": snap, "native": native, "screen_fen": screen_fen,
                "real_fen": real_fen, "real_source": real_source,
                "internal_fen": internal_fen, "diff": diff, "cause": cause,
                "player": player, "manager": manager, "opp": opp,
                "phase": phase}

    def _draw_board_canvas(self, board_fen, last_uci=None, diff=(), flipped=False):
        try:
            canvas = getattr(self, "_board_canvas", None)
            if canvas is None:
                return
            try:
                if not int(canvas.winfo_exists()):
                    return
            except Exception:
                return
            import chess as _ch
            if not str(board_fen or "").strip():
                size = max(200, min(int(canvas.winfo_width() or 480),
                                    int(canvas.winfo_height() or 480)))
                canvas.delete("all")
                cell = size / 8.0
                for rank in range(8):
                    for file in range(8):
                        x0, y0 = file * cell, rank * cell
                        fill = "#d5bd91" if (rank + file) % 2 else "#76573f"
                        canvas.create_rectangle(x0, y0, x0 + cell, y0 + cell,
                                                fill=fill, outline="")
                canvas.create_text(size / 2, size / 2,
                                   text="Нет подтверждённой позиции",
                                   fill="#efede8", font=("Segoe UI", 13, "bold"),
                                   justify="center")
                return
            board = _ch.Board(board_fen)
            glyphs = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟",
                      "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
            try:
                size = int(min(canvas.winfo_width(), canvas.winfo_height()) or 480)
            except Exception:
                size = 480
            if size < 200:
                size = 480
            sq = size / 8.0
            canvas.delete("all")
            last_sqs = set()
            try:
                if last_uci:
                    mv = _ch.Move.from_uci(str(last_uci))
                    last_sqs = {mv.from_square, mv.to_square}
            except Exception:
                pass
            check_sq = None
            try:
                if board.is_check():
                    king = board.king(board.turn)
                    if king is not None:
                        check_sq = int(king)
            except Exception:
                pass
            diffset = set(diff or [])
            for rank in range(8):
                for file in range(8):
                    disp_rank = 7 - rank if not flipped else rank
                    disp_file = file if not flipped else 7 - file
                    x0, y0 = disp_file * sq, disp_rank * sq
                    light = (rank + file) % 2 == 1
                    fill = "#d5bd91" if light else "#76573f"
                    canvas.create_rectangle(x0, y0, x0 + sq, y0 + sq,
                                            fill=fill, outline="")
                    sqid = _ch.square(file, rank)
                    if sqid in diffset:
                        canvas.create_rectangle(x0 + 2, y0 + 2, x0 + sq - 2, y0 + sq - 2,
                                                outline="#ff2222", width=3)
                    elif sqid in last_sqs:
                        canvas.create_rectangle(x0 + 2, y0 + 2, x0 + sq - 2, y0 + sq - 2,
                                                outline="#ffee00", width=3)
                    if sqid == check_sq:
                        canvas.create_oval(x0 + 4, y0 + 4, x0 + sq - 4, y0 + sq - 4,
                                           outline="#ff2222", width=3)
                    try:
                        piece = board.piece_at(sqid)
                    except Exception:
                        piece = None
                    if piece is not None:
                        try:
                            sym = piece.symbol()
                            g = glyphs.get(sym, "?")
                            color = "#ffffff" if piece.color == _ch.WHITE else "#111111"
                            canvas.create_text(x0 + sq / 2, y0 + sq / 2, text=g,
                                               font=("Segoe UI Symbol", int(sq * 0.62)),
                                               fill=color)
                        except Exception:
                            pass
            try:
                files = "abcdefgh" if not flipped else "hgfedcba"
                for i, ch in enumerate(files):
                    canvas.create_text(i * sq + 6, size - 8, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                    canvas.create_text(i * sq + 6, 8, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                ranks = "87654321" if not flipped else "12345678"
                for i, ch in enumerate(ranks):
                    canvas.create_text(8, i * sq + 6, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                    canvas.create_text(size - 8, i * sq + 6, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
            except Exception:
                pass
        except Exception:
            pass

    def _refresh_board_window(self):
        try:
            win = getattr(self, "_board_win", None)
            vars_ = getattr(self, "_board_vars", None)
            if win is None or vars_ is None:
                return
            try:
                alive = int(win.winfo_exists())
            except Exception:
                return
            if not alive:
                return
            glyphs = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟",
                      "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
            player = getattr(self, "player", None)
            snap = {}
            ssnap = {}
            cycle = "—"
            pgn = ""
            try:
                manager = getattr(player, "internal_board", None) if player is not None else None
                snap = dict(manager.snapshot()) if manager is not None else {}
            except Exception:
                snap = {}
            try:
                controller = getattr(player, "_realtime_controller", None) if player is not None else None
                sync = getattr(controller, "synchronizer", None) if controller is not None else None
                ssnap = dict(sync.snapshot()) if sync is not None else {}
            except Exception:
                ssnap = {}
            try:
                data = self._gather_board_data()
            except Exception:
                data = {}
            try:
                state = getattr(player, "state", None) if player is not None else None
                proven = bool(getattr(player, "_gameover_proven", False)) if player is not None else False
                clicked = bool(getattr(player, "_new_game_button_clicked_event", None).is_set()) \
                    if player is not None and getattr(player, "_new_game_button_clicked_event", None) is not None else False
                cycle = GameStateController.lifecycle(state, proven, clicked, False,
                                                     False, state == "STOPPED")
            except Exception:
                cycle = "—"
            try:
                self._draw_board_canvas(
                    str((data.get("internal_fen") or snap.get("fen")) or ""),
                    last_uci=snap.get("last_move"),
                    diff=data.get("diff") or (),
                    flipped=bool(getattr(self, "_board_flip_view", False)))
            except Exception:
                pass
            grid = "—"
            try:
                placement = str(snap.get("fen", "") or "").split(" ")[0]
                rows = placement.split("/") if placement else []
                flipped = bool(getattr(player, "flipped", False)) if player is not None else False
                if len(rows) == 8:
                    if flipped:
                        rows = rows[::-1]
                    out = []
                    for row in rows:
                        line = ""
                        for ch in row:
                            if ch.isdigit():
                                line += "·" * int(ch)
                            else:
                                piece = glyphs.get(ch, "?")
                                line += piece.upper() if ch.isupper() else piece.lower()
                        out.append(line)
                    grid = "\n".join(out)
            except Exception:
                grid = "—"
            try:
                pgn_full = manager.to_pgn() if manager is not None else ""
                pgn = pgn_full[-160:] if len(pgn_full) > 160 else pgn_full
            except Exception:
                pgn = ""
            try:
                native = data.get("native") or {}
                nat_age = -1.0
                try:
                    _nat_at = float(native.get("at", 0.0) or 0.0)
                    nat_age = time.monotonic() - _nat_at if _nat_at > 0 else -1.0
                except Exception:
                    nat_age = -1.0
                if native and native.get("fen"):
                    native_txt = ("connected srv_rev=%s sess=%s %s" % (
                        native.get("server_revision", native.get("revision", "?")),
                        str(native.get("session_token") or "")[:8] or "—",
                        "live" if 0 <= nat_age <= 3.0 else "STALE"))
                else:
                    native_txt = "unavailable (SCREEN)"
            except Exception:
                native_txt = "—"
                nat_age = -1.0
            try:
                lat = getattr(player, "latency", None) if player is not None else None
                lat = dict(lat or {}) if isinstance(lat, dict) else {}
                latency_txt = "native_poll=%sмс hint_detect=%sмс" % (
                    lat.get("native_poll_ms", "—"), lat.get("hint_detect_ms", "—"))
            except Exception:
                latency_txt = "—"
            try:
                diff = data.get("diff") or []
                if diff:
                    try:
                        import chess as _ch2
                        names = sorted(_ch2.square_name(int(s)) for s in diff[:12])
                    except Exception:
                        names = []
                    diff_txt = "РАСХОЖДЕНИЕ %d (%s) %s" % (
                        len(diff), ",".join(names), data.get("cause") or "")
                else:
                    diff_txt = "совпадают" if data.get("internal_fen") else "—"
            except Exception:
                diff_txt = "—"
            try:
                _cell_age = -1.0
                try:
                    _at = float(snap.get("at", 0.0) or 0.0)
                    _cell_age = time.monotonic() - _at if _at > 0 else -1.0
                except Exception:
                    _cell_age = -1.0
                _stale = _cell_age < 0 or _cell_age > 3.0
            except Exception:
                _stale = False
                _cell_age = -1.0
            try:
                src_txt = str(data.get("real_source") or "—")
                if not data.get("internal_fen"):
                    src_txt = "DISCONNECTED"
                elif _stale:
                    src_txt += " STALE"
            except Exception:
                src_txt = "—"
            try:
                check_age = time.monotonic() - float(ssnap.get("last_check_at", 0.0) or 0.0)
                if float(ssnap.get("last_check_at", 0.0) or 0.0) <= 0:
                    check_age = -1.0
            except Exception:
                check_age = -1.0
            try:
                opp = data.get("opp") or {}
                armed = opp.get("armed") or {} if isinstance(opp, dict) else {}
                tasks = opp.get("tasks") or [] if isinstance(opp, dict) else []
                if isinstance(opp, dict) and opp.get("opponent_scheduler_armed"):
                    parts = ["armed=%s game=%s trig_rev=%s job=%s/%s" % (
                        opp.get("armed_color", armed.get("color", "?")),
                        opp.get("armed_game_id", "?"),
                        opp.get("trigger_revision", "?"),
                        opp.get("job_id", "?"), opp.get("job_status", "?"))]
                    for t in tasks:
                        if not isinstance(t, dict):
                            continue
                        age = ""
                        try:
                            base = t.get("started_at") or t.get("queued_at") or 0.0
                            age = " %.0fs" % max(0.0, time.monotonic() - float(base))
                        except Exception:
                            pass
                        parts.append("%s%s%s" % (
                            t.get("state", "?"), age,
                            (" err=" + str(t.get("failure_reason") or t.get("error") or "")) if (t.get("error") or t.get("failure_reason")) else ""))
                    site_opp_txt = "соперник сайта: " + " | ".join(parts)
                elif armed:
                    parts = ["armed=%s" % armed.get("color", "?")]
                    for t in tasks:
                        if not isinstance(t, dict):
                            continue
                        age = ""
                        try:
                            base = t.get("started_at") or t.get("queued_at") or 0.0
                            age = " %.0fs" % max(0.0, time.monotonic() - float(base))
                        except Exception:
                            pass
                        parts.append("%s%s%s" % (
                            t.get("state", "?"), age,
                            (" err=" + str(t.get("error") or "")) if t.get("error") else ""))
                    site_opp_txt = "соперник сайта: " + " | ".join(parts)
                else:
                    site_opp_txt = "соперник сайта: не запланирован"
            except Exception:
                site_opp_txt = "—"
            values = {
                "grid": grid,
                "move": str(snap.get("last_move") or "—") + " / " + str(snap.get("last_origin") or "—"),
                "turn": "white" if snap.get("turn") else ("black" if snap.get("turn") is False else "—"),
                "fen": str(snap.get("fen") or "—"),
                "sync": str(ssnap.get("state") or "—") + " conf=" + str(ssnap.get("confidence", "—")),
                "rev": "local_rev=" + str(snap.get("revision", "—")) + " srv_rev=" + str((data.get("native") or {}).get("server_revision", (data.get("native") or {}).get("revision", "—"))) + " game=" + str(snap.get("game_id") or "—") + " ply=" + str(snap.get("ply", "—")) + (" STALE" if _stale else " live"),
                "div": str(ssnap.get("last_divergence") or "—"),
                "check": ("%.1fs ago" % check_age) if check_age >= 0 else "—",
                "events": "confirmed=" + str(ssnap.get("confirmed", "—")) + " unconfirmed=" + str(ssnap.get("unconfirmed", "—")),
                "cycle": str(cycle),
                "pgn": pgn or "—",
                "source": src_txt,
                "native": native_txt,
                "latency": latency_txt,
                "diff": diff_txt,
                "phase": str(data.get("phase") or "—"),
                "site_opp": site_opp_txt,
            }
            for key, var in vars_.items():
                try:
                    var.set(values.get(key, "—"))
                except Exception:
                    pass
            try:
                self.root.after(500, self._refresh_board_window)
            except Exception:
                pass
        except Exception:
            pass

    def _close_overlay_windows_for_pid(self, pid):
        if os.name != "nt":
            return False
        try:
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            user32.GetWindowThreadProcessId.argtypes = [
                wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD
            user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                            wintypes.WPARAM, wintypes.LPARAM]
            user32.PostMessageW.restype = wintypes.BOOL
            callback_type = ctypes.WINFUNCTYPE(
                wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            posted = []

            def close_window(hwnd, _lparam):
                window_pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_pid))
                if int(window_pid.value) == int(pid):
                    posted.append(bool(user32.PostMessageW(
                        hwnd, 0x0010, 0, 0)))
                return True

            callback = callback_type(close_window)
            user32.EnumWindows(callback, 0)
            return any(posted)
        except (AttributeError, OSError, TypeError, ValueError):
            return False

    def _cleanup_stale_overlay_processes(self):
        if os.name != "nt":
            return 0
        try:
            import psutil
        except ImportError:
            self._worker_log(
                "[overlay] stale-process scan unavailable: psutil not installed")
            return 0
        root = Path(__file__).resolve().parent
        overlay_path = os.path.normcase(str(root / "gui" / "hint_overlay.py"))
        launcher_path = os.path.normcase(str(root / "chess_ai_pro_launcher.py"))
        closed = 0
        for process in psutil.process_iter(("pid", "ppid", "cmdline")):
            try:
                info = process.info
                command = list(info.get("cmdline") or [])
                if len(command) < 2 or int(info.get("pid") or 0) == os.getpid():
                    continue
                script = os.path.normcase(str(Path(command[1]).resolve()))
                if script != overlay_path:
                    continue
                parent_is_launcher = False
                parent_pid = int(info.get("ppid") or 0)
                if parent_pid > 0:
                    try:
                        parent_command = psutil.Process(parent_pid).cmdline()
                        parent_is_launcher = any(
                            os.path.normcase(str(Path(arg).resolve())) == launcher_path
                            for arg in parent_command[1:])
                    except (psutil.NoSuchProcess, psutil.AccessDenied,
                            OSError, ValueError):
                        parent_is_launcher = False
                if parent_is_launcher:
                    continue
                if not self._close_overlay_windows_for_pid(process.pid):
                    continue
                try:
                    process.wait(timeout=1.5)
                    closed += 1
                    self._worker_log(
                        f"[overlay] stale window closed pid={process.pid}")
                except psutil.TimeoutExpired:
                    self._worker_log(
                        f"[overlay-warning] close requested but process remains pid={process.pid}")
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError,
                    TypeError, ValueError):
                continue
        return closed

    def clear_all_overlays(self):
        try:
            self.stop()
        except Exception as exc:
            self._worker_log(
                f"[overlay-warning] stop before clear failed: {type(exc).__name__}")
        self._cancel_hint_poll()
        self._stop_hint_overlay()
        self._stop_review_overlay()
        closed = self._cleanup_stale_overlay_processes()
        try:
            _, _, env = self._hint_process_environment()
            paths = [env.get("CHESS_HINT_FILE"), env.get("CHESS_HINT_STOP_FILE"),
                     env.get("CHESS_HINT_TURN_SYNC_FILE")]
            sync_path = env.get("CHESS_HINT_TURN_SYNC_FILE")
            if sync_path:
                paths.append(str(hint_sync_ipc.response_path(Path(sync_path))))
            for value in paths:
                if value:
                    Path(value).unlink(missing_ok=True)
        except (OSError, ValueError, TypeError) as exc:
            self._worker_log(
                f"[overlay-warning] hint-state cleanup failed: {type(exc).__name__}")
        self._worker_log(
            f"[overlay] all overlays cleared; stale windows closed={closed}")
        try:
            self.status.set("Оверлеи удалены; автоигра, подсказки и судья остановлены.")
        except Exception:
            pass
        self._sync_hint_controls()

    def stop(self):
        self._stop_move_review()
        hint_was_active = self._hint_engine_alive()
        self._hard_stop_player("Stop")
        hint_stopped = self._stop_hint_engine()
        if hint_stopped or not self._hint_engine_alive():
            self._stop_hint_overlay()
            self._release_hint_owner()
            self._cancel_hint_poll()
        else:
            self._schedule_hint_poll()
        self._sync_hint_controls()
        if hint_was_active and not self.running:
            self.status.set(
                "Независимые подсказки остановлены."
                if hint_stopped else
                "Не удалось остановить независимые подсказки; процесс ещё работает.")

    def record_manual_win(self):
        player = self.player
        if not self.running or player is None:
            self.status.set("Нет активной партии для ручного учёта победы.")
            return
        try:
            accepted = bool(player.request_manual_result("win"))
        except Exception as exc:
            self._worker_log(
                f"[game-end] manual win request failed: {type(exc).__name__}: {exc}")
            accepted = False
        if accepted:
            self.status.set(
                "Ручная победа принята: завершаю партию, записываю результат и ELO.")
        else:
            self.status.set(
                "Победа не засчитана: дождитесь распознавания активной доски "
                "или проверьте, не завершена ли партия уже.")

    def _vision_port(self):
        try:
            return int(os.environ.get("CHESS_VISION_PORT", "9001") or 9001)
        except Exception:
            return 9001

    def _vision_alive(self):
        try:
            import socket as _sock
            port = self._vision_port()
            s = _sock.create_connection(("127.0.0.1", port), timeout=0.3)
            try:
                s.close()
            except Exception:
                pass
            return True
        except Exception:
            return False

    def _ensure_vision_server(self):
        """Start the vision WS server if nothing listens on its port.

        Returns True when the port is reachable afterwards. No popups —
        the caller decides how to report.
        """
        try:
            proc = getattr(self, "vision_proc", None)
            if proc is not None and proc.poll() is None and self._vision_alive():
                return True, "already running"
        except Exception:
            pass
        if self._vision_alive():
            return True, "external server already listening"
        try:
            import sys as _sys
            root = Path(__file__).resolve().parent
            srv = root / "tools" / "chess_vision_server.py"
            if not srv.exists():
                return False, "chess_vision_server.py not found"
            env = dict(os.environ)
            creation = 0
            try:
                creation = subprocess.CREATE_NO_WINDOW
            except Exception:
                creation = 0
            _vlog_path = root / "logs" / "autoplay" / "vision_server.log"
            try:
                _vlog_path.parent.mkdir(parents=True, exist_ok=True)
                _vlog = open(_vlog_path, "ab")
            except Exception:
                _vlog = None
            proc = subprocess.Popen(
                [_sys.executable or "python", "-m", "tools.chess_vision_server",
                 "--port", str(self._vision_port()),
                 "--key", str(env.get("CHESS_VISION_KEY", "chess_secret_2024"))],
                cwd=str(root), env=env,
                stdout=_vlog, stderr=subprocess.STDOUT,
                creationflags=creation)
            if _vlog is not None:
                _vlog.close()
            self.vision_proc = proc
            for _ in range(20):
                time.sleep(0.25)
                if self._vision_alive():
                    return True, f"started pid={proc.pid}"
                try:
                    if proc.poll() is not None:
                        detail = f"server exited code={proc.poll()}"
                        try:
                            lines = _vlog_path.read_text(
                                encoding="utf-8", errors="replace").splitlines()
                            useful = [line for line in lines[-30:]
                                      if line.strip()]
                            if useful:
                                detail += "; " + " | ".join(useful[-4:])[-900:]
                        except Exception:
                            pass
                        return False, detail
                except Exception:
                    pass
            return False, "server did not open the port in 5s"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def start_vision_server(self):
        try:
            proc = getattr(self, "vision_proc", None)
            if proc is not None and proc.poll() is None:
                self._append_terminal("[launcher] vision WS server already running "
                                      f"(pid={proc.pid})")
                return
        except Exception:
            pass
        ok, detail = self._ensure_vision_server()
        if ok:
            self._append_terminal(f"[launcher] vision WS server OK ({detail}, "
                                  f"ws://127.0.0.1:{self._vision_port()}); "
                                  f"hybrid backend will pick it up within ~30s")
        else:
            messagebox.showerror("Vision WS", f"failed to start: {detail}")

    def show_window(self):
        self.root.deiconify()
        self.root.state("normal")
        self.root.lift()
        self._apply_window_pin()
        try:
            self.root.focus_force()
        except Exception:
            pass

    def _handle_sigint(self, signum, frame):
        self._stop_from_ctrl_c()

    def on_close(self):
        if getattr(self, "_closing", False):
            return
        self._closing = True
        review_poll = getattr(self, "_review_poll_id", None)
        if review_poll is not None:
            try:
                self.root.after_cancel(review_poll)
            except tk.TclError:
                pass
            self._review_poll_id = None
        try:
            self._stop_move_review()
        except Exception as exc:
            self._worker_log(f"[move-review] GUI shutdown: {exc}")
        review_thread = getattr(self, "_review_thread", None)
        if review_thread is not None and review_thread.is_alive():
            review_thread.join(timeout=2.0)
        self._stop_review_overlay()
        try:
            self._save_launcher_settings()
        except Exception:
            pass
        try:
            if self._previous_sigint is not None:
                signal.signal(signal.SIGINT, self._previous_sigint)
        except (ValueError, OSError):
            pass


        try:
            if self.player is not None and hasattr(self.player,
                                                   "request_stop"):
                self.player.request_stop("close")
        except Exception:
            pass
        try:
            self._stop_hint_engine()
            self._cancel_hint_poll()
        except Exception:
            pass
        try:
            self._stop_hint_overlay()
        except Exception:
            pass
        worker = self.worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        try:
            if self._session_log_fh is not None:
                self._session_log_fh.flush()
                self._session_log_fh.close()
        except Exception:
            pass
        self._session_log_fh = None
        self.root.destroy()


if __name__ == "__main__":
    try:
        from telemetry import start_session
        start_session("chess_ai_pro_launcher.py")
    except Exception:
        pass
    root = tk.Tk()
    app = ScreenAutoLauncher(root)
    root.mainloop()

                          moves_txt = "соперник: " + ", ".join(
                                "%s(%s)" % (m.get("uci", "?"), m.get("label", "?")) for m in _last)
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                controller = getattr(player, "_realtime_controller", None) if player is not None else None
                diag = (getattr(controller, "_last_search_diag", None) or {}) if controller is not None else {}
                info = (diag.get("diag", {}) or {})
                sync = getattr(controller, "synchronizer", None) if controller is not None else None
                sstate = (sync.snapshot().get("state") if sync is not None else "—")
                clk = None
                try:
                    clk = player._own_clock_seconds(max_age_s=8.0) if player is not None else None
                except Exception:
                    clk = None
                pos_txt = ("best %(b)s | pv %(pv)s | depth %(d)s/%(s)s | nodes %(n)s | score %(sc)s | "
                           "время поиска %(t)s мс | часы %(clk)s | sync %(sync)s | режим %(mode)s") % {
                    "b": info.get("bestmove", "—"), "pv": "+".join(info.get("pv", []) or []) or "—",
                    "d": info.get("depth", "—"), "s": info.get("seldepth", "—"),
                    "n": info.get("nodes", "—"), "sc": info.get("score_cp", info.get("score_mate", "—")),
                    "t": diag.get("think_ms", "—"),
                    "clk": ("%.0fс" % clk) if clk else "—",
                    "sync": sstate, "mode": info.get("mode", "—")}
            except Exception:
                pass
            for key, val in (("ai", ai_txt), ("opp", opp_txt), ("pos", pos_txt), ("moves", moves_txt)):
                try:
                    vars_[key].set(val)
                except Exception:
                    pass
            try:
                self.root.after(2000, self._refresh_analysis_window)
            except Exception:
                pass
        except Exception:
            pass

    def _on_term_tab_changed(self, _event=None):
        try:
            if str(self._term_nb.select()) == str(self._term_nb.tabs()[1]):
                self._refresh_elo_tab_now()
        except Exception:
            pass

    def _refresh_elo_tab_now(self):
        try:
            from analysis.elo_summary import load_display_summary
            st = load_display_summary(Path(__file__).resolve().parent / "data" / "autoplay")
        except Exception:
            st = None
        self._refresh_elo_tab(st)

    @staticmethod
    def _elo_fmt_span(seconds):
        try:
            seconds = max(0, int(seconds))
        except Exception:
            return "—"
        h, rem = divmod(seconds, 3600)
        m, _ = divmod(rem, 60)
        if h:
            return f"{h}ч {m:02d}м"
        if m:
            return f"{m}м"
        return f"{seconds}с"

    def _refresh_elo_tab(self, st):
        tree = getattr(self, "_elo_tree", None)
        if tree is None:
            return
        try:
            hist = list((st or {}).get("history") or [])
            rating = float((st or {}).get("rating", 1500.0))
            live = (st or {}).get("live") or {}
            sig = (len(hist), round(rating, 1),
                   hist[-1].get("ts") if hist else None,
                   str(live.get("opp_elo")), str(live.get("S")))
            if sig == getattr(self, "_elo_sig", None):
                return
            self._elo_sig = sig
            for row in tree.get_children():
                tree.delete(row)
            if not hist and not int((st or {}).get("games", 0) or 0):
                self._elo_sum_var.set("ELO: 1500 (ещё нет партий)")
                self._elo_tot_var.set("")
                self._elo_extra_var.set("")
                return
            import datetime as _dt
            total_delta = rating - 1500.0
            span = (self._elo_fmt_span(
                (hist[-1].get("ts", 0) or 0) - (hist[0].get("ts", 0) or 0))
                    if hist else "—")
            w = int((st or {}).get("wins", 0) or 0)
            d = int((st or {}).get("draws", 0) or 0)
            l = int((st or {}).get("losses", 0) or 0)
            n = int((st or {}).get("games", 0) or 0)
            winrate = 100.0 * (w + 0.5 * d) / max(1, n)
            streak, i = 0, len(hist) - 1
            while i >= 0 and (hist[i].get("score", 0) or 0) == 1.0:
                streak += 1
                i -= 1
            opps = [e.get("opp_elo") for e in hist
                    if isinstance(e.get("opp_elo"), (int, float))]
            avg_opp = sum(opps) / len(opps) if opps else None
            best = max(hist, key=lambda e: float(e.get("delta", 0) or 0)) if hist else {}
            last5 = hist[-5:]
            l5w = sum(1 for e in last5 if (e.get("score", 0) or 0) == 1.0)
            legacy_games = int((st or {}).get("legacy_games", 0) or 0)
            legacy_text = (f"  • Подсказки ELO: {float((st or {}).get('legacy_rating', 1500.0)):.0f} "
                           f"({legacy_games} партий)" if legacy_games else "")
            self._elo_sum_var.set(
                f"ELO авто: {rating:.0f} ({total_delta:+.0f} за всё время, {span}){legacy_text}")
            total_w = w + int((st or {}).get("legacy_wins", 0) or 0)
            total_d = d + int((st or {}).get("legacy_draws", 0) or 0)
            total_l = l + int((st or {}).get("legacy_losses", 0) or 0)
            total_n = n + int((st or {}).get("legacy_games", 0) or 0)
            total_winrate = 100.0 * (total_w + 0.5 * total_d) / max(1, total_n)
            self._elo_tot_var.set(
                f"Партий всего: {total_n} ({n} авто + {total_n-n} подсказки)  •  "
                f"Побед: {total_w}  •  Ничьих: {total_d}  •  "
                f"Поражений: {total_l}  •  Набрано: {total_winrate:.0f}%  •  "
                f"Серия побед: {streak}")
            extra = (f"Средний соперник: ~{avg_opp:.0f}" if avg_opp else
                     "Средний соперник: —")
            if hist:
                extra += (f"  •  Лучшая партия: {best.get('delta', 0):+.0f} "
                          f"vs ~{best.get('opp_elo', '—')}  •  "
                          f"Последние {len(last5)}: {l5w}W")
            try:
                _s = live.get("S", None)
                _oe = live.get("opp_elo", None)
                if _s is not None:
                    extra += (f"  •  Сейчас против ~{_oe} "
                              f"(сила S={float(_s):.2f})")
            except Exception:
                pass
            self._elo_extra_var.set(extra)
            for idx, e in enumerate(hist, 1):
                try:
                    t = _dt.datetime.fromtimestamp(
                        float(e.get("ts", 0) or 0)).strftime("%d.%m %H:%M")
                except Exception:
                    t = "—"
                sc = e.get("score", 0) or 0
                if sc == 1.0:
                    res, tag = "1-0 • победа", "win"
                elif sc == 0.5:
                    res, tag = "½-½ • ничья", "draw"
                else:
                    res, tag = "0-1 • поражение", "loss"
                tree.insert("", "end", values=(
                    idx, t, res,
                    f"~{e.get('opp_elo', '—')}",
                    f"{float(e.get('delta', 0) or 0):+.1f}",
                    f"{float(e.get('rating_after', 0) or 0):.0f}"),
                    tags=(tag,))
            try:
                kids = tree.get_children()
                if kids:
                    tree.see(kids[-1])
            except Exception:
                pass
        except Exception:
            pass

    def _copy_elo_table(self):
        try:
            lines = [self._elo_sum_var.get(), self._elo_tot_var.get(),
                     self._elo_extra_var.get(), ""]
            tree = getattr(self, "_elo_tree", None)
            if tree is not None:
                lines.append("#\tВремя\tРезультат\tСоперник\tΔ ELO\tРейтинг")
                for row in tree.get_children():
                    lines.append("\t".join(
                        str(v) for v in tree.item(row, "values")))
            self.root.clipboard_clear()
            self.root.clipboard_append("\n".join(lines))
            self.status.set("ELO-таблица скопирована в буфер обмена.")
        except Exception as exc:
            self.status.set(f"Не скопировалось: {exc}")

    def _append_terminal(self, text):
        self.terminal.insert("end", self._number_terminal_line(text) + "\n")
        self.terminal.see("end")

    def _number_terminal_line(self, text):
        with self._terminal_seq_lock:
            self._terminal_seq += 1
            sequence = self._terminal_seq
        return f"[#{sequence:06d}] {text}"

    def _poll_log_queue(self):
        batch = []
        try:
            while len(batch) < 500:
                batch.append(self.log_queue.get_nowait())
        except queue.Empty:
            pass
        if batch:
            numbered = [self._number_terminal_line(line) for line in batch]
            self.terminal.insert("end", "\n".join(numbered) + "\n")
            try:
                lines = int(self.terminal.index("end-1c").split(".")[0])
                if lines > 6000:
                    self.terminal.delete("1.0", f"{lines - 5000}.0")
            except Exception:
                pass
            self.terminal.see("end")
        try:
            if self.root.winfo_exists():
                controller = getattr(self.player, "_realtime_controller", None)
                if controller is not None and (
                        time.monotonic() - float(getattr(
                            self, "_realtime_label_at", 0.0) or 0.0)) >= 0.25:
                    self._realtime_label_at = time.monotonic()
                    try:
                        snap = controller.refresh_stats_snapshot()
                    except Exception:
                        snap = {}
                    _main, _second, _stale = format_stats_snapshot(snap)
                    self.realtime_effective_var.set(_main)
                    if _second:
                        try:
                            self.stats_var.set(_second)
                        except Exception:
                            pass
                    try:
                        _real = self._topmost_real_state()
                        if _real is None:
                            self._topmost_indicator_var.set("Topmost: —")
                        elif _real.get("topmost"):
                            self._topmost_indicator_var.set("Topmost: ON")
                            self._topmost_real_mismatch = 0
                        else:
                            self._topmost_real_mismatch = int(
                                getattr(self, "_topmost_real_mismatch", 0) or 0) + 1
                            self._topmost_indicator_var.set("Topmost: OFF — восстанавливаю…")
                            if self.running:
                                self._apply_window_pin()
                    except Exception:
                        pass
                self.root.after(40 if batch else 80, self._poll_log_queue)
        except tk.TclError:
            pass

    def _live_opponent_strength_text(self):
        try:
            root = Path(__file__).resolve().parent / "data" / "autoplay"
            hint_proc = getattr(self, "_hint_engine_proc", None)
            active = []
            if self.running:
                active.append((root, os.getpid()))
            if hint_proc is not None and hint_proc.poll() is None:
                active.insert(0, (root / "hints", hint_proc.pid))
            for directory, pid in active:
                label_path = directory / "player_labels.json"
                if label_path.exists():
                    label = json.loads(label_path.read_text(encoding="utf-8"))
                    opponent = label.get("opponent") or {}
                    if label.get("pid") == pid and opponent.get("rating"):
                        suffix = "?" if opponent.get("provisional") else ""
                        return (f"Соперник: {opponent.get('name') or '—'} · "
                                f"ELO на экране {opponent['rating']}{suffix}")
        except (OSError, ValueError, TypeError):
            pass
        try:
            p = Path(__file__).resolve().parent / "data" / "autoplay" / "inner_elo.json"
            st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            live = (st or {}).get("live") or {}
        except Exception:
            live = {}
        try:
            s = live.get("S", None)
            oe = live.get("opp_elo", None)
            seen = int(live.get("seen", 0) or 0)
            analyzed = int(live.get("analyzed", 0) or 0)
            pending = int(live.get("pending", 0) or 0)
            blunders = int(live.get("blunders", 0) or 0)
            meaningful = int(live.get("meaningful", 0) or 0)
            moves = int(live.get("moves", 0) or 0)
            if oe is None and s is None:
                return None
            if oe is None:
                return (f"Соперник: ELO известен: нет • индекс S={float(s):.2f} "
                        f"(предварительно) • анализ {analyzed} (очередь {pending})")
            lo = live.get("opp_lo", None)
            hi = live.get("opp_hi", None)
            conf = live.get("conf", None)
            prov = bool(live.get("provisional", False) or seen < 6)
            band = (f"{lo}–{hi}" if lo is not None and hi is not None
                    else "—")
            acpl = live.get("acpl", None)
            acc = live.get("accuracy", None)
            parts = [f"Соперник: ELO известен: нет",
                     f"оценка ~{int(oe)} [{band}]"
                     + (" (предварительно, не рейтинг)" if prov else ""),
                     f"conf={conf}" if conf is not None else None,
                     f"S={float(s):.2f}" if s is not None else None,
                     f"ACPL {acpl}" if acpl is not None else None,
                     f"acc {acc}%" if acc is not None else None,
                     f"ходы {meaningful}/{moves}" if moves else None,
                     f"анализ {analyzed} (очередь {pending})",
                     f"зевки {blunders}"]
            return " • ".join(x for x in parts if x)
        except Exception:
            return None

    def _poll_elo(self):
        try:
            from analysis.elo_summary import load_display_summary
            st = load_display_summary(Path(__file__).resolve().parent / "data" / "autoplay")
            if st:
                r = float(st.get("rating", 1500.0))
                g = int(st.get("total_games", st.get("games", 0)) or 0)
                w = int(st.get("total_wins", st.get("wins", 0)) or 0)
                d = int(st.get("total_draws", st.get("draws", 0)) or 0)
                l = int(st.get("total_losses", st.get("losses", 0)) or 0)
                dl = float(st.get("last_delta", 0.0) or 0.0)
                lr = str(st.get("last_result") or "—")
                ds = f"{dl:+.1f}" if dl else "±0"
                self.elo_main_var.set(
                    f"ELO авто: {r:.1f} ({ds} за {lr}) | Всего партий: {g} "
                    f"({w}W-{d}D-{l}L)")
                live = st.get("live") or {}
                live_text = self._live_opponent_strength_text()
                if live_text is not None:
                    self.elo_live_var.set(live_text)
                else:
                    self.elo_live_var.set("Соперник: оценка ожидается")
                up = int(st.get("upsets", 0) or 0)
                upp = int(st.get("upset_penalties", 0) or 0)
                ov = int(st.get("overestimates", 0) or 0)
                ovp = int(st.get("over_penalties", 0) or 0)
                thr = float(st.get("fast_threshold", 0.65) or 0.65)
                self.elo_cal_var.set(
                    f"Ошибки оценки: считал слабым и проиграл — {up} "
                    f"(штраф {upp}) • считал сильным, а он слабый — {ov} "
                    f"(штраф {ovp}) • порог fast {thr:.2f}")
                self._refresh_elo_tab(st)
            else:
                self.elo_main_var.set("ELO: 1500 (ещё нет партий)")
                self.elo_live_var.set(self._live_opponent_strength_text() or "Соперник: оценка ожидается")
                self.elo_cal_var.set("Калибровка: —")
                self._refresh_elo_tab(None)
        except Exception:
            pass
        try:
            if self.root.winfo_exists():
                self.root.after(2000, self._poll_elo)
        except tk.TclError:
            pass

    def _tk_handle(self):
        try:
            return int(self.root.winfo_id() or 0)
        except Exception:
            return 0

    def _tk_pin_event(self):
        try:
            self.root.event_generate("<<TopmostPin>>", when="tail")
        except Exception:
            pass

    def _topmost_real_state(self):
        try:
            if os.name != "nt":
                return None
            hwnd = self._tk_handle()
            if not hwnd:
                return None
            root_hwnd = int(ctypes.windll.user32.GetAncestor(hwnd, 2) or 0) or hwnd
            style = int(ctypes.windll.user32.GetWindowLongW(root_hwnd, -20))
            return {"hwnd": root_hwnd, "topmost": bool(style & 0x8)}
        except Exception:
            return None

    def _terminal_message(self, message):
        payload = re.sub(r"^\[\d{2}:\d{2}:\d{2}\.\d{3}\] \[\+[^]]+\] \[#\d+\] \[[^]]+\] ", "", str(message)).strip()
        if payload.startswith(("[diag]", "[perf]", "[dpi]", "[board-diag]")):
            return None
        hint = re.match(r"\[hint\] ([a-h][1-8][a-h][1-8][qrbn]?) .*depth=(\d+)", payload)
        if hint:
            compact = f"Подсказка: {hint.group(1)} · глубина {hint.group(2)}"
        elif payload.startswith("[repair]"):
            compact = "Восстановление: " + payload[len("[repair]"):][:210]
        elif payload.startswith("[move-review] "):
            compact = "Судья · " + payload[len("[move-review] "):][:220]
        elif payload.startswith("[hint] ты сыграл "):
            move = payload.split()[3]
            compact = f"Твой ход принят: {move}"
        elif payload.startswith("[hint] жду твой ход"):
            return None
        elif payload == "BOARD FOUND":
            compact = "Доска найдена."
        elif payload.startswith("[screen-auto] Доска не найдена"):
            compact = "Ищу доску…"
        elif payload.startswith("[realtime] INPUT SAFE-HOLD"):
            match = re.search(r"verdict=([^\s]+)", payload)
            compact = ("Ожидание: позиция не сходится"
                       + (f" ({match.group(1)})" if match else ""))
        elif "Соперник сдался" in payload:
            compact = "Соперник сдался — ваша победа!"
        elif payload.startswith("[auto-side] determining "):
            try:
                _m = re.search(r"elapsed=([0-9.]+)", payload)
                _el = float(_m.group(1)) if _m else 0.0
            except Exception:
                _el = 0.0
            if _el >= 12.0:
                compact = ("Сторона не определяется — перезапустите "
                           "с ручной стороной")
            else:
                compact = "Определяю вашу сторону…"
        elif payload.startswith("[opponent] move="):
            compact = "Ход соперника: " + payload.split("san=", 1)[-1]
        elif payload.startswith("[autoplay] selected "):
            match = re.search(
                r"\[autoplay\] selected (\S+) (\S+) uci=(\S+) side=(\S+) source=(\S+) depth=(\d+) score_cp=(\S+)",
                payload)
            compact = (f"ИИ выбрал ход: {match.group(1)} {match.group(2)} "
                       f"({match.group(3)}) · {match.group(5)}, глубина {match.group(6)}, "
                       f"оценка {match.group(7)}"
                       if match else payload[:220])
        elif payload.startswith("[autoplay] source click sent"):
            compact = "Ход ИИ: " + payload[len("[autoplay] "):]
        elif payload.startswith("[autoplay] source selection confirmed"):
            compact = "Ход ИИ: " + payload[len("[autoplay] "):]
        elif payload.startswith("[autoplay] destination click sent"):
            compact = "Ход ИИ: " + payload[len("[autoplay] "):]
        elif payload.startswith("[autoplay] drag sent") or payload.startswith("[autoplay] drag fallback sent"):
            compact = "Ход ИИ: " + payload[len("[autoplay] "):]
        elif payload.startswith("[realtime] input-hold "):
            compact = "Автоплей ждёт подтверждения хода: " + payload[len("[realtime] input-hold "):]
        elif payload.startswith("[realtime] watch-only "):
            compact = "Автоплей проверяет уже отправленный ход: " + payload[len("[realtime] watch-only "):]
        elif payload.startswith("[realtime] candidate confirmed "):
            match = re.search(r"candidate confirmed (\S+) (\S+) uci=(\S+)", payload)
            compact = (f"На доске распознан ход: {match.group(1)} {match.group(2)} ({match.group(3)})"
                       if match else payload[:220])
        elif payload.startswith("[realtime] CONFIRMED "):
            match = re.search(r"CONFIRMED (\S+) (\S+) uci=(\S+)", payload)
            compact = (f"Ход ИИ подтверждён: {match.group(1)} {match.group(2)} ({match.group(3)})"
                       if match else payload[:220])
        elif payload.startswith("[realtime] forced-loss continuation "):
            compact = "ИИ продолжает единственным легальным ходом: " + payload[len("[realtime] forced-loss continuation "):]
        elif payload.startswith("[realtime] safety-fallback-unavailable"):
            compact = "ИИ продолжает легальный ход: безопасный запасной ход не найден."
        elif " ERROR id=" in payload:
            error = re.search(
                r"\[([a-z_-]+)\] ERROR id=(\S+) stage=(\S+) "
                r"what=\"([^\"]*)\" cause=\"([^\"]*)\" "
                r"how=\"([^\"]*)\" action=\"([^\"]*)\"",
                payload)
            compact = (
                f"Ошибка {error.group(2)} ({error.group(3)}): "
                f"{error.group(4)}. Причина: {error.group(5)}. "
                f"Как возникла: {error.group(6)}. "
                f"Что проверить: {error.group(7)}"
                if error else payload[:220])
        elif payload.startswith("[ERROR]"):
            error = re.search(r"type=(\S+) message=(.*?) action=", payload)
            compact = (f"Ошибка: {error.group(1)}: {error.group(2)}" if error else payload[:220])
        elif payload.startswith("[launcher] game mode:"):
            compact = "Режим: подсказки." if "HINT_ONLY" in payload else "Режим: автоплей."
        elif payload.startswith("[control] stop requested"):
            compact = "Остановка."
        elif payload.startswith("[resume] MANUAL POSITION CONFIRMATION REQUIRED"):
            compact = (
                "Автоплей остановлен: позиция не подтверждена. "
                "Сверьте расстановку, сторону хода, рокировку и взятие "
                "на проходе вручную, затем запустите снова.")
        elif "GAME OVER" in payload or payload.startswith("[auto-new-game] MATCH_STARTED"):
            compact = payload[:220]
        elif payload.startswith("[resume] current board not yet proven"):
            compact = "Проверяю позицию на доске…"
        elif payload.startswith("[skin-visibility]"):
            compact = payload.split("]", 1)[-1].strip()
        elif not payload.startswith("[") and not re.match(r"^(x:|y:|width:|height:|Square size:|Confidence:|=)", payload):
            compact = payload[:220]
        elif any(word in payload.lower() for word in ("error", "failed", "ошиб", "не найден")):
            compact = payload[:220]
        else:
            return None
        now = time.monotonic()
        recent = getattr(self, "_terminal_recent", None)
        if recent is None:
            recent = {}
            self._terminal_recent = recent
        interval = 15.0 if (compact in ("Доска найдена.", "Ищу доску…", "Проверяю позицию на доске…", "Определяю вашу сторону…", "Сторона не определяется — перезапустите с ручной стороной") or compact.startswith("Ожидание: позиция не сходится")) else 5.0
        if now - recent.get(compact, -1000.0) < interval:
            return None
        if len(recent) >= 128:
            recent.clear()
        recent[compact] = now
        return f"[{time.strftime('%H:%M:%S')}] {compact}"

    def _worker_log(self, message):
        text = str(message)
        visible = self._terminal_message(text)
        if visible:
            self.log_queue.put(visible)

        if '"event": "position"' in text:
            try:
                fm = re.search(r'"fullmove"\s*:\s*(\d+)', text)
                turn = re.search(r'"turn"\s*:\s*"(white|black)"', text)
                last = re.search(r'"last_move"\s*:\s*"([^"]+)"', text)
                if fm:
                    self._match_fullmove = max(1, int(fm.group(1)))
                if turn:
                    self._match_turn = turn.group(1)
                if last:
                    self._match_last_move = last.group(1)
                self.root.after(0, self._update_match_display)
            except Exception:
                pass

        if "[auto-new-game] MATCH_STARTED" in text:
            try:
                idx_m = re.search(r"index=(\d+)", text)
                side_m = re.search(r"side=(white|black)", text)
                idx = int(idx_m.group(1)) if idx_m else 1
                side = side_m.group(1) if side_m else None

                def _reset_for_new_match():
                    self._match_started_at = time.monotonic()
                    self._match_finished_elapsed = None
                    self._match_fullmove = 1
                    self._match_turn = "white"
                    self._match_last_move = None
                    side_ru = (
                        "белые" if side == "white" else
                        "чёрные" if side == "black" else "авто"
                    )
                    self.status.set(
                        f"Новая партия #{idx} запущена автоматически • "
                        f"сторона: {side_ru}"
                    )
                    self._update_match_display()

                self.root.after(0, _reset_for_new_match)
            except Exception:
                pass

        if "[auto-new-game] FOUND button" in text:
            try:
                self.root.after(
                    0, lambda: self.status.set(
                        "Партия окончена. Найдена кнопка «New 3 min» — "
                        "запускаю следующую игру…"
                    )
                )
            except Exception:
                pass

        if "[auto-side] LOCKED side=" in text:
            try:
                m = re.search(r"\[auto-side\] LOCKED side=(white|black).*?confidence=([0-9.]+)", text)
                if m:
                    side_ru = "Белые" if m.group(1) == "white" else "Чёрные"
                    conf = float(m.group(2))
                    self.root.after(
                        0,
                        lambda side_ru=side_ru, conf=conf: self.status.set(
                            f"Авто-сторона определена: {side_ru} снизу "
                            f"(уверенность {conf:.0%}). LIVE SCREEN активен."
                        )
                    )
            except Exception:
                pass

        if "GAME OVER CONFIRMED" in text or "[screen-auto] Игра завершена:" in text:
            try:
                if self._match_started_at is not None and self._match_finished_elapsed is None:
                    self._match_finished_elapsed = max(
                        0.0, time.monotonic() - float(self._match_started_at))
                self.root.after(0, self._update_match_display)
            except Exception:
                pass

        if "[stats]" in text:
            try:
                if getattr(self.player, "_realtime_controller", None) is not None:
                    return
            except Exception:
                pass
            try:
                vals = dict(re.findall(
                    r"(ai_moves|avg_think|avg_total|p95_total|avg_input|avg_verify|avg_opponent_detect|avg_opponent_reaction)=([^\s]+)",
                    text))
                summary = (
                    f"Статистика: ходов ИИ {vals.get('ai_moves','0')} | "
                    f"ср. обдумывание {vals.get('avg_think','—')} | "
                    f"ср. полный ход {vals.get('avg_total','—')} | "
                    f"p95 {vals.get('p95_total','—')} | "
                    f"реакция vision {vals.get('avg_opponent_reaction','—')}")
                self.root.after(0, lambda summary=summary: self.stats_var.set(summary))
            except Exception as exc:
                self.log_queue.put(f"[launcher-error] stats parse failed: {type(exc).__name__}: {exc}")

    def _ensure_ollama_background(self, pull_missing=None):
        if self._ollama_setup_thread is not None and self._ollama_setup_thread.is_alive():
            self._worker_log("[ollama] проверка/загрузка уже выполняется")
            return
        model = self.ollama_model_var.get().strip() or "gemma3:12b"
        timeout = max(2.0, float(self.ollama_timeout_var.get() or 18.0))
        do_pull = (bool(self.ollama_auto_pull_var.get())
                   if pull_missing is None else bool(pull_missing))

        def set_status(text):
            try:
                def _apply():
                    self.ollama_status_var.set(text)
                    selected = self._selected_model_spec()
                    if selected and selected.get("kind") == "ollama":
                        self.status.set(text)
                self.root.after(0, _apply)
            except Exception:
                pass

        def worker():
            set_status(f"Проверяю Ollama и {model}...")
            client = OllamaChessAdviser(model=model, timeout=min(timeout, 4.0),
                                        log=self._worker_log)
            names = client.list_models()
            wanted = model.lower()
            present = any(str(n).lower() == wanted for n in names)
            if present:
                msg = f"Готово: {model} установлена и Ollama отвечает."
                set_status(msg)
                self._worker_log(f"[ollama] {msg}")
                return
            if names:
                self._worker_log(f"[ollama] модель {model} не найдена; установлены: " +
                                 ", ".join(names[:12]))
            elif client.last_error:
                self._worker_log(f"[ollama] API пока недоступен: {client.last_error}")
            if not do_pull:
                set_status(f"{model} не найдена. Нажмите «Проверить / скачать модель».")
                return
            exe = shutil.which("ollama")
            if not exe:
                set_status("Ollama CLI не найден в PATH. Установите Ollama и повторите.")
                self._worker_log("[ollama] executable 'ollama' not found in PATH")
                return
            set_status(f"Скачиваю {model} через ollama pull...")
            self._worker_log(f"[ollama] RUN: {exe} pull {model}")
            try:
                proc = subprocess.Popen(
                    [exe, "pull", model], stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", bufsize=1)
                if proc.stdout is not None:
                    for line in proc.stdout:
                        line = line.rstrip()
                        if line:
                            self._worker_log(f"[ollama-pull] {line}")
                rc = proc.wait()
                if rc == 0:
                    set_status(f"Готово: {model} скачана. Adviser доступен.")
                    self._worker_log(f"[ollama] pull complete model={model}")
                else:
                    set_status(f"Ошибка ollama pull (код {rc}). См. терминал.")
                    self._worker_log(f"[ollama] pull failed rc={rc}")
            except Exception as exc:
                set_status(f"Ошибка Ollama: {type(exc).__name__}: {exc}")
                self._worker_log(f"[ollama] setup error: {type(exc).__name__}: {exc}")

        self._ollama_setup_thread = threading.Thread(
            target=worker, daemon=True, name="ollama-chess-adviser-setup")
        self._ollama_setup_thread.start()

    def clear_terminal(self):
        self.terminal.delete("1.0", "end")

    def scroll_terminal(self):
        self.terminal.see("end")

    def _preferred_nnue_model(self):
        root_dir = Path(__file__).resolve().parent
        models_dir = root_dir / "models"
        preferred = models_dir / "v15_100m_a01.pt"
        if preferred.exists() and preferred.is_file():
            return str(preferred)
        fallback = models_dir / "v8_3m_strong.pt"
        if fallback.exists() and fallback.is_file():
            return str(fallback)
        paths = [spec.get("path") for spec in getattr(self, "_model_specs", {}).values()
                 if spec.get("kind") == "nnue" and spec.get("path")]
        return paths[0] if paths else None

    def _selected_model_spec(self):
        return getattr(self, "_model_specs", {}).get(self.model_var.get().strip())

    def open_game_review(self):
        if getattr(self, "_game_report_running", False):
            messagebox.showinfo("Разбор партии", "Разбор уже выполняется.")
            return
        executable = self._find_stockfish_exe()
        if not executable:
            messagebox.showerror("Разбор партии", "Stockfish не найден.")
            return
        root = Path(__file__).resolve().parent
        folders = (root / "data" / "game_library" / "games",
                   root / "data" / "autoplay" / "hints" / "game_library" / "games")
        candidates = [p for folder in folders if folder.is_dir() for p in folder.glob("*.json")]
        initial = max(candidates, key=lambda p: p.stat().st_mtime).parent if candidates else root
        source = filedialog.askopenfilename(
            title="Выберите запись партии", initialdir=str(initial),
            filetypes=[("Записи партий", "*.json *.pgn"), ("Все файлы", "*.*")])
        if not source:
            return
        game_source = source
        if Path(source).suffix.lower() == ".json":
            try:
                archive = json.loads(Path(source).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                archive = None
            if isinstance(archive, list):
                games = [g for g in archive if isinstance(g, dict) and g.get("moves")]
                games.sort(key=lambda g: float(g.get("started_epoch") or 0), reverse=True)
                if not games:
                    messagebox.showinfo("Разбор партии", "В архиве пока нет записей с ходами.")
                    return
                dialog = tk.Toplevel(self.root)
                dialog.title("Выберите партию")
                dialog.geometry("620x430")
                dialog.transient(self.root)
                dialog.grab_set()
                ttk.Label(dialog, text="Партии сохранены отдельно для каждого режима").pack(
                    anchor="w", padx=12, pady=(12, 6))
                listing = tk.Listbox(dialog, height=16, exportselection=False)
                listing.pack(fill="both", expand=True, padx=12)
                for game in games:
                    listing.insert(
                        "end", f"{game.get('started_local', '—')} · "
                        f"{game.get('status', '?')} · {len(game.get('moves', []))} ходов · "
                        f"{game.get('result', '*')}")
                listing.selection_set(0)
                selected = []
                actions = ttk.Frame(dialog)
                actions.pack(fill="x", padx=12, pady=12)
                def choose_game():
                    current = listing.curselection()
                    if current:
                        selected.append(games[current[0]])
                    dialog.destroy()
                ttk.Button(actions, text="Разобрать", command=choose_game).pack(side="right")
                ttk.Button(actions, text="Отмена", command=dialog.destroy).pack(
                    side="right", padx=(0, 8))
                listing.bind("<Double-Button-1>", lambda _event: choose_game())
                self.root.wait_window(dialog)
                if not selected:
                    return
                game_source = selected[0]
        destination = filedialog.asksaveasfilename(
            title="Сохранить разбор", initialfile=Path(source).stem + "_review.html",
            defaultextension=".html", filetypes=[("HTML", "*.html")])
        if not destination:
            return
        self._game_report_running = True
        self._review_status.set("Разбор партии · запуск")

        def run():
            try:
                from analysis.game_report import analyse_game
                def progress(current, total):
                    self.root.after(0, self._review_status.set, f"Разбор · {current}/{total}")
                output = analyse_game(game_source, executable, destination, progress)
                self.root.after(0, self._game_report_done, str(output), None)
            except Exception as exc:
                self.root.after(0, self._game_report_done, None, str(exc))

        threading.Thread(target=run, name="game-report", daemon=True).start()

    def _game_report_done(self, output, error):
        self._game_report_running = False
        self._review_status.set("Разбор завершён" if output else "Разбор не завершён")
        if error:
            messagebox.showerror("Разбор партии", error)
        elif output:
            import webbrowser
            webbrowser.open(Path(output).resolve().as_uri())

    def _find_stockfish_exe(self):
        configured = os.environ.get("CHESS_STOCKFISH_PATH", "").strip()
        if configured and Path(configured).expanduser().is_file():
            return str(Path(configured).expanduser().resolve())
        found = shutil.which("stockfish")
        if found:
            return found
        root_dir = Path(__file__).resolve().parent
        candidates = []
        for base in (root_dir / "stockfish", root_dir):
            if not base.exists():
                continue
            try:
                candidates.extend(p for p in base.rglob("stockfish*.exe") if p.is_file())
            except OSError:
                pass
        if not candidates:
            return None
        def rank(path):
            n = path.name.lower()
            if "avx2" in n:
                pref = 0
            elif "vnni" in n or "bmi2" in n:
                pref = 1
            elif "universal" in n:
                pref = 2
            else:
                pref = 3
            return (pref, len(str(path)), str(path).lower())
        return str(sorted(candidates, key=rank)[0])

    def refresh_models(self):
        root_dir = Path(__file__).resolve().parent
        models_dir = root_dir / "models"
        stockfish_only = os.environ.get("CHESSNNUE_SAFE_STOCKFISH_ONLY") == "1"
        nnue_models = []
        if models_dir.exists() and not stockfish_only:
            for path in sorted(models_dir.rglob("*.pt"),
                               key=lambda p: (str(p.parent.relative_to(models_dir)).lower(),
                                              p.name.lower())):
                try:
                    if not path.is_file() or path.stat().st_size <= 0:
                        continue
                except OSError:
                    continue
                rel = path.relative_to(models_dir)
                label = f"ChessNNUE — {rel.as_posix()}"
                nnue_models.append((label, str(path)))

        previous = self.model_var.get().strip()
        specs = {}
        labels = []

        for label, path in nnue_models:
            specs[label] = {"kind": "nnue", "path": path, "ollama_model": None}
            labels.append(label)

        stockfish_path = self._find_stockfish_exe()
        sf_label = None
        if stockfish_path:
            sf_label = "Stockfish 19 — LIVE SCREEN (экран → Stockfish)"
            specs[sf_label] = {
                "kind": "stockfish",
                "path": stockfish_path,
                "ollama_model": None,
            }
            labels.insert(0, sf_label)

        if not stockfish_only:
            for label, model_name in self.OLLAMA_MODEL_CHOICES.items():
                specs[label] = {"kind": "ollama", "path": None, "ollama_model": model_name}
                labels.append(label)

        self._model_specs = specs
        self._model_paths = {label: spec["path"] for label, spec in specs.items()
                             if spec.get("kind") == "nnue"}
        self.model_box["values"] = labels

        preferred_path = None
        preferred_label = None
        preferred = models_dir / "v15_100m_a01.pt"
        if not preferred.exists():
            preferred = models_dir / "v8_3m_strong.pt"
        if preferred.exists():
            preferred_path = str(preferred)
            try:
                preferred_label = f"ChessNNUE — {preferred.relative_to(models_dir).as_posix()}"
            except ValueError:
                preferred_label = None
        if preferred_path is None and nnue_models:
            preferred_label, preferred_path = nnue_models[0]
        self._base_nnue_path = preferred_path

        if previous in specs:
            self.model_var.set(previous)
        elif sf_label and sf_label in specs:
            self.model_var.set(sf_label)
        elif preferred_label in specs:
            self.model_var.set(preferred_label)
        elif labels:
            self.model_var.set(labels[0])
        else:
            self.model_var.set("")

        spec = self._selected_model_spec()
        if spec and spec.get("kind") == "ollama":
            self.ollama_model_var.set(spec["ollama_model"])
            self.ollama_mode_var.set("always")
        else:
            self.ollama_mode_var.set("off")

        sf_count = 1 if stockfish_path else 0
        if stockfish_only and stockfish_path:
            self.status.set(
                "PyTorch отключён текущим безопасным режимом запуска. "
                "Доступен Stockfish.")
        elif not nnue_models and not stockfish_path:
            self.status.set(
                "Не найдены ни .pt модели, ни Stockfish.exe. Проверьте models/ и stockfish/.")
        else:
            self.status.set(
                f"Доступно: {len(nnue_models)} NNUE + {sf_count} Stockfish + "
                f"{len(self.OLLAMA_MODEL_CHOICES)} Ollama. Stockfish LIVE SCREEN читает "
                "позицию заново с экрана перед каждым поиском.")

    def _on_model_selected(self, _event=None):
        spec = self._selected_model_spec()
        if not spec:
            return

        if spec.get("kind") == "stockfish":
            self.ollama_mode_var.set("off")
            sf_path = spec.get("path")
            if self.running:
                self.status.set(
                    "Stockfish LIVE SCREEN выбран. Для смены типа движка остановите текущую "
                    "сессию и запустите её снова.")
            else:
                self.status.set(
                    f"Выбран Stockfish REALTIME / FAST: легальная история + свежие ROI-кадры, "
                    f"цель полного цикла 900 мс. Файл: {Path(sf_path).name if sf_path else 'не найден'}")
            return

        if spec.get("kind") == "ollama":
            model = spec.get("ollama_model") or "gemma3:12b"
            self.ollama_model_var.set(model)
            self.ollama_mode_var.set("always")
            self.status.set(
                f"Выбрана {model}. При запуске она будет использовать встроенный "
                "шахматный prompt; NNUE останется внутренним legal/search слоем.")

            if self.running and self.player is not None:
                try:
                    base = self._base_nnue_path or self._preferred_nnue_model()
                    if base and Path(base).exists():
                        self.player.request_model_switch(base)
                    self.player.ollama_model = model
                    self.player.ollama_mode = "always"
                    self.player._ollama_adviser = OllamaChessAdviser(
                        model=model,
                        timeout=max(2.0, float(self.ollama_timeout_var.get() or 18.0)),
                        log=self._worker_log,
                    )
                    self._worker_log(
                        f"[model] unified live switch -> Ollama {model}; "
                        f"NNUE base={base}")
                    self._ensure_ollama_background(
                        pull_missing=bool(self.ollama_auto_pull_var.get()))
                except Exception as exc:
                    self._worker_log(
                        f"[model] Ollama live switch error: {type(exc).__name__}: {exc}")
            return

        self.ollama_mode_var.set("off")
        model_path = spec.get("path")
        if self.running and self.player is not None and model_path:
            try:
                self.player.ollama_mode = "off"
                self.player._ollama_adviser = None
                ok = bool(self.player.request_model_switch(model_path))
            except Exception as exc:
                ok = False
                self._worker_log(
                    f"[model] live switch request error: {type(exc).__name__}: {exc}")
            if ok:
                self.status.set(
                    "NNUE переключается без сброса партии; Ollama отключена. "
                    "Текущая FEN/позиция сохранена.")
        else:
            self.status.set("Выбрана обычная NNUE-модель; Ollama для этой сессии отключена.")


    def _recommended_movetime(self, depth):
        depth = min(50, max(1, int(depth)))
        return max(300, depth * 250)

    def _on_depth_changed(self, *_):
        try:
            if self.analysis_mode_var.get() != "fixed":
                return
            depth = min(50, max(1, int(self.depth_var.get())))
            target = self._recommended_movetime(depth)
            if int(self.movetime_var.get()) < target:
                self.movetime_var.set(target)
        except Exception:
            pass

    def _normalize_analysis_mode(self, mode):
        """Миграция: auto_depth_fast/micro больше нет — единый auto_depth."""
        mode = str(mode or "adaptive").strip().lower()
        if mode in ("auto_depth_fast", "auto_depth_micro"):
            mode = "auto_depth"
        if mode not in ("adaptive", "auto_depth", "smart", "fixed"):
            mode = "adaptive"
        return mode

    def _on_manual_budget_changed(self, *_):
        try:
            self._schedule_settings_save()
        except Exception:
            pass
        self._on_analysis_mode_changed()

    def _on_analysis_mode_changed(self, *_):
        try:
            mode = self.analysis_mode_var.get()
            mode = self._normalize_analysis_mode(mode)
            adaptive = mode in ("adaptive", "auto_depth", "smart")
            self.unlimited_analysis_var.set(mode != "fixed")
            if adaptive:
                self.total_limit_var.set(0)
            # Диапазон авто-глубины: поля активны только в auto_depth
            # (в smart движок выбирает сам).
            depth_state = ("normal" if mode == "auto_depth" else "disabled")
            if hasattr(self, "depth_lo_box"):
                self.depth_lo_box.configure(state=depth_state)
            if hasattr(self, "depth_hi_box"):
                self.depth_hi_box.configure(state=depth_state)
            # Ручной бюджет: флажок активен только в auto_depth; значение
            # редактируемо в fixed всегда и в auto_depth при флажке.
            chk_state = ("normal" if mode == "auto_depth" else "disabled")
            if hasattr(self, "manual_budget_chk"):
                self.manual_budget_chk.configure(state=chk_state)
            manual_budget = bool(self.manual_budget_var.get())
            movetime_state = ("normal" if mode == "fixed"
                              or (mode == "auto_depth" and manual_budget)
                              else "disabled")
            if hasattr(self, "movetime_box"):
                self.movetime_box.configure(state=movetime_state)
            if hasattr(self, "total_limit_box"):
                self.total_limit_box.configure(
                    state="normal" if mode == "fixed" else "disabled")
            if mode == "auto_depth":
                lo = self.depth_lo_var.get()
                hi = self.depth_hi_var.get()
                self.status.set(
                    f"Авто-глубина {lo}–{hi} · "
                    + (f"бюджет {self.movetime_var.get()} мс"
                       if manual_budget else "автоматический бюджет"))
            elif mode == "smart":
                self.status.set("Умный режим · глубина и время выбираются автоматически")
            elif adaptive:
                self.status.set("Адаптивный режим.")
            else:
                self.status.set("Фиксированный режим.")
        except Exception:
            pass

    def _on_unlimited_changed(self):
        self.analysis_mode_var.set(
            "adaptive" if bool(self.unlimited_analysis_var.get()) else "fixed")
        self._on_analysis_mode_changed()

    def _analysis_mode_label(self, analysis_mode):
        analysis_mode = self._normalize_analysis_mode(analysis_mode)
        return {"adaptive": "AUTO-CONVERGENCE",
                "auto_depth": "AUTO-DEPTH",
                "smart": "SMART",
                }.get(analysis_mode, f"{self.movetime_var.get()} ms")

    def _numeric_args(self):
        depth = min(50, max(1, int(self.depth_var.get())))
        if int(self.depth_var.get()) != depth:
            self.depth_var.set(depth)
        analysis_mode = self._normalize_analysis_mode(
            self.analysis_mode_var.get())
        self.analysis_mode_var.set(analysis_mode)
        unlimited_analysis = analysis_mode in ("adaptive", "auto_depth", "smart")
        if analysis_mode == "fixed":
            movetime = max(self._recommended_movetime(depth), int(self.movetime_var.get()))
            if int(self.movetime_var.get()) != movetime:
                self.movetime_var.set(movetime)
        else:
            movetime = max(300, int(self.movetime_var.get()))
        # Ручной диапазон авто-глубины (от–до), только в auto_depth.
        depth_lo, depth_hi, manual_budget = self._manual_depth_range()
        if analysis_mode == "auto_depth":
            # Потолок синхронизируется с «до» диапазона.
            if depth != min(depth, depth_hi):
                depth = depth_hi
                self.depth_var.set(depth)
        scan = max(0.001, float(self.scan_var.get()))
        delay = max(0.0, float(self.delay_var.get()))
        self.unlimited_analysis_var.set(unlimited_analysis)
        total_limit = 0 if unlimited_analysis else max(0, int(self.total_limit_var.get()))
        if analysis_mode == "fixed" and 0 < total_limit < movetime + 450:
            total_limit = movetime + 450
            self.total_limit_var.set(total_limit)
        return (depth, movetime, scan, delay, total_limit,
                unlimited_analysis, analysis_mode,
                depth_lo, depth_hi, manual_budget)

    def _manual_depth_range(self):
        lo = min(50, max(1, int(self.depth_lo_var.get())))
        hi = min(50, max(1, int(self.depth_hi_var.get())))
        if lo > hi:
            lo, hi = hi, lo
        if lo == hi:
            hi = min(50, lo + 1)
        if int(self.depth_lo_var.get()) != lo:
            self.depth_lo_var.set(lo)
        if int(self.depth_hi_var.get()) != hi:
            self.depth_hi_var.set(hi)
        manual_budget = bool(self.manual_budget_var.get())
        return lo, hi, manual_budget

    def _on_auto_replay_changed(self):
        enabled = bool(self.auto_replay_var.get())
        try:
            if getattr(self, "_run_mode", "") == "HINT_ONLY":
                enabled = False
        except Exception:
            pass
        player = self.player
        if player is not None:
            try:
                player.set_auto_new_game_enabled(enabled)
            except Exception as exc:
                self._worker_log(
                    f"[launcher-error] auto repeat toggle failed: "
                    f"{type(exc).__name__}: {exc}"
                )
        state = "ВКЛ" if enabled else "ВЫКЛ"
        self.status.set(
            f"Автоповтор партий: {state}. "
            + (
                "После окончания будет автоматически нажата новая партия."
                if enabled
                else "После окончания новая партия нажиматься не будет."
            )
        )

    def _realtime_status_suffix(self):
        """Суффикс статуса из активного realtime-профиля (Гц и бюджет)."""
        try:
            _prof = PROFILES.get(self.realtime_profile_var.get())
            if _prof is None:
                _prof = PROFILES.get("165 Hz Ultra")
            _hz = int(getattr(_prof, "target_capture_hz", 165) or 165)
            _budget = int(getattr(_prof, "target_end_to_end_ms", 900) or 900)
        except Exception:
            _hz, _budget = 165, 900
        try:
            _am = str(self.analysis_mode_var.get() or "")
            if _am == "auto_depth":
                if bool(self.manual_budget_var.get()):
                    _budget_note = ("бюджет поиска — «свой бюджет», часы "
                                    "и RT-профиль его не режут")
                else:
                    _budget_note = ("бюджет поиска — по уровню глубины "
                                    "(от–до), часы его не режут")
                return (f"ROI до {_hz} Гц; авто-глубина: {_budget_note}; "
                        f"подтверждение свежими кадрами. ")
            if _am == "smart":
                return (f"ROI до {_hz} Гц; умный режим: глубина и бюджет "
                        f"согласованы сами, потолок 3 с (тратится по "
                        f"тактике), часы не режут. ")
        except Exception:
            pass
        return (f"ROI до {_hz} Гц; общий бюджет {_budget} мс; "
                f"подтверждение свежими кадрами. ")

    def start(self, hint_mode=False):
        if self.running:
            return
        os.environ["CHESS_NATIVE_ADAPTER"] = "0"


        global ScreenAutoPlayer, install_hotkey, OllamaChessAdviser
        try:
            import importlib as _il
            import screen_autoplay as _sa
            _sa = _il.reload(_sa)
            ScreenAutoPlayer = _sa.ScreenAutoPlayer
            try:
                install_hotkey = _sa.install_hotkey
            except Exception:
                pass
            try:
                OllamaChessAdviser = _sa.OllamaChessAdviser
            except Exception:
                pass
            try:
                import hashlib as _hl
                _md5 = _hl.md5(
                    Path(_sa.__file__).read_bytes()).hexdigest()[:10]
            except Exception:
                _md5 = "unknown"
            self._worker_log(
                f"[launcher] engine reloaded from {_sa.__file__} "
                f"build={_md5}")
        except Exception as _rexc:
            self._worker_log(
                f"[launcher] engine reload failed "
                f"(running possibly stale code): {_rexc}")
        label = self.model_var.get().strip()
        spec = self._selected_model_spec()
        if not spec:
            messagebox.showerror("Модель не выбрана", "Выберите модель в общем списке.")
            return

        selected_kind = spec.get("kind")
        selected_ollama = spec.get("ollama_model") if selected_kind == "ollama" else None
        stockfish_path = spec.get("path") if selected_kind == "stockfish" else None
        if selected_kind == "nnue":
            model_path = spec.get("path")
            self.ollama_mode_var.set("off")
        elif selected_kind == "stockfish":
            model_path = self._base_nnue_path or self._preferred_nnue_model()
            self.ollama_mode_var.set("off")
            if not stockfish_path or not Path(stockfish_path).exists():
                messagebox.showerror(
                    "Stockfish не найден",
                    "Не найден stockfish*.exe в папке stockfish/. Распакуйте Stockfish 19 "
                    "в папку проекта или нажмите «Обновить» после добавления файла.")
                return
        else:
            model_path = self._base_nnue_path or self._preferred_nnue_model()
            self.ollama_model_var.set(selected_ollama or "gemma3:12b")
            self.ollama_mode_var.set("always")

        if selected_kind != "stockfish" and (not model_path or not Path(model_path).exists()):
            messagebox.showerror(
                "Базовая NNUE не найдена",
                "Для NNUE/Ollama режима нужна хотя бы одна .pt модель в папке models/." )
            return

        try:
            self._worker_log("[launcher] realtime profiles "
                             f"profiles={sorted(_sa.PROFILES)}")
        except Exception as _rexc:
            self._worker_log(
                f"[launcher] realtime profiles unavailable: {_rexc}")
        try:
            if not hint_mode:
                self.always_on_top_var.set(True)
            self._pin_before_start = bool(self.always_on_top_var.get())
        except Exception:
            self._pin_before_start = None
        try:
            if hint_mode:
                self._apply_window_pin()
        except Exception:
            pass
        self._worker_log(
            "[launcher] hint mode: topmost preference is preserved; the control window is moved clear of the board after detection."
            if hint_mode else
            "[launcher] AUTO_PLAY launcher stays where the user left it (no auto-move); only topmost pin is applied.")

        try:
            (depth, movetime, scan, delay, total_limit, unlimited_analysis,
             analysis_mode, depth_lo, depth_hi, manual_budget
             ) = self._numeric_args()
        except (TypeError, ValueError):
            messagebox.showerror("Некорректные настройки", "Проверьте глубину, время и интервалы.")
            return

        kwargs = dict(
            model_path=model_path,
            side=self.side_var.get(),
            click_mode=self.click_mode_var.get(),
            depth=depth,
            movetime=movetime,
            scan_interval=scan,
            move_delay=delay,
            total_move_limit_ms=total_limit,
            unlimited_analysis=unlimited_analysis,
            analysis_mode=analysis_mode,
            depth_lo=depth_lo,
            depth_hi=depth_hi,
            manual_budget=manual_budget,
            ollama_model=(selected_ollama or self.ollama_model_var.get().strip() or "gemma3:12b"),
            ollama_mode=("always" if selected_kind == "ollama" else "off"),
            ollama_timeout=max(2.0, float(self.ollama_timeout_var.get() or 18.0)),
            ollama_weight=min(0.60, max(0.0, float(self.ollama_weight_var.get() or 0.20))),
            engine_mode=("stockfish" if selected_kind == "stockfish" else "native"),
            autoplay_profile="realtime",
            realtime_profile=self.realtime_profile_var.get(),
            stockfish_path=stockfish_path,
            stockfish_threads=max(1, min(4, (os.cpu_count() or 4) // 2)),
            stockfish_hash_mb=128,
            hint_mode=bool(hint_mode),
            blitz3=bool(hint_mode),
            think_max_s=(2.5 if hint_mode else 3.0),
            screen_fresh_each_turn=True,
            strict_live_screen=True,
            auto_new_game=bool(self.auto_replay_var.get()),
            human_clicks=os.environ.get("CHESS_HUMAN_CLICKS", "0") != "0",
            think_spread=os.environ.get("CHESS_THINK_SPREAD", "0") != "0",
            turbo=os.environ.get("CHESS_TURBO", "0") == "1",
            performance=bool(self.performance_var.get()),
            vision_backend=(
                os.environ.get("CHESS_VISION_BACKEND", "hybrid").strip().lower()
                if selected_kind == "stockfish" else "builtin"
            ),
            chess_vision_url=os.environ.get(
                "CHESS_VISION_URL", "ws://127.0.0.1:9001"),
            chess_vision_key=os.environ.get(
                "CHESS_VISION_KEY", "chess_secret_2024"),
            log=self._worker_log,
            control_hwnd=self._tk_handle(),
            control_window_topmost=bool(self.always_on_top_var.get()),
        )

        if not hint_mode:
            try:
                self._keep_launcher_visible_for_autoplay()
            except Exception as exc:
                try:
                    if self._pin_before_start is not None:
                        self.always_on_top_var.set(bool(self._pin_before_start))
                    self.show_window()
                    self._apply_window_pin()
                except Exception:
                    pass
                self._pin_before_start = None
                messagebox.showerror(
                    "Auto Play", f"Не удалось освободить доску для кликов: {exc}")
                return


        try:
            self.player = ScreenAutoPlayer(**kwargs)
            self._attach_hint_geometry_cache(self.player)
            debug_window = getattr(self, "_vision_debug_window", None)
            try:
                self.player._vision_debug_enabled = bool(
                    debug_window is not None and debug_window.winfo_exists())
            except Exception:
                self.player._vision_debug_enabled = False
        except Exception as exc:
            import traceback as _tb
            self._worker_log(f"[launcher-error] player init failed: {type(exc).__name__}: {exc}")
            self._worker_log("".join(_tb.format_exception(type(exc), exc, exc.__traceback__))[-6000:])
            try:
                if self._pin_before_start is not None:
                    self.always_on_top_var.set(bool(self._pin_before_start))
                self._pin_before_start = None
                self.show_window()
                self._apply_window_pin()
            except Exception:
                pass
            messagebox.showerror("Не удалось запустить", str(exc))
            self.player = None
            return


        try:
            manager = getattr(self.player, "_control_window", None)
            if manager is not None and hasattr(manager, "set_tk_pinner"):
                manager.set_tk_pinner(self._tk_pin_event)
        except Exception:
            pass

        if selected_kind == "ollama":
            self._ensure_ollama_background(
                pull_missing=bool(self.ollama_auto_pull_var.get()))

        try:
            import time as _time
            _logdir = Path(__file__).resolve().parent / "logs" / "autoplay"
            _logdir.mkdir(parents=True, exist_ok=True)
            self._session_log_path = _logdir / f"{_time.strftime('%Y%m%d_%H%M%S')}_launcher.log"
            self._session_log_fh = open(self._session_log_path, "a", encoding="utf-8")
            self.player._file_log = self._session_log_fh
            self._worker_log(f"[launcher] session_log={self._session_log_path}")
            self._worker_log(
                f"[launcher] unified_selection={label!r} kind={selected_kind} "
                f"base_nnue={model_path} side={self.side_var.get()} "
                f"click_mode={self.click_mode_var.get()} "
                f"depth={depth} movetime_ms={movetime} "
                f"analysis_mode={analysis_mode} "
                f"auto_range={depth_lo}-{depth_hi} manual_budget={manual_budget} "
                f"user_movetime_used={manual_budget or analysis_mode == 'fixed'} "
                f"unlimited_analysis={unlimited_analysis} total_limit_ms={total_limit} "
                f"scan_s={scan} delay_s={delay} "
                f"engine_mode={'stockfish' if selected_kind == 'stockfish' else 'native'} "
                f"stockfish={stockfish_path if selected_kind == 'stockfish' else None} "
                f"live_screen_required={selected_kind == 'stockfish'} "
                f"vision_backend={os.environ.get('CHESS_VISION_BACKEND', 'hybrid') if selected_kind == 'stockfish' else 'builtin'} "
                f"vision_ws={os.environ.get('CHESS_VISION_URL', 'ws://127.0.0.1:9001') if selected_kind == 'stockfish' else None} "
                f"ollama_model={selected_ollama if selected_kind == 'ollama' else None} "
                f"ollama_mode={'always' if selected_kind == 'ollama' else 'off'} "
                f"ollama_timeout={self.ollama_timeout_var.get()} "
                f"ollama_weight={self.ollama_weight_var.get()}")
        except Exception as _log_exc:
            self._session_log_fh = None
            self._worker_log(f"[resume] session log unavailable: {_log_exc}")

        if selected_kind == "stockfish" and kwargs["vision_backend"] in ("hybrid", "external"):
            try:
                def prepare_vision():
                    _vok, _vdetail = self._ensure_vision_server()
                    self._worker_log(f"[launcher] vision WS background start: ok={_vok} {_vdetail}")
                threading.Thread(target=prepare_vision, daemon=True,
                                 name="vision-bootstrap").start()
            except Exception as _vexc:
                self._worker_log(
                    f"[launcher] vision WS auto-start failed: {_vexc}")

        self.running = True
        self._match_started_at = time.monotonic()
        self._match_finished_elapsed = None
        self._match_fullmove = 1
        self._match_turn = "white"
        self._match_last_move = None
        self._update_match_display()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.manual_win_btn.config(state="normal")
        if selected_kind == "stockfish":
            _side_msg = (
                "Сторона AUTO. "
                if self.side_var.get() == "auto" else
                f"Сторона: {'белые' if self.side_var.get() == 'white' else 'чёрные'}. "
            )
            self.status.set(
                "Запущен Stockfish REALTIME / FAST. " + _side_msg +
                self._realtime_status_suffix() + "F8 — стоп.")
        elif selected_kind == "ollama":
            self.status.set(
                f"Запущено с {selected_ollama}: встроенный chess prompt активен, "
                "NNUE работает внутри как legal/search слой. F8 — стоп.")
        else:
            self.status.set(
                "Запущено с NNUE. Ollama отключена. Автодетект доски активен. F8 — стоп.")
        if hint_mode:
            self.status.set(
                "💡 Режим подсказок (блиц-профиль): мышь НЕ трогаем, лучший ход "
                "рисуем зелёной стрелкой, прогноз ответа соперника — синей. "
                "Ходите сами. F8 — стоп.")
        try:
            self._run_mode = "HINT_ONLY" if bool(hint_mode) else "AUTO_PLAY"
            self._worker_log(f"[launcher] game mode: {self._run_mode}")
        except Exception:
            pass


        try:
            _mode_tag = "HINT_ONLY" if bool(hint_mode) else "AUTO_PLAY"
            try:
                _cur_status = str(self.status.get() or "")
            except Exception:
                _cur_status = ""
            if _mode_tag not in _cur_status:
                try:
                    self.status.set("[" + _mode_tag + "] " + _cur_status)
                except Exception:
                    pass
        except Exception:
            pass

        def _hotkey_stop(reason="F8"):
            player = self.player
            if player is None:
                return
            try:
                player.request_stop(reason)
            except Exception:
                pass
            self._worker_log(f"[hotkey] {reason} -> graceful stop requested")
            try:
                self.root.after(0, lambda: self.status.set(
                    "F8: останавливаю Screen Auto Play..."))
            except Exception:
                pass

        self.hotkey_worker = threading.Thread(
            target=install_hotkey,
            args=(self.player.stop_event, _hotkey_stop, None),
            daemon=True, name="screen-autoplay-hotkey")
        self.hotkey_worker.start()

        try:
            self.root.bind_all("<F8>",
                               lambda event: (_hotkey_stop("F8") or "break"),
                               add="+")
        except Exception:
            pass

        self.worker = threading.Thread(target=self._run_worker, daemon=True)
        self.worker.start()

    def _run_worker(self):
        try:
            rc = self.player.run() if self.player is not None else 1
        except BaseException as exc:
            import traceback as _tb
            self._worker_log(f"[screen-auto] Критическая ошибка рабочего потока: {type(exc).__name__}: {exc}")
            self._worker_log("".join(_tb.format_exception(type(exc), exc, exc.__traceback__))[-6000:])
            rc = 2
            self.root.after(0, lambda exc=exc: self.status.set(f"Ошибка Screen Auto Play: {type(exc).__name__}: {exc}"))
        self.root.after(0, lambda rc=rc: self._worker_finished(rc))

    def _worker_finished(self, rc):
        self.running = False
        self.start_btn.config(state="normal")
        self.manual_win_btn.config(state="disabled")
        try:
            if self._session_log_fh is not None:
                self._session_log_fh.flush()
                self._session_log_fh.close()
        except Exception:
            pass
        self._session_log_fh = None
        log_path = self._session_log_path
        self._session_log_path = None
        self.player = None
        if self._match_started_at is not None and self._match_finished_elapsed is None:
            self._match_finished_elapsed = max(
                0.0, time.monotonic() - float(self._match_started_at))
        self._update_match_display()
        try:
            if self._pin_before_start is not None:
                self.always_on_top_var.set(bool(self._pin_before_start))
        except Exception:
            pass
        self._pin_before_start = None
        self.show_window()
        self._apply_window_pin()
        if rc == 0:
            status = "Screen Auto Play остановлен (F8/Стоп, конец партии или безопасное завершение)."
        else:
            status = f"Screen Auto Play завершён с кодом {rc}. Проверьте терминал."
        if self._hint_engine_alive():
            status += " Независимые подсказки продолжают работать."
        self.status.set(status)
        if log_path is not None:
            self._append_terminal(f"[launcher] session finished rc={rc} log={log_path}")
        self._sync_hint_controls()
        if rc != 0 and not self._hint_engine_alive():
            run_mode = str(getattr(self, "_run_mode", "AUTO_PLAY") or "AUTO_PLAY")
            self._worker_log(
                f"[launcher] {run_mode} exited with rc={rc}; "
                "no other mode was started automatically")

    def refresh_player_style(self):
        try:
            from analysis.player_style import analyze_player_style
            directory = Path(__file__).resolve().parent / "data" / "game_library" / "games"
            profile = analyze_player_style(directory)
            self._player_style_title.set("Ваш стиль: " + profile["title"])
            self._player_style_evidence.set(profile["evidence"])
            self._player_style_share = profile["share"]
        except Exception as exc:
            self._player_style_title.set("Стиль пока не определён")
            self._player_style_evidence.set(f"Не удалось прочитать архив партий: {type(exc).__name__}")
            self._player_style_share = ""

    def copy_player_style(self):
        text = str(getattr(self, "_player_style_share", "") or "")
        if not text:
            self.refresh_player_style()
            text = str(getattr(self, "_player_style_share", "") or "")
        if not text:
            self.status.set("Профиль стиля пока нельзя скопировать: недостаточно данных.")
            return
        try:
            copy_text(self.root, text)
            self.status.set("Профиль стиля скопирован — можно прислать его для разбора.")
        except Exception as exc:
            self.status.set(f"Не удалось скопировать профиль стиля: {type(exc).__name__}")

    def toggle_move_review(self):
        from analysis.move_reviewer import MoveReviewer

        if self._review_session is not None:
            self._stop_move_review()
            return
        configured = os.environ.get("CHESS_STOCKFISH_PATH", "").strip()
        stockfish = (configured or shutil.which("stockfish") or self._find_stockfish_exe())
        if not stockfish or not Path(stockfish).is_file():
            self._review_status.set("Укажите Stockfish через CHESS_STOCKFISH_PATH")
            return
        review_dir = ScreenAutoPlayer._resolve_runtime_data_dir(
            Path(__file__).resolve().parent, hint_mode=False)
        review_path = review_dir / f"review_{os.getpid()}_{time.time_ns()}.json"
        try:
            reviewer = MoveReviewer(stockfish, overlay_path=review_path)
        except (OSError, sqlite3.Error) as exc:
            self._review_status.set(f"Не удалось открыть журнал судьи: {exc}")
            return
        self._review_overlay_proc = None
        try:
            env = dict(os.environ, CHESS_REVIEW_FILE=str(review_path),
                       CHESS_OVERLAY_PARENT_PID=str(os.getpid()))
            overlay = Path(__file__).resolve().parent / "gui" / "hint_overlay.py"
            self._review_overlay_proc = subprocess.Popen(
                [sys.executable, str(overlay), "--review"], env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self._worker_log(f"[move-review] overlay unavailable: {exc}")
        self._review_session = reviewer
        self._review_done = False
        stop = self._review_stop = threading.Event()
        side = str(self.side_var.get() or "auto")
        self._review_latest.set("— / 10")
        self._review_detail.set("")
        self._review_line.set("")
        self._review_items.clear()
        self._review_history.delete(0, "end")
        self._review_status.set("Ищу доску…")
        self._review_button.configure(text="Остановить судью")
        self._sync_hint_controls()

        def track_board():
            last_status = None
            player = None

            def review_log(message):
                nonlocal last_status
                status = None
                if message.endswith("[move-review] syncing live position"):
                    status = "Доска найдена · распознаю текущую позицию…"
                elif message.endswith("[move-review] board ready") or (
                        "[screen] Окно с доской активно" in message):
                    color = {"white": "белые", "black": "чёрные"}.get(player.side, "обе стороны")
                    status = f"Жду ваш ход · {color}"
                elif "[screen] Пауза:" in message:
                    status = "Пауза · вернитесь к окну с доской"
                elif "[move-review] queued confirmed move=" in message:
                    status = "Судья оценивает подтверждённый ход…"
                elif "[move-review] confirmed move ignored by side filter" in message:
                    status = "Ход подтверждён, но не входит в выбранную сторону судьи"
                elif "[screen-first] REJECT" in message:
                    status = "Сверяю позицию · ожидаю подтверждения доски"
                elif "[board] detected" in message:
                    status = "Доска найдена · синхронизация…"
                if status is not None and status != last_status:
                    last_status = status
                    reviewer.results.put(status)
                    try:
                        board_box = (player._input_board_box()
                                     if player is not None else None)
                        reviewer.publish_status(
                            status, board_box=board_box,
                            flipped=bool(player.flipped) if player is not None else False,
                            board_hwnd=getattr(player, "_detected_board_hwnd", None)
                            if player is not None else None)
                    except Exception as exc:
                        self._worker_log(
                            f"[move-review] overlay status update failed: "
                            f"{type(exc).__name__}: {exc}")
                    self._worker_log(f"[move-review] {status}")
            try:
                player = ScreenAutoPlayer(
                    side=side, engine_mode="stockfish", stockfish_path=stockfish,
                    auto_new_game=False, idle_mouse=False, ollama_mode="off",
                    control_window_topmost=False, move_review=reviewer, log=review_log)
                self._review_player = player
                if stop.is_set():
                    player.stop_event.set()
                result = player.run()
                if result:
                    reviewer.results.put("Наблюдение остановилось. Проверьте видимость доски.")
            except Exception as exc:
                reviewer.results.put(f"Наблюдение · {exc}")
            finally:
                self._review_player = None
                try:
                    reviewer.publish_board_hidden()
                except Exception:
                    pass
                reviewer.finish()

        self._review_thread = threading.Thread(
            target=track_board, daemon=True, name="move-review-screen")
        self._review_thread.start()
        self._review_poll_id = self.root.after(100, self._poll_move_review)

    def _stop_review_overlay(self):
        proc = getattr(self, "_review_overlay_proc", None)
        self._review_overlay_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            except OSError:
                pass

    def _stop_move_review(self):
        if getattr(self, "_review_session", None) is None:
            self._stop_review_overlay()
            return
        self._review_stop.set()
        player = self._review_player
        if player is not None:
            player.stop_event.set()
        try:
            if not self._review_session.close():
                self._worker_log("[move-review] shutdown timed out; journal retained")
        except Exception as exc:
            self._worker_log(f"[move-review] shutdown failed: {exc}")
        finally:
            self._stop_review_overlay()
        self._review_button.configure(text="Останавливаю…", state="disabled")

    def _poll_move_review(self):
        self._review_poll_id = None
        if getattr(self, "_closing", False):
            return
        reviewer = self._review_session
        if reviewer is None:
            return
        while True:
            try:
                item = reviewer.results.get_nowait()
            except queue.Empty:
                break
            if item is None:
                self._review_done = True
            elif isinstance(item, str):
                self._review_status.set(item)
                if any(token in item.lower() for token in (
                        "stockfish ·", "не удалось", "ошибка", "не заверш",
                        "не обновлено", "наблюдение остановилось")):
                    self._worker_log(f"[move-review] {item}")
                if item.startswith("Отчёт судьи сохранён:"):
                    report = Path(item.partition(":")[2].strip())
                    if report.is_file():
                        self._review_last_report = report
                        self._review_report_button.configure(state="normal")
            elif not self._review_stop.is_set():
                rating = f"{item.rating}/10 · {item.category}"
                self._worker_log(f"[move-review] {item.move} · {rating} · {item.detail}"
                                 + (f" · {item.better_line}" if item.better_line else ""))
                self._review_items.insert(0, item)
                self._review_history.insert(0, f"{item.move}    {rating}")
                self._review_history.selection_clear(0, "end")
                self._review_history.selection_set(0)
                self._review_history.see(0)
                self._show_review_selection()
                if self._review_status.get().startswith(("Stockfish", "Считаю")):
                    self._review_status.set("Ход оценён · жду следующий")
        if self._review_done or self._review_stop.is_set():
            if self._review_thread.is_alive():
                if self._review_player is not None:
                    self._review_player.stop_event.set()
            else:
                if self._review_stop.is_set():
                    self._review_status.set("Судья остановлен")
                elif not self._review_status.get().startswith(("Stockfish", "Наблюдение")):
                    self._review_status.set("Наблюдение завершено")
                reviewer.close()
                self._stop_review_overlay()
                self._review_session = None
                self.refresh_player_style()
                self._review_button.configure(text="Запустить судью", state="normal")
                self._sync_hint_controls()
                return
        self._review_poll_id = self.root.after(100, self._poll_move_review)

    def _open_live_review_report(self):
        report = getattr(self, "_review_last_report", None)
        if report is None or not Path(report).is_file():
            self._review_status.set("HTML-разбор ещё не создан")
            self._review_report_button.configure(state="disabled")
            return
        import webbrowser
        webbrowser.open(Path(report).resolve().as_uri())

    def _show_review_selection(self, _event=None):
        selection = self._review_history.curselection()
        if selection:
            item = self._review_items[selection[0]]
            self._review_latest.set(f"{item.rating}/10 · {item.category}")
            self._review_detail.set(f"{item.move} · {item.detail}")
            self._review_line.set(f"Вариант Stockfish · {item.better_line}"
                                  if item.better_line else "Сыгран первый вариант Stockfish")

    def start_hints(self):
        if self._hint_engine_alive():
            stopped = self._stop_hint_engine()
            if not stopped and self._hint_engine_alive():
                self._schedule_hint_poll()
                self.status.set("Не удалось остановить подсказки; процесс ещё работает.")
                self._sync_hint_controls()
                return
            self._stop_hint_overlay()
            self._release_hint_owner()
            self._cancel_hint_poll()
            self._worker_log("[launcher] independent hint engine stopped by user")
            self.status.set(
                "Независимые подсказки остановлены." +
                (" Автоплей продолжает работать." if self.running else ""))
            self._sync_hint_controls()
            return
        try:
            pin_before_start = bool(self.always_on_top_var.get())
        except Exception:
            pin_before_start = None
        # Окно НЕ сворачиваем: пользователь просил не закрывать/не прятать
        # окно в режиме подсказок. Только topmost-пин, позиция не меняется.
        try:
            self._apply_window_pin()
        except Exception as exc:
            try:
                if pin_before_start is not None:
                    self.always_on_top_var.set(pin_before_start)
                self.show_window()
            except Exception:
                pass
            messagebox.showerror(
                "Подсказки", f"Не удалось подготовить окно подсказок: {exc}")
            return
        if not self._acquire_hint_owner():
            self.status.set(
                "Подсказки уже запущены в другом окне программы. "
                "Используйте тот лаунчер, который их запустил.")
            self._sync_hint_controls()
            messagebox.showerror(
                "Подсказки",
                "Подсказки уже запущены в другом окне программы. "
                "Остановите их в том окне или продолжайте пользоваться им.")
            return
        try:
            self._hint_engine_restart_count = 0
            self._hint_stop_requested = False
            if not self._start_hint_engine():
                raise RuntimeError("Движок подсказок не запустился")
            if not self._start_hint_overlay():
                raise RuntimeError("Не удалось запустить оверлей подсказок")
            self._schedule_hint_poll()
            self._worker_log(
                "[launcher] independent HINT_ONLY process started; "
                f"autoplay_running={bool(self.running)}")
            self.status.set(
                "Независимые подсказки работают отдельно от автоплея. "
                "F8 или «Стоп» остановит активные режимы.")
            self._sync_hint_controls()
        except Exception as exc:
            self._stop_hint_engine()
            self._stop_hint_overlay()
            self._release_hint_owner()
            self._worker_log(
                f"[launcher-error] hint startup failed: "
                f"{type(exc).__name__}: {exc}")
            try:
                if pin_before_start is not None:
                    self.always_on_top_var.set(pin_before_start)
                self.show_window()
                self._apply_window_pin()
            except Exception:
                pass
            self.status.set(f"Подсказки не запущены: {type(exc).__name__}: {exc}")
            self._sync_hint_controls()
            messagebox.showerror(
                "Подсказки", f"Не удалось запустить режим подсказок: "
                f"{type(exc).__name__}: {exc}")
            return

    def _hint_process_environment(self):
        root = Path(__file__).resolve().parent
        autoplay_data_dir = root / "data" / "autoplay"
        data_dir = autoplay_data_dir / "hints"
        data_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["CHESS_AUTOPLAY_DATA_DIR"] = str(autoplay_data_dir)
        env["CHESS_HINT_DATA_DIR"] = str(data_dir)
        env["CHESS_ELO_DIR"] = str(data_dir)
        env["CHESS_HINT_FILE"] = str(data_dir / "hint.json")
        env["CHESS_HINT_STOP_FILE"] = str(data_dir / "stop.request")
        env["CHESS_HINT_TURN_SYNC_FILE"] = str(
            data_dir / "manual-turn-sync.request")
        env["CHESS_STOCKFISH_PONDER"] = "1"
        env["CHESS_NATIVE_ADAPTER"] = "0"
        return root, data_dir, env

    def _acquire_hint_owner(self):
        lock_file = getattr(self, "_hint_owner_lock_file", None)
        if lock_file is not None and not lock_file.closed:
            return True
        lock_file = None
        try:
            _, data_dir, _ = self._hint_process_environment()
            lock_file = open(data_dir / "hint-engine.lock", "a+b")
            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._hint_owner_lock_file = lock_file
            return True
        except Exception as exc:
            try:
                if lock_file is not None:
                    lock_file.close()
            except Exception:
                pass
            self._worker_log(
                f"[launcher-warning] hint ownership lock unavailable: "
                f"{type(exc).__name__}: {exc}")
            return False

    def _release_hint_owner(self):
        lock_file = getattr(self, "_hint_owner_lock_file", None)
        if lock_file is None:
            return
        self._hint_owner_lock_file = None
        try:
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint ownership unlock failed: "
                f"{type(exc).__name__}: {exc}")
        finally:
            try:
                lock_file.close()
            except Exception:
                pass

    def _attach_hint_geometry_cache(self, player):
        try:
            _, data_dir, _ = self._hint_process_environment()
            cache_path = data_dir / "board_geometry.json"
            player._shared_geometry_cache_path = cache_path
            self._worker_log(
                f"[launcher] shared recent hint board geometry: {cache_path}")
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint geometry reuse unavailable: "
                f"{type(exc).__name__}: {exc}")

    def _hint_command(self):
        root = Path(__file__).resolve().parent
        script = root / "screen_autoplay.py"
        spec = self._selected_model_spec()
        if not spec:
            raise ValueError("Модель не выбрана")
        selected_kind = str(spec.get("kind") or "")
        stockfish_path = spec.get("path") if selected_kind == "stockfish" else None
        if selected_kind == "nnue":
            model_path = spec.get("path")
        elif selected_kind == "stockfish":
            model_path = self._base_nnue_path or self._preferred_nnue_model()
            if not stockfish_path or not Path(stockfish_path).exists():
                raise FileNotFoundError("Stockfish не найден")
        elif selected_kind == "ollama":
            model_path = self._base_nnue_path or self._preferred_nnue_model()
        else:
            raise ValueError(f"Неизвестный тип модели: {selected_kind or '—'}")
        if selected_kind != "stockfish" and (
                not model_path or not Path(model_path).exists()):
            raise FileNotFoundError("Базовая NNUE не найдена")
        (_, _, scan, delay, _, _, _, _, _, _) = self._numeric_args()
        hint_depth = min(50, max(1, int(self.hint_depth_var.get())))
        side = str(self.side_var.get() or "auto")
        command = [
            sys.executable or "python", str(script),
            "--hint", "--blitz3", "--side", side,
            "--depth", str(hint_depth), "--movetime", "1000",
            "--scan-interval", str(scan), "--move-delay", str(delay),
            "--total-move-limit-ms", "0",
            "--analysis-mode", "fixed",
            "--autoplay-profile", "realtime",
            "--realtime-profile", str(self.realtime_profile_var.get()),
            "--think-max-s", "1.25",
            "--ollama-mode", "off",
            "--click-mode", str(self.click_mode_var.get() or "auto"),
        ]
        control_hwnd = self._tk_handle()
        if control_hwnd:
            command.extend(["--control-hwnd", str(control_hwnd)])
        if not bool(self.always_on_top_var.get()):
            command.append("--no-control-window-topmost")
        if model_path:
            command.extend(["--model", str(model_path)])
        if selected_kind == "stockfish":
            command.extend([
                "--engine", "stockfish", "--stockfish", str(stockfish_path),
                "--stockfish-threads",
                str(max(1, min(4, (os.cpu_count() or 4) // 2))),
                "--stockfish-hash", "128",
            ])
            vision_backend = os.environ.get(
                "CHESS_VISION_BACKEND", "hybrid").strip().lower()
            if vision_backend not in ("builtin", "chess-vision", "hybrid"):
                vision_backend = "hybrid"
            command.extend([
                "--vision-backend", vision_backend,
                "--chess-vision-url", os.environ.get(
                    "CHESS_VISION_URL", "ws://127.0.0.1:9001"),
            ])
        else:
            command.extend(["--engine", "native", "--vision-backend", "builtin"])
        if selected_kind == "ollama":
            command.extend([
                "--ollama-model",
                str(spec.get("ollama_model") or "gemma3:12b"),
                "--ollama-timeout", str(max(
                    2.0, float(self.ollama_timeout_var.get() or 18.0))),
                "--ollama-weight", str(min(
                    0.60, max(0.0, float(
                        self.ollama_weight_var.get() or 0.20)))),
            ])
        if bool(self.performance_var.get()):
            command.append("--performance")
        if os.environ.get("CHESS_TURBO", "0") == "1":
            command.append("--turbo")
        if os.environ.get("CHESS_HUMAN_CLICKS", "0") == "0":
            command.append("--no-human-clicks")
        if os.environ.get("CHESS_THINK_SPREAD", "0") == "0":
            command.append("--no-think-spread")
        return command

    def _start_hint_engine(self):
        if self._hint_engine_alive():
            return True
        root, _, env = self._hint_process_environment()
        stop_file = Path(env["CHESS_HINT_STOP_FILE"])
        try:
            stop_file.unlink()
        except FileNotFoundError:
            pass
        try:
            Path(env["CHESS_HINT_FILE"]).unlink()
        except FileNotFoundError:
            pass
        turn_sync_file = str(env.get("CHESS_HINT_TURN_SYNC_FILE", "") or "")
        if turn_sync_file:
            try:
                Path(turn_sync_file).unlink()
            except FileNotFoundError:
                pass
        command = self._hint_command()
        log_dir = root / "logs" / "autoplay"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{time.time_ns()}_hints.log"
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with open(log_path, "ab") as log_file:
            proc = subprocess.Popen(
                command, cwd=str(root), env=env, stdout=log_file,
                stderr=subprocess.STDOUT, creationflags=creation)
        self._hint_engine_proc = proc
        self._hint_engine_log_path = log_path
        self._hint_engine_log_offset = 0
        self._hint_engine_log_partial = b""
        self._worker_log(
            f"[launcher] independent hint engine started "
            f"pid={self._hint_engine_proc.pid} log={log_path}")
        return True

    def _drain_hint_engine_log(self, final=False):
        path = getattr(self, "_hint_engine_log_path", None)
        if path is None:
            return
        try:
            with open(path, "rb") as log_file:
                log_file.seek(int(getattr(self, "_hint_engine_log_offset", 0) or 0))
                data = log_file.read()
                self._hint_engine_log_offset = log_file.tell()
        except FileNotFoundError:
            return
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint log read failed: "
                f"{type(exc).__name__}: {exc}")
            return
        pending = bytes(getattr(self, "_hint_engine_log_partial", b"") or b"") + data
        parts = pending.split(b"\n")
        if final:
            complete = parts
            self._hint_engine_log_partial = b""
        else:
            complete = parts[:-1]
            self._hint_engine_log_partial = parts[-1]
        for raw_line in complete:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
            if line:
                self.log_queue.put("[hints] " + line)
        if final:
            self._hint_engine_log_path = None

    def _hint_engine_alive(self):
        proc = getattr(self, "_hint_engine_proc", None)
        if proc is None:
            return False
        try:
            return proc.poll() is None
        except Exception:
            return True

    def _stop_hint_engine(self):
        proc = getattr(self, "_hint_engine_proc", None)
        if proc is None:
            return False
        try:
            if proc.poll() is None:
                self._hint_stop_requested = True
                try:
                    _, _, env = self._hint_process_environment()
                    Path(env["CHESS_HINT_STOP_FILE"]).write_text(
                        "stop\n", encoding="utf-8")
                except Exception as exc:
                    self._worker_log(
                        f"[launcher-warning] hint stop request failed: "
                        f"{type(exc).__name__}: {exc}")
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        proc.kill()
                        proc.wait(timeout=0.5)
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint process stop failed: "
                f"{type(exc).__name__}: {exc}")
            return False
        self._drain_hint_engine_log(final=True)
        try:
            Path(self._hint_process_environment()[2][
                "CHESS_HINT_STOP_FILE"]).unlink(missing_ok=True)
        except Exception:
            pass
        self._hint_engine_proc = None
        return True

    def _schedule_hint_poll(self):
        if getattr(self, "_hint_engine_proc", None) is None:
            return
        if getattr(self, "_hint_poll_after_id", None) is not None:
            return
        try:
            self._hint_poll_after_id = self.root.after(
                250, self._poll_hint_engine)
        except Exception:
            self._hint_poll_after_id = None

    def _cancel_hint_poll(self):
        after_id = getattr(self, "_hint_poll_after_id", None)
        self._hint_poll_after_id = None
        if after_id is not None:
            try:
                self.root.after_cancel(after_id)
            except Exception:
                pass

    def _poll_hint_engine(self):
        self._hint_poll_after_id = None
        proc = getattr(self, "_hint_engine_proc", None)
        if proc is None:
            self._sync_hint_controls()
            return
        try:
            self._drain_hint_engine_log()
            rc = proc.poll()
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint process poll failed: "
                f"{type(exc).__name__}: {exc}")
            self._schedule_hint_poll()
            return
        if rc is None:
            self._poll_hint_sync_result()
            self._poll_hint_overlay()
            self._schedule_hint_poll()
            return
        self._drain_hint_engine_log(final=True)
        self._hint_sync_pending = None
        self._hint_engine_proc = None
        self._stop_hint_overlay()
        self._worker_log(f"[launcher] independent hint process finished rc={rc}")
        restart_count = int(getattr(self, "_hint_engine_restart_count", 0) or 0)
        if (rc != 0 and not bool(getattr(self, "_hint_stop_requested", False))
                and restart_count < 1):
            self._hint_engine_restart_count = restart_count + 1
            self._worker_log(
                "[launcher-warning] hint engine exited unexpectedly; "
                "restarting once")
            try:
                if not self._start_hint_engine():
                    raise RuntimeError("движок подсказок не запустился")
                if not self._start_hint_overlay():
                    raise RuntimeError("оверлей подсказок не запустился")
                self._schedule_hint_poll()
                self.status.set(
                    "Подсказки перезапущены после сбоя; повторный перезапуск "
                    "ограничен. " +
                    ("Автоплей продолжает работать." if self.running else ""))
                self._sync_hint_controls()
                return
            except Exception as exc:
                self._worker_log(
                    f"[launcher-error] hint restart failed: "
                    f"{type(exc).__name__}: {exc}")
                self._stop_hint_engine()
                self._stop_hint_overlay()
        if rc != 0:
            if bool(getattr(self, "_hint_stop_requested", False)):
                self.status.set("Независимые подсказки остановлены.")
            else:
                self.status.set(
                    f"Процесс подсказок завершился с кодом {rc}. Проверьте лог." +
                    (" Автоплей продолжает работать." if self.running else ""))
        elif not self.running:
            self.status.set("Процесс независимых подсказок завершён.")
        self._release_hint_owner()
        self._sync_hint_controls()

    def _poll_hint_overlay(self):
        proc = getattr(self, "_hint_proc", None)
        if proc is not None:
            try:
                overlay_rc = proc.poll()
            except Exception as exc:
                self._worker_log(
                    f"[launcher-warning] hint overlay poll failed: "
                    f"{type(exc).__name__}: {exc}")
                self._hint_overlay_retry_at = time.monotonic() + 5.0
                return
            if overlay_rc is None:
                self._hint_overlay_retry_at = 0.0
                return
            self._worker_log(
                f"[launcher-warning] hint overlay exited rc={overlay_rc}; "
                "restart delayed")
            self._hint_proc = None
            self._hint_overlay_retry_at = time.monotonic() + 5.0
        if time.monotonic() < float(
                getattr(self, "_hint_overlay_retry_at", 0.0) or 0.0):
            return
        if self._start_hint_overlay():
            self._hint_overlay_retry_at = 0.0
            self._worker_log("[launcher] hint overlay recovered")
            return
        self._hint_overlay_retry_at = time.monotonic() + 5.0
        if not self.running:
            self.status.set("Движок подсказок работает; оверлей повторит запуск через 5 секунд.")

    def _sync_hint_controls(self):
        active = bool(self.running or self._hint_engine_alive()
                      or getattr(self, "_review_session", None))
        hints_active = self._hint_engine_alive()
        try:
            self.hint_btn.config(
                state="normal",
                text=("💡 Стоп подсказок"
                      if self._hint_engine_alive() else "💡 Подсказки"))
        except Exception:
            pass
        try:
            self.manual_hint_turn_btn.config(
                state="normal" if hints_active else "disabled")
        except Exception:
            pass
        try:
            self.stop_btn.config(state="normal" if active else "disabled")
        except Exception:
            pass

    def request_hint_turn_sync(self):
        if not self._hint_engine_alive():
            self.status.set("Сначала запустите подсказки.")
            return False
        try:
            _, _, env = self._hint_process_environment()
            request_path = Path(env["CHESS_HINT_TURN_SYNC_FILE"])
            self._poll_hint_sync_result()
            if getattr(self, "_hint_sync_pending", None) is not None:
                return False
            request_id = uuid4().hex
            payload = {"requested_at": time.time(), "request": "sync_live_turn",
                       "request_id": request_id, "force_own_turn": True}
            hint_sync_ipc.write_message(request_path, payload)
            self._hint_sync_pending = (request_id, request_path, time.monotonic())
            self._worker_log(
                "[launcher] manual own-turn request queued for live-board resync")
            self.status.set(
                "Перепроверяю живую доску; подсказка появится после подтверждения моего хода.")
            return True
        except Exception as exc:
            self._worker_log(
                f"[launcher-error] own-turn sync request failed: "
                f"{type(exc).__name__}: {exc}")
            self.status.set(f"Не удалось запросить синхронизацию: {exc}")
            return False

    def _poll_hint_sync_result(self):
        pending = getattr(self, "_hint_sync_pending", None)
        if pending is None:
            return
        request_id, path, started = pending
        try:
            reply = hint_sync_ipc.read_message(hint_sync_ipc.response_path(path))
        except (OSError, ValueError):
            reply = {}
        if reply.get("request_id") == request_id:
            state = reply.get("status")
            messages = {
                "received": "Запрос синхронизации получен.",
                "checking": "Проверяю положение на доске…",
                "confirmed": "Синхронизация подтверждена: ваш ход.",
                "forced_own_turn": "Позиция проверена; очередь установлена на ваш ход.",
                "opponent_turn": "Синхронизация подтверждена: ход соперника.",
                "unconfirmed_turn": "Очередь хода не подтверждена.",
                "unconfirmed_position": "Позиция не подтверждена или неоднозначна.",
                "error": "Ошибка синхронизации; проверьте журнал.",
            }
            if isinstance(state, str) and state in messages:
                self.status.set(messages[state])
                if state not in hint_sync_ipc.ACTIVE:
                    self._hint_sync_pending = None
                    return
        if time.monotonic() - started >= hint_sync_ipc.TIMEOUT:
            self._hint_sync_pending = None
            self.status.set("Движок не подтвердил синхронизацию вовремя.")

    def _start_hint_overlay(self):
        try:
            self._stop_hint_overlay()
            root = Path(__file__).resolve().parent
            ov = root / "gui" / "hint_overlay.py"
            if not ov.exists():
                self._worker_log("[launcher-error] hint_overlay.py not found")
                return False
            creation = 0
            try:
                creation = subprocess.CREATE_NO_WINDOW
            except Exception:
                creation = 0
            root, _, env = self._hint_process_environment()
            env["CHESS_OVERLAY_PARENT_PID"] = str(os.getpid())
            self._hint_proc = subprocess.Popen(
                [sys.executable, str(ov)], cwd=str(root), env=env,
                creationflags=creation)
            self._worker_log(
                f"[launcher] hint overlay started pid={self._hint_proc.pid}")
            return True
        except Exception as exc:
            self._worker_log(
                f"[launcher-error] hint overlay failed: "
                f"{type(exc).__name__}: {exc}")
            return False

    def _stop_hint_overlay(self):
        try:
            proc = getattr(self, "_hint_proc", None)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=1.0)
            self._hint_proc = None
        except Exception:
            self._worker_log("[launcher-warning] hint overlay stop failed")

    def toggle_vision_debug_window(self):
        window = getattr(self, "_vision_debug_window", None)
        try:
            if window is not None and window.winfo_exists():
                window.destroy()
                self._vision_debug_window = None
                self._vision_debug_image = None
                self._vision_debug_info = None
                self._vision_debug_photo = None
                self._vision_debug_rendered_at = None
                self._vision_debug_render_size = None
                player = getattr(self, "player", None)
                if player is not None:
                    player._vision_debug_enabled = False
                    player._vision_debug_snapshot = None
                self._apply_window_pin()
                return
        except Exception:
            self._vision_debug_window = None
        try:
            window = tk.Toplevel(self.root)
            apply_desktop_theme(window)
            use_dark_caption(window)
            window.title("VISION DEBUG — Screen Recognition")
            window.geometry("1160x880")
            window.minsize(760, 600)
            window.transient(self.root)
            window.attributes("-topmost", bool(self.always_on_top_var.get()))
            window.lift()
            ttk.Label(window, text="Live screen capture with board grid and per-square recognition",
                      font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=8, pady=(8, 3))
            self._vision_debug_image = ttk.Label(
                window, anchor="center", background="#151515", foreground="#aaa69e")
            self._vision_debug_image.pack(fill="both", expand=True, padx=8, pady=4)
            self._vision_debug_info = scrolledtext.ScrolledText(
                window, height=14, wrap="none", font=("Consolas", 9), state="disabled")
            style_scrolled_text(self._vision_debug_info)
            self._vision_debug_info.pack(fill="x", padx=8, pady=(2, 8))
            self._vision_debug_window = window
            player = getattr(self, "player", None)
            if player is not None:
                player._vision_debug_enabled = True
                player._vision_debug_snapshot = None
            window.protocol("WM_DELETE_WINDOW", self.toggle_vision_debug_window)
            self._refresh_vision_debug_window()
        except Exception:
            self._vision_debug_window = None
            self._vision_debug_image = None
            self._vision_debug_info = None

    def _refresh_vision_debug_window(self):
        window = getattr(self, "_vision_debug_window", None)
        try:
            if window is None or not window.winfo_exists():
                return
            player = getattr(self, "player", None)
            snapshot = getattr(player, "_vision_debug_snapshot", None) if player else None
            if not isinstance(snapshot, dict):
                self._vision_debug_image.configure(
                    image="", text="Waiting for a fresh screen frame…",
                    font=("Segoe UI", 14), foreground="#aaa69e",
                    background="#151515")
                self._vision_debug_photo = None
                self._set_vision_debug_text(
                    "Source: screen capture\n"
                    "State: waiting for a fresh frame\n"
                    "Start Screen Auto Play to capture a board. This window does not send input.")
            else:
                self._render_vision_debug_snapshot(snapshot)
            window.after(250, self._refresh_vision_debug_window)
        except tk.TclError:
            pass
        except Exception:
            try:
                window.after(500, self._refresh_vision_debug_window)
            except Exception:
                pass

    def _set_vision_debug_text(self, value):
        widget = getattr(self, "_vision_debug_info", None)
        if widget is None:
            return
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", value)
        widget.configure(state="disabled")

    def _render_vision_debug_snapshot(self, snapshot):
        import cv2 as _cv2
        import numpy as _np
        frame = _np.asarray(snapshot.get("frame"))
        if frame.ndim == 2:
            bgr = _cv2.cvtColor(frame.astype(_np.uint8), _cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] >= 3:
            bgr = frame[:, :, :3].astype(_np.uint8, copy=True)
        else:
            self._set_vision_debug_text("Source: screen capture\nState: invalid frame shape")
            return
        frame_height, frame_width = bgr.shape[:2]
        target_width = max(640, int(self._vision_debug_image.winfo_width()) - 16)
        target_height = max(360, int(self._vision_debug_image.winfo_height()) - 16)
        scale = min(target_width / max(1, frame_width),
                    target_height / max(1, frame_height), 1.0)
        display_width = max(1, int(round(frame_width * scale)))
        display_height = max(1, int(round(frame_height * scale)))
        rendered_at = snapshot.get("captured_at")
        render_size = (display_width, display_height)
        if (rendered_at == getattr(self, "_vision_debug_rendered_at", None)
                and render_size == getattr(self, "_vision_debug_render_size", None)):
            self._update_vision_debug_text(snapshot)
            return
        image = _cv2.resize(bgr, render_size, interpolation=_cv2.INTER_AREA)
        geometry = snapshot.get("geometry")
        mismatch_reasons = list(snapshot.get("mismatch_reasons") or [])
        try:
            left = int(round(float(geometry.left) * scale))
            top = int(round(float(geometry.top) * scale))
            size = int(round(float(geometry.size) * scale))
            if (left < 0 or top < 0 or size < 8
                    or left + size > display_width or top + size > display_height):
                raise ValueError("board-geometry-outside-frame")
            cell_size = size / 8.0
            by_visual = {(int(cell["row"]), int(cell["col"])): cell
                         for cell in snapshot.get("cells") or []}
            for edge in range(9):
                x = int(round(left + edge * cell_size))
                y = int(round(top + edge * cell_size))
                _cv2.line(image, (x, top), (x, top + size), (0, 220, 255), 2,
                          _cv2.LINE_AA)
                _cv2.line(image, (left, y), (left + size, y), (0, 220, 255), 2,
                          _cv2.LINE_AA)
            for row in range(8):
                for col in range(8):
                    cell = by_visual.get((row, col))
                    if cell is None:
                        continue
                    x1 = int(round(left + col * cell_size))
                    y1 = int(round(top + row * cell_size))
                    x2 = int(round(left + (col + 1) * cell_size))
                    label = str(cell.get("label") or "unknown")
                    symbol = "." if label == "empty" else "?" if label == "unknown" else label
                    percent = int(round(100 * float(cell.get("confidence", 0.0))))
                    marker = "+" if cell.get("confirmed") else "?"
                    text = f"{cell.get('square')} {symbol} {percent}%{marker}"
                    color = ((70, 255, 100) if cell.get("confirmed")
                             else (0, 220, 255))
                    band_bottom = min(y1 + 19, int(round(top + (row + 1) * cell_size)))
                    _cv2.rectangle(image, (x1 + 2, y1 + 2),
                                   (max(x1 + 3, x2 - 2), max(y1 + 3, band_bottom)),
                                   (20, 20, 20), -1)
                    font_scale = max(0.22, min(0.42, cell_size / 140.0))
                    _cv2.putText(image, text, (x1 + 4, y1 + 15),
                                 _cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                                 color, 1, _cv2.LINE_AA)
        except Exception as exc:
            mismatch_reasons.append(str(exc))
        rgb = _cv2.cvtColor(image, _cv2.COLOR_BGR2RGB)
        ok, encoded = _cv2.imencode(".png", rgb)
        if ok:
            self._vision_debug_photo = tk.PhotoImage(
                data=base64.b64encode(encoded.tobytes()).decode("ascii"))
            self._vision_debug_image.configure(image=self._vision_debug_photo, text="")
        self._vision_debug_rendered_at = rendered_at
        self._vision_debug_render_size = render_size
        snapshot["mismatch_reasons"] = mismatch_reasons
        self._update_vision_debug_text(snapshot)

    def _update_vision_debug_text(self, snapshot):
        captured_at = float(snapshot.get("captured_at", 0.0) or 0.0)
        age_ms = max(0, int((time.monotonic() - captured_at) * 1000))
        turn = "white" if snapshot.get("turn") else "black"
        orientation = "flipped" if snapshot.get("flipped") else "normal"
        orientation_state = "confirmed" if snapshot.get("orientation_confirmed") else "candidate"
        recognized_fen = snapshot.get("fen") or "NOT CONFIRMED"
        lines = [
            f"Source: live screen capture | age={age_ms} ms",
            f"Side: {snapshot.get('side')} | side-to-move hypothesis: {turn}",
            f"Orientation: {orientation} ({orientation_state}) | vision={snapshot.get('method')} confidence={snapshot.get('confidence', 0.0):.3f}",
            f"Recognized FEN: {recognized_fen}",
            f"Internal FEN: {snapshot.get('internal_fen') or '—'}",
            "Mismatch reasons: " + ("; ".join(snapshot.get("mismatch_reasons") or []) or "none"),
            "Cells: coordinate, label, confidence, stable frames, confirmation, ambiguity",
        ]
        for cell in snapshot.get("cells") or []:
            ambiguity = cell.get("ambiguity_reason") or "—"
            lines.append(
                f"{cell.get('square'):>2}  {cell.get('label'):<7} "
                f"{float(cell.get('confidence', 0.0)):.3f}  "
                f"stable={int(cell.get('stable_frames', 0) or 0)}  "
                f"confirmed={bool(cell.get('confirmed'))}  {ambiguity}")
        self._set_vision_debug_text("\n".join(lines))

    def toggle_board_window(self):
        try:
            win = getattr(self, "_board_win", None)
            if win is not None:
                try:
                    if int(win.winfo_exists()):
                        win.destroy()
                except Exception:
                    pass
                self._board_win = None
                self._board_vars = None
                self._board_canvas = None
                return
        except Exception:
            pass
        try:
            win = tk.Toplevel(self.root)
            apply_desktop_theme(win)
            use_dark_caption(win)
            win.title("Внутренняя доска — REAL vs INTERNAL")
            win.configure(background="#151515")
            win.geometry("560x860")
            if not hasattr(self, "_board_flip_view"):
                self._board_flip_view = False
            top = ttk.Frame(win)
            top.pack(fill="x", padx=8, pady=4)
            ttk.Button(top, text="Перевернуть", command=self._board_flip_toggle).pack(side="left")
            ttk.Button(top, text="Закрыть", command=self.toggle_board_window).pack(side="right")
            canvas = tk.Canvas(win, width=480, height=480, background="#151515",
                               highlightthickness=1, highlightbackground="#383838")
            canvas.pack(padx=8, pady=4)
            self._board_canvas = canvas
            names = ("move", "turn", "fen", "sync", "rev", "div", "check",
                     "events", "cycle", "pgn", "source", "native", "latency", "diff",
                     "phase", "site_opp")
            vars_ = {}
            for key in names:
                var = tk.StringVar(value="—")
                vars_[key] = var
                row = ttk.Frame(win)
                row.pack(fill="x", padx=8, pady=1)
                ttk.Label(row, text=key + ":", width=7, foreground="#aaa69e").pack(side="left")
                ttk.Label(row, textvariable=var, anchor="w", justify="left",
                          wraplength=460, font=("Consolas", 9)).pack(side="left", fill="x", expand=True)
            self._board_win = win
            self._board_vars = vars_
            try:
                win.protocol("WM_DELETE_WINDOW", self.toggle_board_window)
            except Exception:
                pass
            self._refresh_board_window()
        except Exception:
            pass

    def _board_flip_toggle(self):
        try:
            self._board_flip_view = not bool(getattr(self, "_board_flip_view", False))
        except Exception:
            pass
        try:
            self._refresh_board_window()
        except Exception:
            pass

    def _gather_board_data(self):
        try:
            player = getattr(self, "player", None)
            manager = getattr(player, "internal_board", None) if player is not None else None
            snap = dict(manager.snapshot()) if manager is not None else {}
        except Exception:
            snap = {}
            manager = None
            player = getattr(self, "player", None)
        native = {}
        try:
            ad = getattr(player, "_native_adapter_obj", None) if player is not None else None
            st = getattr(ad, "_last", None) if ad is not None else None
            if isinstance(st, dict) and st.get("fen"):
                native = dict(st)
        except Exception:
            native = {}
        screen_fen = ""
        try:
            screen_fen = player.board.fen() if player is not None and getattr(player, "board", None) is not None else ""
        except Exception:
            screen_fen = ""
        real_fen = str(native.get("fen") or "") if native else screen_fen
        real_source = "NATIVE" if native else "SCREEN"
        internal_fen = str(snap.get("fen") or "")
        diff = []
        cause = ""
        try:
            import chess as _ch
            rb = _ch.Board(real_fen) if real_fen else None
            ib = _ch.Board(internal_fen) if internal_fen else None
            if rb is not None and ib is not None:
                for sq in _ch.SQUARES:
                    if rb.piece_at(sq) != ib.piece_at(sq):
                        diff.append(sq)
                if diff and native:
                    try:
                        nat = float(native.get("at", 0.0) or 0.0)
                        iat = float(snap.get("at", 0.0) or 0.0)
                        cause = "NATIVE новее" if nat >= iat else "INTERNAL новее"
                    except Exception:
                        cause = "расхождение"
                elif diff:
                    cause = "экран vs internal"
        except Exception:
            pass
        opp = {}
        try:
            ad = getattr(player, "_native_adapter_obj", None) if player is not None else None
            if ad is not None:
                try:
                    opp = dict(ad.opponent_status() or {})
                except Exception:
                    opp = {}
        except Exception:
            opp = {}
        phase = "—"
        try:
            own = {}
            try:
                if player is not None:
                    own = player.turn_ownership() or {}
            except Exception:
                own = {}
            mode = str(getattr(player, "game_mode", "") or "") if player is not None else ""
            state = str(getattr(player, "state", "") or "") if player is not None else ""
            if isinstance(own, dict) and own.get("expect") == "GAME_OVER":
                phase = "GAME_OVER"
            elif mode == "HINT_ONLY":
                try:
                    sess = player._hint_session() if player is not None else {}
                    phase = "HINT " + str((sess or {}).get("state") or "—")
                except Exception:
                    phase = "HINT"
            elif mode == "OBSERVE_ONLY":
                phase = "OBSERVE"
            elif state in ("EXECUTE_MOVE", "REALTIME_INPUT", "REALTIME_VERIFY"):
                phase = "AUTO_MOVING"
            elif isinstance(own, dict) and own.get("expect") == "THINK":
                phase = "AUTO_THINKING"
            elif isinstance(own, dict) and (own.get("sync_status") in ("UNCERTAIN", "RESYNC_REQUIRED")
                                            or own.get("expect") == "HOLD_RESYNC"):
                phase = "SYNCING"
            else:
                tasks = (opp.get("tasks") or []) if isinstance(opp, dict) else []
                running = [t for t in tasks if isinstance(t, dict)
                           and t.get("state") in ("queued", "running", "retry")]
                if running:
                    phase = "SITE_OPPONENT_THINKING"
                else:
                    phase = "WAITING_SITE_OPPONENT"
        except Exception:
            pass
        return {"snap": snap, "native": native, "screen_fen": screen_fen,
                "real_fen": real_fen, "real_source": real_source,
                "internal_fen": internal_fen, "diff": diff, "cause": cause,
                "player": player, "manager": manager, "opp": opp,
                "phase": phase}

    def _draw_board_canvas(self, board_fen, last_uci=None, diff=(), flipped=False):
        try:
            canvas = getattr(self, "_board_canvas", None)
            if canvas is None:
                return
            try:
                if not int(canvas.winfo_exists()):
                    return
            except Exception:
                return
            import chess as _ch
            if not str(board_fen or "").strip():
                size = max(200, min(int(canvas.winfo_width() or 480),
                                    int(canvas.winfo_height() or 480)))
                canvas.delete("all")
                cell = size / 8.0
                for rank in range(8):
                    for file in range(8):
                        x0, y0 = file * cell, rank * cell
                        fill = "#d5bd91" if (rank + file) % 2 else "#76573f"
                        canvas.create_rectangle(x0, y0, x0 + cell, y0 + cell,
                                                fill=fill, outline="")
                canvas.create_text(size / 2, size / 2,
                                   text="Нет подтверждённой позиции",
                                   fill="#efede8", font=("Segoe UI", 13, "bold"),
                                   justify="center")
                return
            board = _ch.Board(board_fen)
            glyphs = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟",
                      "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
            try:
                size = int(min(canvas.winfo_width(), canvas.winfo_height()) or 480)
            except Exception:
                size = 480
            if size < 200:
                size = 480
            sq = size / 8.0
            canvas.delete("all")
            last_sqs = set()
            try:
                if last_uci:
                    mv = _ch.Move.from_uci(str(last_uci))
                    last_sqs = {mv.from_square, mv.to_square}
            except Exception:
                pass
            check_sq = None
            try:
                if board.is_check():
                    king = board.king(board.turn)
                    if king is not None:
                        check_sq = int(king)
            except Exception:
                pass
            diffset = set(diff or [])
            for rank in range(8):
                for file in range(8):
                    disp_rank = 7 - rank if not flipped else rank
                    disp_file = file if not flipped else 7 - file
                    x0, y0 = disp_file * sq, disp_rank * sq
                    light = (rank + file) % 2 == 1
                    fill = "#d5bd91" if light else "#76573f"
                    canvas.create_rectangle(x0, y0, x0 + sq, y0 + sq,
                                            fill=fill, outline="")
                    sqid = _ch.square(file, rank)
                    if sqid in diffset:
                        canvas.create_rectangle(x0 + 2, y0 + 2, x0 + sq - 2, y0 + sq - 2,
                                                outline="#ff2222", width=3)
                    elif sqid in last_sqs:
                        canvas.create_rectangle(x0 + 2, y0 + 2, x0 + sq - 2, y0 + sq - 2,
                                                outline="#ffee00", width=3)
                    if sqid == check_sq:
                        canvas.create_oval(x0 + 4, y0 + 4, x0 + sq - 4, y0 + sq - 4,
                                           outline="#ff2222", width=3)
                    try:
                        piece = board.piece_at(sqid)
                    except Exception:
                        piece = None
                    if piece is not None:
                        try:
                            sym = piece.symbol()
                            g = glyphs.get(sym, "?")
                            color = "#ffffff" if piece.color == _ch.WHITE else "#111111"
                            canvas.create_text(x0 + sq / 2, y0 + sq / 2, text=g,
                                               font=("Segoe UI Symbol", int(sq * 0.62)),
                                               fill=color)
                        except Exception:
                            pass
            try:
                files = "abcdefgh" if not flipped else "hgfedcba"
                for i, ch in enumerate(files):
                    canvas.create_text(i * sq + 6, size - 8, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                    canvas.create_text(i * sq + 6, 8, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                ranks = "87654321" if not flipped else "12345678"
                for i, ch in enumerate(ranks):
                    canvas.create_text(8, i * sq + 6, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                    canvas.create_text(size - 8, i * sq + 6, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
            except Exception:
                pass
        except Exception:
            pass

    def _refresh_board_window(self):
        try:
            win = getattr(self, "_board_win", None)
            vars_ = getattr(self, "_board_vars", None)
            if win is None or vars_ is None:
                return
            try:
                alive = int(win.winfo_exists())
            except Exception:
                return
            if not alive:
                return
            glyphs = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟",
                      "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
            player = getattr(self, "player", None)
            snap = {}
            ssnap = {}
            cycle = "—"
            pgn = ""
            try:
                manager = getattr(player, "internal_board", None) if player is not None else None
                snap = dict(manager.snapshot()) if manager is not None else {}
            except Exception:
                snap = {}
            try:
                controller = getattr(player, "_realtime_controller", None) if player is not None else None
                sync = getattr(controller, "synchronizer", None) if controller is not None else None
                ssnap = dict(sync.snapshot()) if sync is not None else {}
            except Exception:
                ssnap = {}
            try:
                data = self._gather_board_data()
            except Exception:
                data = {}
            try:
                state = getattr(player, "state", None) if player is not None else None
                proven = bool(getattr(player, "_gameover_proven", False)) if player is not None else False
                clicked = bool(getattr(player, "_new_game_button_clicked_event", None).is_set()) \
                    if player is not None and getattr(player, "_new_game_button_clicked_event", None) is not None else False
                cycle = GameStateController.lifecycle(state, proven, clicked, False,
                                                     False, state == "STOPPED")
            except Exception:
                cycle = "—"
            try:
                self._draw_board_canvas(
                    str((data.get("internal_fen") or snap.get("fen")) or ""),
                    last_uci=snap.get("last_move"),
                    diff=data.get("diff") or (),
                    flipped=bool(getattr(self, "_board_flip_view", False)))
            except Exception:
                pass
            grid = "—"
            try:
                placement = str(snap.get("fen", "") or "").split(" ")[0]
                rows = placement.split("/") if placement else []
                flipped = bool(getattr(player, "flipped", False)) if player is not None else False
                if len(rows) == 8:
                    if flipped:
                        rows = rows[::-1]
                    out = []
                    for row in rows:
                        line = ""
                        for ch in row:
                            if ch.isdigit():
                                line += "·" * int(ch)
                            else:
                                piece = glyphs.get(ch, "?")
                                line += piece.upper() if ch.isupper() else piece.lower()
                        out.append(line)
                    grid = "\n".join(out)
            except Exception:
                grid = "—"
            try:
                pgn_full = manager.to_pgn() if manager is not None else ""
                pgn = pgn_full[-160:] if len(pgn_full) > 160 else pgn_full
            except Exception:
                pgn = ""
            try:
                native = data.get("native") or {}
                nat_age = -1.0
                try:
                    _nat_at = float(native.get("at", 0.0) or 0.0)
                    nat_age = time.monotonic() - _nat_at if _nat_at > 0 else -1.0
                except Exception:
                    nat_age = -1.0
                if native and native.get("fen"):
                    native_txt = ("connected srv_rev=%s sess=%s %s" % (
                        native.get("server_revision", native.get("revision", "?")),
                        str(native.get("session_token") or "")[:8] or "—",
                        "live" if 0 <= nat_age <= 3.0 else "STALE"))
                else:
                    native_txt = "unavailable (SCREEN)"
            except Exception:
                native_txt = "—"
                nat_age = -1.0
            try:
                lat = getattr(player, "latency", None) if player is not None else None
                lat = dict(lat or {}) if isinstance(lat, dict) else {}
                latency_txt = "native_poll=%sмс hint_detect=%sмс" % (
                    lat.get("native_poll_ms", "—"), lat.get("hint_detect_ms", "—"))
            except Exception:
                latency_txt = "—"
            try:
                diff = data.get("diff") or []
                if diff:
                    try:
                        import chess as _ch2
                        names = sorted(_ch2.square_name(int(s)) for s in diff[:12])
                    except Exception:
                        names = []
                    diff_txt = "РАСХОЖДЕНИЕ %d (%s) %s" % (
                        len(diff), ",".join(names), data.get("cause") or "")
                else:
                    diff_txt = "совпадают" if data.get("internal_fen") else "—"
            except Exception:
                diff_txt = "—"
            try:
                _cell_age = -1.0
                try:
                    _at = float(snap.get("at", 0.0) or 0.0)
                    _cell_age = time.monotonic() - _at if _at > 0 else -1.0
                except Exception:
                    _cell_age = -1.0
                _stale = _cell_age < 0 or _cell_age > 3.0
            except Exception:
                _stale = False
                _cell_age = -1.0
            try:
                src_txt = str(data.get("real_source") or "—")
                if not data.get("internal_fen"):
                    src_txt = "DISCONNECTED"
                elif _stale:
                    src_txt += " STALE"
            except Exception:
                src_txt = "—"
            try:
                check_age = time.monotonic() - float(ssnap.get("last_check_at", 0.0) or 0.0)
                if float(ssnap.get("last_check_at", 0.0) or 0.0) <= 0:
                    check_age = -1.0
            except Exception:
                check_age = -1.0
            try:
                opp = data.get("opp") or {}
                armed = opp.get("armed") or {} if isinstance(opp, dict) else {}
                tasks = opp.get("tasks") or [] if isinstance(opp, dict) else []
                if isinstance(opp, dict) and opp.get("opponent_scheduler_armed"):
                    parts = ["armed=%s game=%s trig_rev=%s job=%s/%s" % (
                        opp.get("armed_color", armed.get("color", "?")),
                        opp.get("armed_game_id", "?"),
                        opp.get("trigger_revision", "?"),
                        opp.get("job_id", "?"), opp.get("job_status", "?"))]
                    for t in tasks:
                        if not isinstance(t, dict):
                            continue
                        age = ""
                        try:
                            base = t.get("started_at") or t.get("queued_at") or 0.0
                            age = " %.0fs" % max(0.0, time.monotonic() - float(base))
                        except Exception:
                            pass
                        parts.append("%s%s%s" % (
                            t.get("state", "?"), age,
                            (" err=" + str(t.get("failure_reason") or t.get("error") or "")) if (t.get("error") or t.get("failure_reason")) else ""))
                    site_opp_txt = "соперник сайта: " + " | ".join(parts)
                elif armed:
                    parts = ["armed=%s" % armed.get("color", "?")]
                    for t in tasks:
                        if not isinstance(t, dict):
                            continue
                        age = ""
                        try:
                            base = t.get("started_at") or t.get("queued_at") or 0.0
                            age = " %.0fs" % max(0.0, time.monotonic() - float(base))
                        except Exception:
                            pass
                        parts.append("%s%s%s" % (
                            t.get("state", "?"), age,
                            (" err=" + str(t.get("error") or "")) if t.get("error") else ""))
                    site_opp_txt = "соперник сайта: " + " | ".join(parts)
                else:
                    site_opp_txt = "соперник сайта: не запланирован"
            except Exception:
                site_opp_txt = "—"
            values = {
                "grid": grid,
                "move": str(snap.get("last_move") or "—") + " / " + str(snap.get("last_origin") or "—"),
                "turn": "white" if snap.get("turn") else ("black" if snap.get("turn") is False else "—"),
                "fen": str(snap.get("fen") or "—"),
                "sync": str(ssnap.get("state") or "—") + " conf=" + str(ssnap.get("confidence", "—")),
                "rev": "local_rev=" + str(snap.get("revision", "—")) + " srv_rev=" + str((data.get("native") or {}).get("server_revision", (data.get("native") or {}).get("revision", "—"))) + " game=" + str(snap.get("game_id") or "—") + " ply=" + str(snap.get("ply", "—")) + (" STALE" if _stale else " live"),
                "div": str(ssnap.get("last_divergence") or "—"),
                "check": ("%.1fs ago" % check_age) if check_age >= 0 else "—",
                "events": "confirmed=" + str(ssnap.get("confirmed", "—")) + " unconfirmed=" + str(ssnap.get("unconfirmed", "—")),
                "cycle": str(cycle),
                "pgn": pgn or "—",
                "source": src_txt,
                "native": native_txt,
                "latency": latency_txt,
                "diff": diff_txt,
                "phase": str(data.get("phase") or "—"),
                "site_opp": site_opp_txt,
            }
            for key, var in vars_.items():
                try:
                    var.set(values.get(key, "—"))
                except Exception:
                    pass
            try:
                self.root.after(500, self._refresh_board_window)
            except Exception:
                pass
        except Exception:
            pass

    def _close_overlay_windows_for_pid(self, pid):
        if os.name != "nt":
            return False
        try:
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            user32.GetWindowThreadProcessId.argtypes = [
                wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD
            user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                            wintypes.WPARAM, wintypes.LPARAM]
            user32.PostMessageW.restype = wintypes.BOOL
            callback_type = ctypes.WINFUNCTYPE(
                wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            posted = []

            def close_window(hwnd, _lparam):
                window_pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_pid))
                if int(window_pid.value) == int(pid):
                    posted.append(bool(user32.PostMessageW(
                        hwnd, 0x0010, 0, 0)))
                return True

            callback = callback_type(close_window)
            user32.EnumWindows(callback, 0)
            return any(posted)
        except (AttributeError, OSError, TypeError, ValueError):
            return False

    def _cleanup_stale_overlay_processes(self):
        if os.name != "nt":
            return 0
        try:
            import psutil
        except ImportError:
            self._worker_log(
                "[overlay] stale-process scan unavailable: psutil not installed")
            return 0
        root = Path(__file__).resolve().parent
        overlay_path = os.path.normcase(str(root / "gui" / "hint_overlay.py"))
        launcher_path = os.path.normcase(str(root / "chess_ai_pro_launcher.py"))
        closed = 0
        for process in psutil.process_iter(("pid", "ppid", "cmdline")):
            try:
                info = process.info
                command = list(info.get("cmdline") or [])
                if len(command) < 2 or int(info.get("pid") or 0) == os.getpid():
                    continue
                script = os.path.normcase(str(Path(command[1]).resolve()))
                if script != overlay_path:
                    continue
                parent_is_launcher = False
                parent_pid = int(info.get("ppid") or 0)
                if parent_pid > 0:
                    try:
                        parent_command = psutil.Process(parent_pid).cmdline()
                        parent_is_launcher = any(
                            os.path.normcase(str(Path(arg).resolve())) == launcher_path
                            for arg in parent_command[1:])
                    except (psutil.NoSuchProcess, psutil.AccessDenied,
                            OSError, ValueError):
                        parent_is_launcher = False
                if parent_is_launcher:
                    continue
                if not self._close_overlay_windows_for_pid(process.pid):
                    continue
                try:
                    process.wait(timeout=1.5)
                    closed += 1
                    self._worker_log(
                        f"[overlay] stale window closed pid={process.pid}")
                except psutil.TimeoutExpired:
                    self._worker_log(
                        f"[overlay-warning] close requested but process remains pid={process.pid}")
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError,
                    TypeError, ValueError):
                continue
        return closed

    def clear_all_overlays(self):
        try:
            self.stop()
        except Exception as exc:
            self._worker_log(
                f"[overlay-warning] stop before clear failed: {type(exc).__name__}")
        self._cancel_hint_poll()
        self._stop_hint_overlay()
        self._stop_review_overlay()
        closed = self._cleanup_stale_overlay_processes()
        try:
            _, _, env = self._hint_process_environment()
            paths = [env.get("CHESS_HINT_FILE"), env.get("CHESS_HINT_STOP_FILE"),
                     env.get("CHESS_HINT_TURN_SYNC_FILE")]
            sync_path = env.get("CHESS_HINT_TURN_SYNC_FILE")
            if sync_path:
                paths.append(str(hint_sync_ipc.response_path(Path(sync_path))))
            for value in paths:
                if value:
                    Path(value).unlink(missing_ok=True)
        except (OSError, ValueError, TypeError) as exc:
            self._worker_log(
                f"[overlay-warning] hint-state cleanup failed: {type(exc).__name__}")
        self._worker_log(
            f"[overlay] all overlays cleared; stale windows closed={closed}")
        try:
            self.status.set("Оверлеи удалены; автоигра, подсказки и судья остановлены.")
        except Exception:
            pass
        self._sync_hint_controls()

    def stop(self):
        self._stop_move_review()
        hint_was_active = self._hint_engine_alive()
        self._hard_stop_player("Stop")
        hint_stopped = self._stop_hint_engine()
        if hint_stopped or not self._hint_engine_alive():
            self._stop_hint_overlay()
            self._release_hint_owner()
            self._cancel_hint_poll()
        else:
            self._schedule_hint_poll()
        self._sync_hint_controls()
        if hint_was_active and not self.running:
            self.status.set(
                "Независимые подсказки остановлены."
                if hint_stopped else
                "Не удалось остановить независимые подсказки; процесс ещё работает.")

    def record_manual_win(self):
        player = self.player
        if not self.running or player is None:
            self.status.set("Нет активной партии для ручного учёта победы.")
            return
        try:
            accepted = bool(player.request_manual_result("win"))
        except Exception as exc:
            self._worker_log(
                f"[game-end] manual win request failed: {type(exc).__name__}: {exc}")
            accepted = False
        if accepted:
            self.status.set(
                "Ручная победа принята: завершаю партию, записываю результат и ELO.")
        else:
            self.status.set(
                "Победа не засчитана: дождитесь распознавания активной доски "
                "или проверьте, не завершена ли партия уже.")

    def _vision_port(self):
        try:
            return int(os.environ.get("CHESS_VISION_PORT", "9001") or 9001)
        except Exception:
            return 9001

    def _vision_alive(self):
        try:
            import socket as _sock
            port = self._vision_port()
            s = _sock.create_connection(("127.0.0.1", port), timeout=0.3)
            try:
                s.close()
            except Exception:
                pass
            return True
        except Exception:
            return False

    def _ensure_vision_server(self):
        """Start the vision WS server if nothing listens on its port.

        Returns True when the port is reachable afterwards. No popups —
        the caller decides how to report.
        """
        try:
            proc = getattr(self, "vision_proc", None)
            if proc is not None and proc.poll() is None and self._vision_alive():
                return True, "already running"
        except Exception:
            pass
        if self._vision_alive():
            return True, "external server already listening"
        try:
            import sys as _sys
            root = Path(__file__).resolve().parent
            srv = root / "tools" / "chess_vision_server.py"
            if not srv.exists():
                return False, "chess_vision_server.py not found"
            env = dict(os.environ)
            creation = 0
            try:
                creation = subprocess.CREATE_NO_WINDOW
            except Exception:
                creation = 0
            _vlog_path = root / "logs" / "autoplay" / "vision_server.log"
            try:
                _vlog_path.parent.mkdir(parents=True, exist_ok=True)
                _vlog = open(_vlog_path, "ab")
            except Exception:
                _vlog = None
            proc = subprocess.Popen(
                [_sys.executable or "python", "-m", "tools.chess_vision_server",
                 "--port", str(self._vision_port()),
                 "--key", str(env.get("CHESS_VISION_KEY", "chess_secret_2024"))],
                cwd=str(root), env=env,
                stdout=_vlog, stderr=subprocess.STDOUT,
                creationflags=creation)
            if _vlog is not None:
                _vlog.close()
            self.vision_proc = proc
            for _ in range(20):
                time.sleep(0.25)
                if self._vision_alive():
                    return True, f"started pid={proc.pid}"
                try:
                    if proc.poll() is not None:
                        detail = f"server exited code={proc.poll()}"
                        try:
                            lines = _vlog_path.read_text(
                                encoding="utf-8", errors="replace").splitlines()
                            useful = [line for line in lines[-30:]
                                      if line.strip()]
                            if useful:
                                detail += "; " + " | ".join(useful[-4:])[-900:]
                        except Exception:
                            pass
                        return False, detail
                except Exception:
                    pass
            return False, "server did not open the port in 5s"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def start_vision_server(self):
        try:
            proc = getattr(self, "vision_proc", None)
            if proc is not None and proc.poll() is None:
                self._append_terminal("[launcher] vision WS server already running "
                                      f"(pid={proc.pid})")
                return
        except Exception:
            pass
        ok, detail = self._ensure_vision_server()
        if ok:
            self._append_terminal(f"[launcher] vision WS server OK ({detail}, "
                                  f"ws://127.0.0.1:{self._vision_port()}); "
                                  f"hybrid backend will pick it up within ~30s")
        else:
            messagebox.showerror("Vision WS", f"failed to start: {detail}")

    def show_window(self):
        self.root.deiconify()
        self.root.state("normal")
        self.root.lift()
        self._apply_window_pin()
        try:
            self.root.focus_force()
        except Exception:
            pass

    def _handle_sigint(self, signum, frame):
        self._stop_from_ctrl_c()

    def on_close(self):
        if getattr(self, "_closing", False):
            return
        self._closing = True
        review_poll = getattr(self, "_review_poll_id", None)
        if review_poll is not None:
            try:
                self.root.after_cancel(review_poll)
            except tk.TclError:
                pass
            self._review_poll_id = None
        try:
            self._stop_move_review()
        except Exception as exc:
            self._worker_log(f"[move-review] GUI shutdown: {exc}")
        review_thread = getattr(self, "_review_thread", None)
        if review_thread is not None and review_thread.is_alive():
            review_thread.join(timeout=2.0)
        self._stop_review_overlay()
        try:
            self._save_launcher_settings()
        except Exception:
            pass
        try:
            if self._previous_sigint is not None:
                signal.signal(signal.SIGINT, self._previous_sigint)
        except (ValueError, OSError):
            pass


        try:
            if self.player is not None and hasattr(self.player,
                                                   "request_stop"):
                self.player.request_stop("close")
        except Exception:
            pass
        try:
            self._stop_hint_engine()
            self._cancel_hint_poll()
        except Exception:
            pass
        try:
            self._stop_hint_overlay()
        except Exception:
            pass
        worker = self.worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        try:
            if self._session_log_fh is not None:
                self._session_log_fh.flush()
                self._session_log_fh.close()
        except Exception:
            pass
        self._session_log_fh = None
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ScreenAutoLauncher(root)
    root.mainloop()
1",
            performance=bool(self.performance_var.get()),
            vision_backend=(
                os.environ.get("CHESS_VISION_BACKEND", "hybrid").strip().lower()
                if selected_kind == "stockfish" else "builtin"
            ),
            chess_vision_url=os.environ.get(
                "CHESS_VISION_URL", "ws://127.0.0.1:9001"),
            chess_vision_key=os.environ.get(
                "CHESS_VISION_KEY", "chess_secret_2024"),
            log=self._worker_log,
            control_hwnd=self._tk_handle(),
            control_window_topmost=bool(self.always_on_top_var.get()),
        )

        if not hint_mode:
            try:
                self._keep_launcher_visible_for_autoplay()
            except Exception as exc:
                try:
                    if self._pin_before_start is not None:
                        self.always_on_top_var.set(bool(self._pin_before_start))
                    self.show_window()
                    self._apply_window_pin()
                except Exception:
                    pass
                self._pin_before_start = None
                messagebox.showerror(
                    "Auto Play", f"Не удалось освободить доску для кликов: {exc}")
                return


        try:
            self.player = ScreenAutoPlayer(**kwargs)
            self._attach_hint_geometry_cache(self.player)
            debug_window = getattr(self, "_vision_debug_window", None)
            try:
                self.player._vision_debug_enabled = bool(
                    debug_window is not None and debug_window.winfo_exists())
            except Exception:
                self.player._vision_debug_enabled = False
        except Exception as exc:
            import traceback as _tb
            self._worker_log(f"[launcher-error] player init failed: {type(exc).__name__}: {exc}")
            self._worker_log("".join(_tb.format_exception(type(exc), exc, exc.__traceback__))[-6000:])
            try:
                if self._pin_before_start is not None:
                    self.always_on_top_var.set(bool(self._pin_before_start))
                self._pin_before_start = None
                self.show_window()
                self._apply_window_pin()
            except Exception:
                pass
            messagebox.showerror("Не удалось запустить", str(exc))
            self.player = None
            return


        try:
            manager = getattr(self.player, "_control_window", None)
            if manager is not None and hasattr(manager, "set_tk_pinner"):
                manager.set_tk_pinner(self._tk_pin_event)
        except Exception:
            pass

        if selected_kind == "ollama":
            self._ensure_ollama_background(
                pull_missing=bool(self.ollama_auto_pull_var.get()))

        try:
            import time as _time
            _logdir = Path(__file__).resolve().parent / "logs" / "autoplay"
            _logdir.mkdir(parents=True, exist_ok=True)
            self._session_log_path = _logdir / f"{_time.strftime('%Y%m%d_%H%M%S')}_launcher.log"
            self._session_log_fh = open(self._session_log_path, "a", encoding="utf-8")
            self.player._file_log = self._session_log_fh
            self._worker_log(f"[launcher] session_log={self._session_log_path}")
            self._worker_log(
                f"[launcher] unified_selection={label!r} kind={selected_kind} "
                f"base_nnue={model_path} side={self.side_var.get()} "
                f"click_mode={self.click_mode_var.get()} "
                f"depth={depth} movetime_ms={movetime} "
                f"analysis_mode={analysis_mode} "
                f"auto_range={depth_lo}-{depth_hi} manual_budget={manual_budget} "
                f"user_movetime_used={manual_budget or analysis_mode == 'fixed'} "
                f"unlimited_analysis={unlimited_analysis} total_limit_ms={total_limit} "
                f"scan_s={scan} delay_s={delay} "
                f"engine_mode={'stockfish' if selected_kind == 'stockfish' else 'native'} "
                f"stockfish={stockfish_path if selected_kind == 'stockfish' else None} "
                f"live_screen_required={selected_kind == 'stockfish'} "
                f"vision_backend={os.environ.get('CHESS_VISION_BACKEND', 'hybrid') if selected_kind == 'stockfish' else 'builtin'} "
                f"vision_ws={os.environ.get('CHESS_VISION_URL', 'ws://127.0.0.1:9001') if selected_kind == 'stockfish' else None} "
                f"ollama_model={selected_ollama if selected_kind == 'ollama' else None} "
                f"ollama_mode={'always' if selected_kind == 'ollama' else 'off'} "
                f"ollama_timeout={self.ollama_timeout_var.get()} "
                f"ollama_weight={self.ollama_weight_var.get()}")
        except Exception as _log_exc:
            self._session_log_fh = None
            self._worker_log(f"[resume] session log unavailable: {_log_exc}")

        if selected_kind == "stockfish" and kwargs["vision_backend"] in ("hybrid", "external"):
            try:
                def prepare_vision():
                    _vok, _vdetail = self._ensure_vision_server()
                    self._worker_log(f"[launcher] vision WS background start: ok={_vok} {_vdetail}")
                threading.Thread(target=prepare_vision, daemon=True,
                                 name="vision-bootstrap").start()
            except Exception as _vexc:
                self._worker_log(
                    f"[launcher] vision WS auto-start failed: {_vexc}")

        self.running = True
        self._match_started_at = time.monotonic()
        self._match_finished_elapsed = None
        self._match_fullmove = 1
        self._match_turn = "white"
        self._match_last_move = None
        self._update_match_display()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.manual_win_btn.config(state="normal")
        if selected_kind == "stockfish":
            _side_msg = (
                "Сторона AUTO. "
                if self.side_var.get() == "auto" else
                f"Сторона: {'белые' if self.side_var.get() == 'white' else 'чёрные'}. "
            )
            self.status.set(
                "Запущен Stockfish REALTIME / FAST. " + _side_msg +
                self._realtime_status_suffix() + "F8 — стоп.")
        elif selected_kind == "ollama":
            self.status.set(
                f"Запущено с {selected_ollama}: встроенный chess prompt активен, "
                "NNUE работает внутри как legal/search слой. F8 — стоп.")
        else:
            self.status.set(
                "Запущено с NNUE. Ollama отключена. Автодетект доски активен. F8 — стоп.")
        if hint_mode:
            self.status.set(
                "💡 Режим подсказок (блиц-профиль): мышь НЕ трогаем, лучший ход "
                "рисуем зелёной стрелкой, прогноз ответа соперника — синей. "
                "Ходите сами. F8 — стоп.")
        try:
            self._run_mode = "HINT_ONLY" if bool(hint_mode) else "AUTO_PLAY"
            self._worker_log(f"[launcher] game mode: {self._run_mode}")
        except Exception:
            pass


        try:
            _mode_tag = "HINT_ONLY" if bool(hint_mode) else "AUTO_PLAY"
            try:
                _cur_status = str(self.status.get() or "")
            except Exception:
                _cur_status = ""
            if _mode_tag not in _cur_status:
                try:
                    self.status.set("[" + _mode_tag + "] " + _cur_status)
                except Exception:
                    pass
        except Exception:
            pass

        def _hotkey_stop(reason="F8"):
            player = self.player
            if player is None:
                return
            try:
                player.request_stop(reason)
            except Exception:
                pass
            self._worker_log(f"[hotkey] {reason} -> graceful stop requested")
            try:
                self.root.after(0, lambda: self.status.set(
                    "F8: останавливаю Screen Auto Play..."))
            except Exception:
                pass

        self.hotkey_worker = threading.Thread(
            target=install_hotkey,
            args=(self.player.stop_event, _hotkey_stop, None),
            daemon=True, name="screen-autoplay-hotkey")
        self.hotkey_worker.start()

        try:
            self.root.bind_all("<F8>",
                               lambda event: (_hotkey_stop("F8") or "break"),
                               add="+")
        except Exception:
            pass

        self.worker = threading.Thread(target=self._run_worker, daemon=True)
        self.worker.start()

    def _run_worker(self):
        try:
            rc = self.player.run() if self.player is not None else 1
        except BaseException as exc:
            import traceback as _tb
            self._worker_log(f"[screen-auto] Критическая ошибка рабочего потока: {type(exc).__name__}: {exc}")
            self._worker_log("".join(_tb.format_exception(type(exc), exc, exc.__traceback__))[-6000:])
            rc = 2
            self.root.after(0, lambda exc=exc: self.status.set(f"Ошибка Screen Auto Play: {type(exc).__name__}: {exc}"))
        self.root.after(0, lambda rc=rc: self._worker_finished(rc))

    def _worker_finished(self, rc):
        self.running = False
        self.start_btn.config(state="normal")
        self.manual_win_btn.config(state="disabled")
        try:
            if self._session_log_fh is not None:
                self._session_log_fh.flush()
                self._session_log_fh.close()
        except Exception:
            pass
        self._session_log_fh = None
        log_path = self._session_log_path
        self._session_log_path = None
        self.player = None
        if self._match_started_at is not None and self._match_finished_elapsed is None:
            self._match_finished_elapsed = max(
                0.0, time.monotonic() - float(self._match_started_at))
        self._update_match_display()
        try:
            if self._pin_before_start is not None:
                self.always_on_top_var.set(bool(self._pin_before_start))
        except Exception:
            pass
        self._pin_before_start = None
        self.show_window()
        self._apply_window_pin()
        if rc == 0:
            status = "Screen Auto Play остановлен (F8/Стоп, конец партии или безопасное завершение)."
        else:
            status = f"Screen Auto Play завершён с кодом {rc}. Проверьте терминал."
        if self._hint_engine_alive():
            status += " Независимые подсказки продолжают работать."
        self.status.set(status)
        if log_path is not None:
            self._append_terminal(f"[launcher] session finished rc={rc} log={log_path}")
        self._sync_hint_controls()
        if rc != 0 and not self._hint_engine_alive():
            run_mode = str(getattr(self, "_run_mode", "AUTO_PLAY") or "AUTO_PLAY")
            self._worker_log(
                f"[launcher] {run_mode} exited with rc={rc}; "
                "no other mode was started automatically")

    def refresh_player_style(self):
        try:
            from analysis.player_style import analyze_player_style
            directory = Path(__file__).resolve().parent / "data" / "game_library" / "games"
            profile = analyze_player_style(directory)
            self._player_style_title.set("Ваш стиль: " + profile["title"])
            self._player_style_evidence.set(profile["evidence"])
            self._player_style_share = profile["share"]
        except Exception as exc:
            self._player_style_title.set("Стиль пока не определён")
            self._player_style_evidence.set(f"Не удалось прочитать архив партий: {type(exc).__name__}")
            self._player_style_share = ""

    def copy_player_style(self):
        text = str(getattr(self, "_player_style_share", "") or "")
        if not text:
            self.refresh_player_style()
            text = str(getattr(self, "_player_style_share", "") or "")
        if not text:
            self.status.set("Профиль стиля пока нельзя скопировать: недостаточно данных.")
            return
        try:
            copy_text(self.root, text)
            self.status.set("Профиль стиля скопирован — можно прислать его для разбора.")
        except Exception as exc:
            self.status.set(f"Не удалось скопировать профиль стиля: {type(exc).__name__}")

    def toggle_move_review(self):
        from analysis.move_reviewer import MoveReviewer

        if self._review_session is not None:
            self._stop_move_review()
            return
        configured = os.environ.get("CHESS_STOCKFISH_PATH", "").strip()
        stockfish = (configured or shutil.which("stockfish") or self._find_stockfish_exe())
        if not stockfish or not Path(stockfish).is_file():
            self._review_status.set("Укажите Stockfish через CHESS_STOCKFISH_PATH")
            return
        review_dir = ScreenAutoPlayer._resolve_runtime_data_dir(
            Path(__file__).resolve().parent, hint_mode=False)
        review_path = review_dir / f"review_{os.getpid()}_{time.time_ns()}.json"
        try:
            reviewer = MoveReviewer(stockfish, overlay_path=review_path)
        except (OSError, sqlite3.Error) as exc:
            self._review_status.set(f"Не удалось открыть журнал судьи: {exc}")
            return
        self._review_overlay_proc = None
        try:
            env = dict(os.environ, CHESS_REVIEW_FILE=str(review_path),
                       CHESS_OVERLAY_PARENT_PID=str(os.getpid()))
            overlay = Path(__file__).resolve().parent / "gui" / "hint_overlay.py"
            self._review_overlay_proc = subprocess.Popen(
                [sys.executable, str(overlay), "--review"], env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self._worker_log(f"[move-review] overlay unavailable: {exc}")
        self._review_session = reviewer
        self._review_done = False
        stop = self._review_stop = threading.Event()
        side = str(self.side_var.get() or "auto")
        self._review_latest.set("— / 10")
        self._review_detail.set("")
        self._review_line.set("")
        self._review_items.clear()
        self._review_history.delete(0, "end")
        self._review_status.set("Ищу доску…")
        self._review_button.configure(text="Остановить судью")
        self._sync_hint_controls()

        def track_board():
            last_status = None
            player = None

            def review_log(message):
                nonlocal last_status
                status = None
                if message.endswith("[move-review] syncing live position"):
                    status = "Доска найдена · распознаю текущую позицию…"
                elif message.endswith("[move-review] board ready") or (
                        "[screen] Окно с доской активно" in message):
                    color = {"white": "белые", "black": "чёрные"}.get(player.side, "обе стороны")
                    status = f"Жду ваш ход · {color}"
                elif "[screen] Пауза:" in message:
                    status = "Пауза · вернитесь к окну с доской"
                elif "[move-review] queued confirmed move=" in message:
                    status = "Судья оценивает подтверждённый ход…"
                elif "[move-review] confirmed move ignored by side filter" in message:
                    status = "Ход подтверждён, но не входит в выбранную сторону судьи"
                elif "[screen-first] REJECT" in message:
                    status = "Сверяю позицию · ожидаю подтверждения доски"
                elif "[board] detected" in message:
                    status = "Доска найдена · синхронизация…"
                if status is not None and status != last_status:
                    last_status = status
                    reviewer.results.put(status)
                    try:
                        board_box = (player._input_board_box()
                                     if player is not None else None)
                        reviewer.publish_status(
                            status, board_box=board_box,
                            flipped=bool(player.flipped) if player is not None else False,
                            board_hwnd=getattr(player, "_detected_board_hwnd", None)
                            if player is not None else None)
                    except Exception as exc:
                        self._worker_log(
                            f"[move-review] overlay status update failed: "
                            f"{type(exc).__name__}: {exc}")
                    self._worker_log(f"[move-review] {status}")
            try:
                player = ScreenAutoPlayer(
                    side=side, engine_mode="stockfish", stockfish_path=stockfish,
                    auto_new_game=False, idle_mouse=False, ollama_mode="off",
                    control_window_topmost=False, move_review=reviewer, log=review_log)
                self._review_player = player
                if stop.is_set():
                    player.stop_event.set()
                result = player.run()
                if result:
                    reviewer.results.put("Наблюдение остановилось. Проверьте видимость доски.")
            except Exception as exc:
                reviewer.results.put(f"Наблюдение · {exc}")
            finally:
                self._review_player = None
                try:
                    reviewer.publish_board_hidden()
                except Exception:
                    pass
                reviewer.finish()

        self._review_thread = threading.Thread(
            target=track_board, daemon=True, name="move-review-screen")
        self._review_thread.start()
        self._review_poll_id = self.root.after(100, self._poll_move_review)

    def _stop_review_overlay(self):
        proc = getattr(self, "_review_overlay_proc", None)
        self._review_overlay_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            except OSError:
                pass

    def _stop_move_review(self):
        if getattr(self, "_review_session", None) is None:
            self._stop_review_overlay()
            return
        self._review_stop.set()
        player = self._review_player
        if player is not None:
            player.stop_event.set()
        try:
            if not self._review_session.close():
                self._worker_log("[move-review] shutdown timed out; journal retained")
        except Exception as exc:
            self._worker_log(f"[move-review] shutdown failed: {exc}")
        finally:
            self._stop_review_overlay()
        self._review_button.configure(text="Останавливаю…", state="disabled")

    def _poll_move_review(self):
        self._review_poll_id = None
        if getattr(self, "_closing", False):
            return
        reviewer = self._review_session
        if reviewer is None:
            return
        while True:
            try:
                item = reviewer.results.get_nowait()
            except queue.Empty:
                break
            if item is None:
                self._review_done = True
            elif isinstance(item, str):
                self._review_status.set(item)
                if any(token in item.lower() for token in (
                        "stockfish ·", "не удалось", "ошибка", "не заверш",
                        "не обновлено", "наблюдение остановилось")):
                    self._worker_log(f"[move-review] {item}")
                if item.startswith("Отчёт судьи сохранён:"):
                    report = Path(item.partition(":")[2].strip())
                    if report.is_file():
                        self._review_last_report = report
                        self._review_report_button.configure(state="normal")
            elif not self._review_stop.is_set():
                rating = f"{item.rating}/10 · {item.category}"
                self._worker_log(f"[move-review] {item.move} · {rating} · {item.detail}"
                                 + (f" · {item.better_line}" if item.better_line else ""))
                self._review_items.insert(0, item)
                self._review_history.insert(0, f"{item.move}    {rating}")
                self._review_history.selection_clear(0, "end")
                self._review_history.selection_set(0)
                self._review_history.see(0)
                self._show_review_selection()
                if self._review_status.get().startswith(("Stockfish", "Считаю")):
                    self._review_status.set("Ход оценён · жду следующий")
        if self._review_done or self._review_stop.is_set():
            if self._review_thread.is_alive():
                if self._review_player is not None:
                    self._review_player.stop_event.set()
            else:
                if self._review_stop.is_set():
                    self._review_status.set("Судья остановлен")
                elif not self._review_status.get().startswith(("Stockfish", "Наблюдение")):
                    self._review_status.set("Наблюдение завершено")
                reviewer.close()
                self._stop_review_overlay()
                self._review_session = None
                self.refresh_player_style()
                self._review_button.configure(text="Запустить судью", state="normal")
                self._sync_hint_controls()
                return
        self._review_poll_id = self.root.after(100, self._poll_move_review)

    def _open_live_review_report(self):
        report = getattr(self, "_review_last_report", None)
        if report is None or not Path(report).is_file():
            self._review_status.set("HTML-разбор ещё не создан")
            self._review_report_button.configure(state="disabled")
            return
        import webbrowser
        webbrowser.open(Path(report).resolve().as_uri())

    def _show_review_selection(self, _event=None):
        selection = self._review_history.curselection()
        if selection:
            item = self._review_items[selection[0]]
            self._review_latest.set(f"{item.rating}/10 · {item.category}")
            self._review_detail.set(f"{item.move} · {item.detail}")
            self._review_line.set(f"Вариант Stockfish · {item.better_line}"
                                  if item.better_line else "Сыгран первый вариант Stockfish")

    def start_hints(self):
        if self._hint_engine_alive():
            stopped = self._stop_hint_engine()
            if not stopped and self._hint_engine_alive():
                self._schedule_hint_poll()
                self.status.set("Не удалось остановить подсказки; процесс ещё работает.")
                self._sync_hint_controls()
                return
            self._stop_hint_overlay()
            self._release_hint_owner()
            self._cancel_hint_poll()
            self._worker_log("[launcher] independent hint engine stopped by user")
            self.status.set(
                "Независимые подсказки остановлены." +
                (" Автоплей продолжает работать." if self.running else ""))
            self._sync_hint_controls()
            return
        try:
            pin_before_start = bool(self.always_on_top_var.get())
        except Exception:
            pin_before_start = None
        # Окно НЕ сворачиваем: пользователь просил не закрывать/не прятать
        # окно в режиме подсказок. Только topmost-пин, позиция не меняется.
        try:
            self._apply_window_pin()
        except Exception as exc:
            try:
                if pin_before_start is not None:
                    self.always_on_top_var.set(pin_before_start)
                self.show_window()
            except Exception:
                pass
            messagebox.showerror(
                "Подсказки", f"Не удалось подготовить окно подсказок: {exc}")
            return
        if not self._acquire_hint_owner():
            self.status.set(
                "Подсказки уже запущены в другом окне программы. "
                "Используйте тот лаунчер, который их запустил.")
            self._sync_hint_controls()
            messagebox.showerror(
                "Подсказки",
                "Подсказки уже запущены в другом окне программы. "
                "Остановите их в том окне или продолжайте пользоваться им.")
            return
        try:
            self._hint_engine_restart_count = 0
            self._hint_stop_requested = False
            if not self._start_hint_engine():
                raise RuntimeError("Движок подсказок не запустился")
            if not self._start_hint_overlay():
                raise RuntimeError("Не удалось запустить оверлей подсказок")
            self._schedule_hint_poll()
            self._worker_log(
                "[launcher] independent HINT_ONLY process started; "
                f"autoplay_running={bool(self.running)}")
            self.status.set(
                "Независимые подсказки работают отдельно от автоплея. "
                "F8 или «Стоп» остановит активные режимы.")
            self._sync_hint_controls()
        except Exception as exc:
            self._stop_hint_engine()
            self._stop_hint_overlay()
            self._release_hint_owner()
            self._worker_log(
                f"[launcher-error] hint startup failed: "
                f"{type(exc).__name__}: {exc}")
            try:
                if pin_before_start is not None:
                    self.always_on_top_var.set(pin_before_start)
                self.show_window()
                self._apply_window_pin()
            except Exception:
                pass
            self.status.set(f"Подсказки не запущены: {type(exc).__name__}: {exc}")
            self._sync_hint_controls()
            messagebox.showerror(
                "Подсказки", f"Не удалось запустить режим подсказок: "
                f"{type(exc).__name__}: {exc}")
            return

    def _hint_process_environment(self):
        root = Path(__file__).resolve().parent
        autoplay_data_dir = root / "data" / "autoplay"
        data_dir = autoplay_data_dir / "hints"
        data_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["CHESS_AUTOPLAY_DATA_DIR"] = str(autoplay_data_dir)
        env["CHESS_HINT_DATA_DIR"] = str(data_dir)
        env["CHESS_ELO_DIR"] = str(data_dir)
        env["CHESS_HINT_FILE"] = str(data_dir / "hint.json")
        env["CHESS_HINT_STOP_FILE"] = str(data_dir / "stop.request")
        env["CHESS_HINT_TURN_SYNC_FILE"] = str(
            data_dir / "manual-turn-sync.request")
        env["CHESS_STOCKFISH_PONDER"] = "1"
        env["CHESS_NATIVE_ADAPTER"] = "0"
        return root, data_dir, env

    def _acquire_hint_owner(self):
        lock_file = getattr(self, "_hint_owner_lock_file", None)
        if lock_file is not None and not lock_file.closed:
            return True
        lock_file = None
        try:
            _, data_dir, _ = self._hint_process_environment()
            lock_file = open(data_dir / "hint-engine.lock", "a+b")
            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._hint_owner_lock_file = lock_file
            return True
        except Exception as exc:
            try:
                if lock_file is not None:
                    lock_file.close()
            except Exception:
                pass
            self._worker_log(
                f"[launcher-warning] hint ownership lock unavailable: "
                f"{type(exc).__name__}: {exc}")
            return False

    def _release_hint_owner(self):
        lock_file = getattr(self, "_hint_owner_lock_file", None)
        if lock_file is None:
            return
        self._hint_owner_lock_file = None
        try:
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint ownership unlock failed: "
                f"{type(exc).__name__}: {exc}")
        finally:
            try:
                lock_file.close()
            except Exception:
                pass

    def _attach_hint_geometry_cache(self, player):
        try:
            _, data_dir, _ = self._hint_process_environment()
            cache_path = data_dir / "board_geometry.json"
            player._shared_geometry_cache_path = cache_path
            self._worker_log(
                f"[launcher] shared recent hint board geometry: {cache_path}")
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint geometry reuse unavailable: "
                f"{type(exc).__name__}: {exc}")

    def _hint_command(self):
        root = Path(__file__).resolve().parent
        script = root / "screen_autoplay.py"
        spec = self._selected_model_spec()
        if not spec:
            raise ValueError("Модель не выбрана")
        selected_kind = str(spec.get("kind") or "")
        stockfish_path = spec.get("path") if selected_kind == "stockfish" else None
        if selected_kind == "nnue":
            model_path = spec.get("path")
        elif selected_kind == "stockfish":
            model_path = self._base_nnue_path or self._preferred_nnue_model()
            if not stockfish_path or not Path(stockfish_path).exists():
                raise FileNotFoundError("Stockfish не найден")
        elif selected_kind == "ollama":
            model_path = self._base_nnue_path or self._preferred_nnue_model()
        else:
            raise ValueError(f"Неизвестный тип модели: {selected_kind or '—'}")
        if selected_kind != "stockfish" and (
                not model_path or not Path(model_path).exists()):
            raise FileNotFoundError("Базовая NNUE не найдена")
        (_, _, scan, delay, _, _, _, _, _, _) = self._numeric_args()
        hint_depth = min(50, max(1, int(self.hint_depth_var.get())))
        side = str(self.side_var.get() or "auto")
        command = [
            sys.executable or "python", str(script),
            "--hint", "--blitz3", "--side", side,
            "--depth", str(hint_depth), "--movetime", "1000",
            "--scan-interval", str(scan), "--move-delay", str(delay),
            "--total-move-limit-ms", "0",
            "--analysis-mode", "fixed",
            "--autoplay-profile", "realtime",
            "--realtime-profile", str(self.realtime_profile_var.get()),
            "--think-max-s", "1.25",
            "--ollama-mode", "off",
            "--click-mode", str(self.click_mode_var.get() or "auto"),
        ]
        control_hwnd = self._tk_handle()
        if control_hwnd:
            command.extend(["--control-hwnd", str(control_hwnd)])
        if not bool(self.always_on_top_var.get()):
            command.append("--no-control-window-topmost")
        if model_path:
            command.extend(["--model", str(model_path)])
        if selected_kind == "stockfish":
            command.extend([
                "--engine", "stockfish", "--stockfish", str(stockfish_path),
                "--stockfish-threads",
                str(max(1, min(4, (os.cpu_count() or 4) // 2))),
                "--stockfish-hash", "128",
            ])
            vision_backend = os.environ.get(
                "CHESS_VISION_BACKEND", "hybrid").strip().lower()
            if vision_backend not in ("builtin", "chess-vision", "hybrid"):
                vision_backend = "hybrid"
            command.extend([
                "--vision-backend", vision_backend,
                "--chess-vision-url", os.environ.get(
                    "CHESS_VISION_URL", "ws://127.0.0.1:9001"),
            ])
        else:
            command.extend(["--engine", "native", "--vision-backend", "builtin"])
        if selected_kind == "ollama":
            command.extend([
                "--ollama-model",
                str(spec.get("ollama_model") or "gemma3:12b"),
                "--ollama-timeout", str(max(
                    2.0, float(self.ollama_timeout_var.get() or 18.0))),
                "--ollama-weight", str(min(
                    0.60, max(0.0, float(
                        self.ollama_weight_var.get() or 0.20)))),
            ])
        if bool(self.performance_var.get()):
            command.append("--performance")
        if os.environ.get("CHESS_TURBO", "0") == "1":
            command.append("--turbo")
        if os.environ.get("CHESS_HUMAN_CLICKS", "0") == "0":
            command.append("--no-human-clicks")
        if os.environ.get("CHESS_THINK_SPREAD", "0") == "0":
            command.append("--no-think-spread")
        return command

    def _start_hint_engine(self):
        if self._hint_engine_alive():
            return True
        root, _, env = self._hint_process_environment()
        stop_file = Path(env["CHESS_HINT_STOP_FILE"])
        try:
            stop_file.unlink()
        except FileNotFoundError:
            pass
        try:
            Path(env["CHESS_HINT_FILE"]).unlink()
        except FileNotFoundError:
            pass
        turn_sync_file = str(env.get("CHESS_HINT_TURN_SYNC_FILE", "") or "")
        if turn_sync_file:
            try:
                Path(turn_sync_file).unlink()
            except FileNotFoundError:
                pass
        command = self._hint_command()
        log_dir = root / "logs" / "autoplay"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{time.time_ns()}_hints.log"
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with open(log_path, "ab") as log_file:
            proc = subprocess.Popen(
                command, cwd=str(root), env=env, stdout=log_file,
                stderr=subprocess.STDOUT, creationflags=creation)
        self._hint_engine_proc = proc
        self._hint_engine_log_path = log_path
        self._hint_engine_log_offset = 0
        self._hint_engine_log_partial = b""
        self._worker_log(
            f"[launcher] independent hint engine started "
            f"pid={self._hint_engine_proc.pid} log={log_path}")
        return True

    def _drain_hint_engine_log(self, final=False):
        path = getattr(self, "_hint_engine_log_path", None)
        if path is None:
            return
        try:
            with open(path, "rb") as log_file:
                log_file.seek(int(getattr(self, "_hint_engine_log_offset", 0) or 0))
                data = log_file.read()
                self._hint_engine_log_offset = log_file.tell()
        except FileNotFoundError:
            return
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint log read failed: "
                f"{type(exc).__name__}: {exc}")
            return
        pending = bytes(getattr(self, "_hint_engine_log_partial", b"") or b"") + data
        parts = pending.split(b"\n")
        if final:
            complete = parts
            self._hint_engine_log_partial = b""
        else:
            complete = parts[:-1]
            self._hint_engine_log_partial = parts[-1]
        for raw_line in complete:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
            if line:
                self.log_queue.put("[hints] " + line)
        if final:
            self._hint_engine_log_path = None

    def _hint_engine_alive(self):
        proc = getattr(self, "_hint_engine_proc", None)
        if proc is None:
            return False
        try:
            return proc.poll() is None
        except Exception:
            return True

    def _stop_hint_engine(self):
        proc = getattr(self, "_hint_engine_proc", None)
        if proc is None:
            return False
        try:
            if proc.poll() is None:
                self._hint_stop_requested = True
                try:
                    _, _, env = self._hint_process_environment()
                    Path(env["CHESS_HINT_STOP_FILE"]).write_text(
                        "stop\n", encoding="utf-8")
                except Exception as exc:
                    self._worker_log(
                        f"[launcher-warning] hint stop request failed: "
                        f"{type(exc).__name__}: {exc}")
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        proc.kill()
                        proc.wait(timeout=0.5)
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint process stop failed: "
                f"{type(exc).__name__}: {exc}")
            return False
        self._drain_hint_engine_log(final=True)
        try:
            Path(self._hint_process_environment()[2][
                "CHESS_HINT_STOP_FILE"]).unlink(missing_ok=True)
        except Exception:
            pass
        self._hint_engine_proc = None
        return True

    def _schedule_hint_poll(self):
        if getattr(self, "_hint_engine_proc", None) is None:
            return
        if getattr(self, "_hint_poll_after_id", None) is not None:
            return
        try:
            self._hint_poll_after_id = self.root.after(
                250, self._poll_hint_engine)
        except Exception:
            self._hint_poll_after_id = None

    def _cancel_hint_poll(self):
        after_id = getattr(self, "_hint_poll_after_id", None)
        self._hint_poll_after_id = None
        if after_id is not None:
            try:
                self.root.after_cancel(after_id)
            except Exception:
                pass

    def _poll_hint_engine(self):
        self._hint_poll_after_id = None
        proc = getattr(self, "_hint_engine_proc", None)
        if proc is None:
            self._sync_hint_controls()
            return
        try:
            self._drain_hint_engine_log()
            rc = proc.poll()
        except Exception as exc:
            self._worker_log(
                f"[launcher-warning] hint process poll failed: "
                f"{type(exc).__name__}: {exc}")
            self._schedule_hint_poll()
            return
        if rc is None:
            self._poll_hint_sync_result()
            self._poll_hint_overlay()
            self._schedule_hint_poll()
            return
        self._drain_hint_engine_log(final=True)
        self._hint_sync_pending = None
        self._hint_engine_proc = None
        self._stop_hint_overlay()
        self._worker_log(f"[launcher] independent hint process finished rc={rc}")
        restart_count = int(getattr(self, "_hint_engine_restart_count", 0) or 0)
        if (rc != 0 and not bool(getattr(self, "_hint_stop_requested", False))
                and restart_count < 1):
            self._hint_engine_restart_count = restart_count + 1
            self._worker_log(
                "[launcher-warning] hint engine exited unexpectedly; "
                "restarting once")
            try:
                if not self._start_hint_engine():
                    raise RuntimeError("движок подсказок не запустился")
                if not self._start_hint_overlay():
                    raise RuntimeError("оверлей подсказок не запустился")
                self._schedule_hint_poll()
                self.status.set(
                    "Подсказки перезапущены после сбоя; повторный перезапуск "
                    "ограничен. " +
                    ("Автоплей продолжает работать." if self.running else ""))
                self._sync_hint_controls()
                return
            except Exception as exc:
                self._worker_log(
                    f"[launcher-error] hint restart failed: "
                    f"{type(exc).__name__}: {exc}")
                self._stop_hint_engine()
                self._stop_hint_overlay()
        if rc != 0:
            if bool(getattr(self, "_hint_stop_requested", False)):
                self.status.set("Независимые подсказки остановлены.")
            else:
                self.status.set(
                    f"Процесс подсказок завершился с кодом {rc}. Проверьте лог." +
                    (" Автоплей продолжает работать." if self.running else ""))
        elif not self.running:
            self.status.set("Процесс независимых подсказок завершён.")
        self._release_hint_owner()
        self._sync_hint_controls()

    def _poll_hint_overlay(self):
        proc = getattr(self, "_hint_proc", None)
        if proc is not None:
            try:
                overlay_rc = proc.poll()
            except Exception as exc:
                self._worker_log(
                    f"[launcher-warning] hint overlay poll failed: "
                    f"{type(exc).__name__}: {exc}")
                self._hint_overlay_retry_at = time.monotonic() + 5.0
                return
            if overlay_rc is None:
                self._hint_overlay_retry_at = 0.0
                return
            self._worker_log(
                f"[launcher-warning] hint overlay exited rc={overlay_rc}; "
                "restart delayed")
            self._hint_proc = None
            self._hint_overlay_retry_at = time.monotonic() + 5.0
        if time.monotonic() < float(
                getattr(self, "_hint_overlay_retry_at", 0.0) or 0.0):
            return
        if self._start_hint_overlay():
            self._hint_overlay_retry_at = 0.0
            self._worker_log("[launcher] hint overlay recovered")
            return
        self._hint_overlay_retry_at = time.monotonic() + 5.0
        if not self.running:
            self.status.set("Движок подсказок работает; оверлей повторит запуск через 5 секунд.")

    def _sync_hint_controls(self):
        active = bool(self.running or self._hint_engine_alive()
                      or getattr(self, "_review_session", None))
        hints_active = self._hint_engine_alive()
        try:
            self.hint_btn.config(
                state="normal",
                text=("💡 Стоп подсказок"
                      if self._hint_engine_alive() else "💡 Подсказки"))
        except Exception:
            pass
        try:
            self.manual_hint_turn_btn.config(
                state="normal" if hints_active else "disabled")
        except Exception:
            pass
        try:
            self.stop_btn.config(state="normal" if active else "disabled")
        except Exception:
            pass

    def request_hint_turn_sync(self):
        if not self._hint_engine_alive():
            self.status.set("Сначала запустите подсказки.")
            return False
        try:
            _, _, env = self._hint_process_environment()
            request_path = Path(env["CHESS_HINT_TURN_SYNC_FILE"])
            self._poll_hint_sync_result()
            if getattr(self, "_hint_sync_pending", None) is not None:
                return False
            request_id = uuid4().hex
            payload = {"requested_at": time.time(), "request": "sync_live_turn",
                       "request_id": request_id, "force_own_turn": True}
            hint_sync_ipc.write_message(request_path, payload)
            self._hint_sync_pending = (request_id, request_path, time.monotonic())
            self._worker_log(
                "[launcher] manual own-turn request queued for live-board resync")
            self.status.set(
                "Перепроверяю живую доску; подсказка появится после подтверждения моего хода.")
            return True
        except Exception as exc:
            self._worker_log(
                f"[launcher-error] own-turn sync request failed: "
                f"{type(exc).__name__}: {exc}")
            self.status.set(f"Не удалось запросить синхронизацию: {exc}")
            return False

    def _poll_hint_sync_result(self):
        pending = getattr(self, "_hint_sync_pending", None)
        if pending is None:
            return
        request_id, path, started = pending
        try:
            reply = hint_sync_ipc.read_message(hint_sync_ipc.response_path(path))
        except (OSError, ValueError):
            reply = {}
        if reply.get("request_id") == request_id:
            state = reply.get("status")
            messages = {
                "received": "Запрос синхронизации получен.",
                "checking": "Проверяю положение на доске…",
                "confirmed": "Синхронизация подтверждена: ваш ход.",
                "forced_own_turn": "Позиция проверена; очередь установлена на ваш ход.",
                "opponent_turn": "Синхронизация подтверждена: ход соперника.",
                "unconfirmed_turn": "Очередь хода не подтверждена.",
                "unconfirmed_position": "Позиция не подтверждена или неоднозначна.",
                "error": "Ошибка синхронизации; проверьте журнал.",
            }
            if isinstance(state, str) and state in messages:
                self.status.set(messages[state])
                if state not in hint_sync_ipc.ACTIVE:
                    self._hint_sync_pending = None
                    return
        if time.monotonic() - started >= hint_sync_ipc.TIMEOUT:
            self._hint_sync_pending = None
            self.status.set("Движок не подтвердил синхронизацию вовремя.")

    def _start_hint_overlay(self):
        try:
            self._stop_hint_overlay()
            root = Path(__file__).resolve().parent
            ov = root / "gui" / "hint_overlay.py"
            if not ov.exists():
                self._worker_log("[launcher-error] hint_overlay.py not found")
                return False
            creation = 0
            try:
                creation = subprocess.CREATE_NO_WINDOW
            except Exception:
                creation = 0
            root, _, env = self._hint_process_environment()
            env["CHESS_OVERLAY_PARENT_PID"] = str(os.getpid())
            self._hint_proc = subprocess.Popen(
                [sys.executable, str(ov)], cwd=str(root), env=env,
                creationflags=creation)
            self._worker_log(
                f"[launcher] hint overlay started pid={self._hint_proc.pid}")
            return True
        except Exception as exc:
            self._worker_log(
                f"[launcher-error] hint overlay failed: "
                f"{type(exc).__name__}: {exc}")
            return False

    def _stop_hint_overlay(self):
        try:
            proc = getattr(self, "_hint_proc", None)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=1.0)
            self._hint_proc = None
        except Exception:
            self._worker_log("[launcher-warning] hint overlay stop failed")

    def toggle_vision_debug_window(self):
        window = getattr(self, "_vision_debug_window", None)
        try:
            if window is not None and window.winfo_exists():
                window.destroy()
                self._vision_debug_window = None
                self._vision_debug_image = None
                self._vision_debug_info = None
                self._vision_debug_photo = None
                self._vision_debug_rendered_at = None
                self._vision_debug_render_size = None
                player = getattr(self, "player", None)
                if player is not None:
                    player._vision_debug_enabled = False
                    player._vision_debug_snapshot = None
                self._apply_window_pin()
                return
        except Exception:
            self._vision_debug_window = None
        try:
            window = tk.Toplevel(self.root)
            apply_desktop_theme(window)
            use_dark_caption(window)
            window.title("VISION DEBUG — Screen Recognition")
            window.geometry("1160x880")
            window.minsize(760, 600)
            window.transient(self.root)
            window.attributes("-topmost", bool(self.always_on_top_var.get()))
            window.lift()
            ttk.Label(window, text="Live screen capture with board grid and per-square recognition",
                      font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=8, pady=(8, 3))
            self._vision_debug_image = ttk.Label(
                window, anchor="center", background="#151515", foreground="#aaa69e")
            self._vision_debug_image.pack(fill="both", expand=True, padx=8, pady=4)
            self._vision_debug_info = scrolledtext.ScrolledText(
                window, height=14, wrap="none", font=("Consolas", 9), state="disabled")
            style_scrolled_text(self._vision_debug_info)
            self._vision_debug_info.pack(fill="x", padx=8, pady=(2, 8))
            self._vision_debug_window = window
            player = getattr(self, "player", None)
            if player is not None:
                player._vision_debug_enabled = True
                player._vision_debug_snapshot = None
            window.protocol("WM_DELETE_WINDOW", self.toggle_vision_debug_window)
            self._refresh_vision_debug_window()
        except Exception:
            self._vision_debug_window = None
            self._vision_debug_image = None
            self._vision_debug_info = None

    def _refresh_vision_debug_window(self):
        window = getattr(self, "_vision_debug_window", None)
        try:
            if window is None or not window.winfo_exists():
                return
            player = getattr(self, "player", None)
            snapshot = getattr(player, "_vision_debug_snapshot", None) if player else None
            if not isinstance(snapshot, dict):
                self._vision_debug_image.configure(
                    image="", text="Waiting for a fresh screen frame…",
                    font=("Segoe UI", 14), foreground="#aaa69e",
                    background="#151515")
                self._vision_debug_photo = None
                self._set_vision_debug_text(
                    "Source: screen capture\n"
                    "State: waiting for a fresh frame\n"
                    "Start Screen Auto Play to capture a board. This window does not send input.")
            else:
                self._render_vision_debug_snapshot(snapshot)
            window.after(250, self._refresh_vision_debug_window)
        except tk.TclError:
            pass
        except Exception:
            try:
                window.after(500, self._refresh_vision_debug_window)
            except Exception:
                pass

    def _set_vision_debug_text(self, value):
        widget = getattr(self, "_vision_debug_info", None)
        if widget is None:
            return
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", value)
        widget.configure(state="disabled")

    def _render_vision_debug_snapshot(self, snapshot):
        import cv2 as _cv2
        import numpy as _np
        frame = _np.asarray(snapshot.get("frame"))
        if frame.ndim == 2:
            bgr = _cv2.cvtColor(frame.astype(_np.uint8), _cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] >= 3:
            bgr = frame[:, :, :3].astype(_np.uint8, copy=True)
        else:
            self._set_vision_debug_text("Source: screen capture\nState: invalid frame shape")
            return
        frame_height, frame_width = bgr.shape[:2]
        target_width = max(640, int(self._vision_debug_image.winfo_width()) - 16)
        target_height = max(360, int(self._vision_debug_image.winfo_height()) - 16)
        scale = min(target_width / max(1, frame_width),
                    target_height / max(1, frame_height), 1.0)
        display_width = max(1, int(round(frame_width * scale)))
        display_height = max(1, int(round(frame_height * scale)))
        rendered_at = snapshot.get("captured_at")
        render_size = (display_width, display_height)
        if (rendered_at == getattr(self, "_vision_debug_rendered_at", None)
                and render_size == getattr(self, "_vision_debug_render_size", None)):
            self._update_vision_debug_text(snapshot)
            return
        image = _cv2.resize(bgr, render_size, interpolation=_cv2.INTER_AREA)
        geometry = snapshot.get("geometry")
        mismatch_reasons = list(snapshot.get("mismatch_reasons") or [])
        try:
            left = int(round(float(geometry.left) * scale))
            top = int(round(float(geometry.top) * scale))
            size = int(round(float(geometry.size) * scale))
            if (left < 0 or top < 0 or size < 8
                    or left + size > display_width or top + size > display_height):
                raise ValueError("board-geometry-outside-frame")
            cell_size = size / 8.0
            by_visual = {(int(cell["row"]), int(cell["col"])): cell
                         for cell in snapshot.get("cells") or []}
            for edge in range(9):
                x = int(round(left + edge * cell_size))
                y = int(round(top + edge * cell_size))
                _cv2.line(image, (x, top), (x, top + size), (0, 220, 255), 2,
                          _cv2.LINE_AA)
                _cv2.line(image, (left, y), (left + size, y), (0, 220, 255), 2,
                          _cv2.LINE_AA)
            for row in range(8):
                for col in range(8):
                    cell = by_visual.get((row, col))
                    if cell is None:
                        continue
                    x1 = int(round(left + col * cell_size))
                    y1 = int(round(top + row * cell_size))
                    x2 = int(round(left + (col + 1) * cell_size))
                    label = str(cell.get("label") or "unknown")
                    symbol = "." if label == "empty" else "?" if label == "unknown" else label
                    percent = int(round(100 * float(cell.get("confidence", 0.0))))
                    marker = "+" if cell.get("confirmed") else "?"
                    text = f"{cell.get('square')} {symbol} {percent}%{marker}"
                    color = ((70, 255, 100) if cell.get("confirmed")
                             else (0, 220, 255))
                    band_bottom = min(y1 + 19, int(round(top + (row + 1) * cell_size)))
                    _cv2.rectangle(image, (x1 + 2, y1 + 2),
                                   (max(x1 + 3, x2 - 2), max(y1 + 3, band_bottom)),
                                   (20, 20, 20), -1)
                    font_scale = max(0.22, min(0.42, cell_size / 140.0))
                    _cv2.putText(image, text, (x1 + 4, y1 + 15),
                                 _cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                                 color, 1, _cv2.LINE_AA)
        except Exception as exc:
            mismatch_reasons.append(str(exc))
        rgb = _cv2.cvtColor(image, _cv2.COLOR_BGR2RGB)
        ok, encoded = _cv2.imencode(".png", rgb)
        if ok:
            self._vision_debug_photo = tk.PhotoImage(
                data=base64.b64encode(encoded.tobytes()).decode("ascii"))
            self._vision_debug_image.configure(image=self._vision_debug_photo, text="")
        self._vision_debug_rendered_at = rendered_at
        self._vision_debug_render_size = render_size
        snapshot["mismatch_reasons"] = mismatch_reasons
        self._update_vision_debug_text(snapshot)

    def _update_vision_debug_text(self, snapshot):
        captured_at = float(snapshot.get("captured_at", 0.0) or 0.0)
        age_ms = max(0, int((time.monotonic() - captured_at) * 1000))
        turn = "white" if snapshot.get("turn") else "black"
        orientation = "flipped" if snapshot.get("flipped") else "normal"
        orientation_state = "confirmed" if snapshot.get("orientation_confirmed") else "candidate"
        recognized_fen = snapshot.get("fen") or "NOT CONFIRMED"
        lines = [
            f"Source: live screen capture | age={age_ms} ms",
            f"Side: {snapshot.get('side')} | side-to-move hypothesis: {turn}",
            f"Orientation: {orientation} ({orientation_state}) | vision={snapshot.get('method')} confidence={snapshot.get('confidence', 0.0):.3f}",
            f"Recognized FEN: {recognized_fen}",
            f"Internal FEN: {snapshot.get('internal_fen') or '—'}",
            "Mismatch reasons: " + ("; ".join(snapshot.get("mismatch_reasons") or []) or "none"),
            "Cells: coordinate, label, confidence, stable frames, confirmation, ambiguity",
        ]
        for cell in snapshot.get("cells") or []:
            ambiguity = cell.get("ambiguity_reason") or "—"
            lines.append(
                f"{cell.get('square'):>2}  {cell.get('label'):<7} "
                f"{float(cell.get('confidence', 0.0)):.3f}  "
                f"stable={int(cell.get('stable_frames', 0) or 0)}  "
                f"confirmed={bool(cell.get('confirmed'))}  {ambiguity}")
        self._set_vision_debug_text("\n".join(lines))

    def toggle_board_window(self):
        try:
            win = getattr(self, "_board_win", None)
            if win is not None:
                try:
                    if int(win.winfo_exists()):
                        win.destroy()
                except Exception:
                    pass
                self._board_win = None
                self._board_vars = None
                self._board_canvas = None
                return
        except Exception:
            pass
        try:
            win = tk.Toplevel(self.root)
            apply_desktop_theme(win)
            use_dark_caption(win)
            win.title("Внутренняя доска — REAL vs INTERNAL")
            win.configure(background="#151515")
            win.geometry("560x860")
            if not hasattr(self, "_board_flip_view"):
                self._board_flip_view = False
            top = ttk.Frame(win)
            top.pack(fill="x", padx=8, pady=4)
            ttk.Button(top, text="Перевернуть", command=self._board_flip_toggle).pack(side="left")
            ttk.Button(top, text="Закрыть", command=self.toggle_board_window).pack(side="right")
            canvas = tk.Canvas(win, width=480, height=480, background="#151515",
                               highlightthickness=1, highlightbackground="#383838")
            canvas.pack(padx=8, pady=4)
            self._board_canvas = canvas
            names = ("move", "turn", "fen", "sync", "rev", "div", "check",
                     "events", "cycle", "pgn", "source", "native", "latency", "diff",
                     "phase", "site_opp")
            vars_ = {}
            for key in names:
                var = tk.StringVar(value="—")
                vars_[key] = var
                row = ttk.Frame(win)
                row.pack(fill="x", padx=8, pady=1)
                ttk.Label(row, text=key + ":", width=7, foreground="#aaa69e").pack(side="left")
                ttk.Label(row, textvariable=var, anchor="w", justify="left",
                          wraplength=460, font=("Consolas", 9)).pack(side="left", fill="x", expand=True)
            self._board_win = win
            self._board_vars = vars_
            try:
                win.protocol("WM_DELETE_WINDOW", self.toggle_board_window)
            except Exception:
                pass
            self._refresh_board_window()
        except Exception:
            pass

    def _board_flip_toggle(self):
        try:
            self._board_flip_view = not bool(getattr(self, "_board_flip_view", False))
        except Exception:
            pass
        try:
            self._refresh_board_window()
        except Exception:
            pass

    def _gather_board_data(self):
        try:
            player = getattr(self, "player", None)
            manager = getattr(player, "internal_board", None) if player is not None else None
            snap = dict(manager.snapshot()) if manager is not None else {}
        except Exception:
            snap = {}
            manager = None
            player = getattr(self, "player", None)
        native = {}
        try:
            ad = getattr(player, "_native_adapter_obj", None) if player is not None else None
            st = getattr(ad, "_last", None) if ad is not None else None
            if isinstance(st, dict) and st.get("fen"):
                native = dict(st)
        except Exception:
            native = {}
        screen_fen = ""
        try:
            screen_fen = player.board.fen() if player is not None and getattr(player, "board", None) is not None else ""
        except Exception:
            screen_fen = ""
        real_fen = str(native.get("fen") or "") if native else screen_fen
        real_source = "NATIVE" if native else "SCREEN"
        internal_fen = str(snap.get("fen") or "")
        diff = []
        cause = ""
        try:
            import chess as _ch
            rb = _ch.Board(real_fen) if real_fen else None
            ib = _ch.Board(internal_fen) if internal_fen else None
            if rb is not None and ib is not None:
                for sq in _ch.SQUARES:
                    if rb.piece_at(sq) != ib.piece_at(sq):
                        diff.append(sq)
                if diff and native:
                    try:
                        nat = float(native.get("at", 0.0) or 0.0)
                        iat = float(snap.get("at", 0.0) or 0.0)
                        cause = "NATIVE новее" if nat >= iat else "INTERNAL новее"
                    except Exception:
                        cause = "расхождение"
                elif diff:
                    cause = "экран vs internal"
        except Exception:
            pass
        opp = {}
        try:
            ad = getattr(player, "_native_adapter_obj", None) if player is not None else None
            if ad is not None:
                try:
                    opp = dict(ad.opponent_status() or {})
                except Exception:
                    opp = {}
        except Exception:
            opp = {}
        phase = "—"
        try:
            own = {}
            try:
                if player is not None:
                    own = player.turn_ownership() or {}
            except Exception:
                own = {}
            mode = str(getattr(player, "game_mode", "") or "") if player is not None else ""
            state = str(getattr(player, "state", "") or "") if player is not None else ""
            if isinstance(own, dict) and own.get("expect") == "GAME_OVER":
                phase = "GAME_OVER"
            elif mode == "HINT_ONLY":
                try:
                    sess = player._hint_session() if player is not None else {}
                    phase = "HINT " + str((sess or {}).get("state") or "—")
                except Exception:
                    phase = "HINT"
            elif mode == "OBSERVE_ONLY":
                phase = "OBSERVE"
            elif state in ("EXECUTE_MOVE", "REALTIME_INPUT", "REALTIME_VERIFY"):
                phase = "AUTO_MOVING"
            elif isinstance(own, dict) and own.get("expect") == "THINK":
                phase = "AUTO_THINKING"
            elif isinstance(own, dict) and (own.get("sync_status") in ("UNCERTAIN", "RESYNC_REQUIRED")
                                            or own.get("expect") == "HOLD_RESYNC"):
                phase = "SYNCING"
            else:
                tasks = (opp.get("tasks") or []) if isinstance(opp, dict) else []
                running = [t for t in tasks if isinstance(t, dict)
                           and t.get("state") in ("queued", "running", "retry")]
                if running:
                    phase = "SITE_OPPONENT_THINKING"
                else:
                    phase = "WAITING_SITE_OPPONENT"
        except Exception:
            pass
        return {"snap": snap, "native": native, "screen_fen": screen_fen,
                "real_fen": real_fen, "real_source": real_source,
                "internal_fen": internal_fen, "diff": diff, "cause": cause,
                "player": player, "manager": manager, "opp": opp,
                "phase": phase}

    def _draw_board_canvas(self, board_fen, last_uci=None, diff=(), flipped=False):
        try:
            canvas = getattr(self, "_board_canvas", None)
            if canvas is None:
                return
            try:
                if not int(canvas.winfo_exists()):
                    return
            except Exception:
                return
            import chess as _ch
            if not str(board_fen or "").strip():
                size = max(200, min(int(canvas.winfo_width() or 480),
                                    int(canvas.winfo_height() or 480)))
                canvas.delete("all")
                cell = size / 8.0
                for rank in range(8):
                    for file in range(8):
                        x0, y0 = file * cell, rank * cell
                        fill = "#d5bd91" if (rank + file) % 2 else "#76573f"
                        canvas.create_rectangle(x0, y0, x0 + cell, y0 + cell,
                                                fill=fill, outline="")
                canvas.create_text(size / 2, size / 2,
                                   text="Нет подтверждённой позиции",
                                   fill="#efede8", font=("Segoe UI", 13, "bold"),
                                   justify="center")
                return
            board = _ch.Board(board_fen)
            glyphs = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟",
                      "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
            try:
                size = int(min(canvas.winfo_width(), canvas.winfo_height()) or 480)
            except Exception:
                size = 480
            if size < 200:
                size = 480
            sq = size / 8.0
            canvas.delete("all")
            last_sqs = set()
            try:
                if last_uci:
                    mv = _ch.Move.from_uci(str(last_uci))
                    last_sqs = {mv.from_square, mv.to_square}
            except Exception:
                pass
            check_sq = None
            try:
                if board.is_check():
                    king = board.king(board.turn)
                    if king is not None:
                        check_sq = int(king)
            except Exception:
                pass
            diffset = set(diff or [])
            for rank in range(8):
                for file in range(8):
                    disp_rank = 7 - rank if not flipped else rank
                    disp_file = file if not flipped else 7 - file
                    x0, y0 = disp_file * sq, disp_rank * sq
                    light = (rank + file) % 2 == 1
                    fill = "#d5bd91" if light else "#76573f"
                    canvas.create_rectangle(x0, y0, x0 + sq, y0 + sq,
                                            fill=fill, outline="")
                    sqid = _ch.square(file, rank)
                    if sqid in diffset:
                        canvas.create_rectangle(x0 + 2, y0 + 2, x0 + sq - 2, y0 + sq - 2,
                                                outline="#ff2222", width=3)
                    elif sqid in last_sqs:
                        canvas.create_rectangle(x0 + 2, y0 + 2, x0 + sq - 2, y0 + sq - 2,
                                                outline="#ffee00", width=3)
                    if sqid == check_sq:
                        canvas.create_oval(x0 + 4, y0 + 4, x0 + sq - 4, y0 + sq - 4,
                                           outline="#ff2222", width=3)
                    try:
                        piece = board.piece_at(sqid)
                    except Exception:
                        piece = None
                    if piece is not None:
                        try:
                            sym = piece.symbol()
                            g = glyphs.get(sym, "?")
                            color = "#ffffff" if piece.color == _ch.WHITE else "#111111"
                            canvas.create_text(x0 + sq / 2, y0 + sq / 2, text=g,
                                               font=("Segoe UI Symbol", int(sq * 0.62)),
                                               fill=color)
                        except Exception:
                            pass
            try:
                files = "abcdefgh" if not flipped else "hgfedcba"
                for i, ch in enumerate(files):
                    canvas.create_text(i * sq + 6, size - 8, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                    canvas.create_text(i * sq + 6, 8, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                ranks = "87654321" if not flipped else "12345678"
                for i, ch in enumerate(ranks):
                    canvas.create_text(8, i * sq + 6, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                    canvas.create_text(size - 8, i * sq + 6, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
            except Exception:
                pass
        except Exception:
            pass

    def _refresh_board_window(self):
        try:
            win = getattr(self, "_board_win", None)
            vars_ = getattr(self, "_board_vars", None)
            if win is None or vars_ is None:
                return
            try:
                alive = int(win.winfo_exists())
            except Exception:
                return
            if not alive:
                return
            glyphs = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟",
                      "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
            player = getattr(self, "player", None)
            snap = {}
            ssnap = {}
            cycle = "—"
            pgn = ""
            try:
                manager = getattr(player, "internal_board", None) if player is not None else None
                snap = dict(manager.snapshot()) if manager is not None else {}
            except Exception:
                snap = {}
            try:
                controller = getattr(player, "_realtime_controller", None) if player is not None else None
                sync = getattr(controller, "synchronizer", None) if controller is not None else None
                ssnap = dict(sync.snapshot()) if sync is not None else {}
            except Exception:
                ssnap = {}
            try:
                data = self._gather_board_data()
            except Exception:
                data = {}
            try:
                state = getattr(player, "state", None) if player is not None else None
                proven = bool(getattr(player, "_gameover_proven", False)) if player is not None else False
                clicked = bool(getattr(player, "_new_game_button_clicked_event", None).is_set()) \
                    if player is not None and getattr(player, "_new_game_button_clicked_event", None) is not None else False
                cycle = GameStateController.lifecycle(state, proven, clicked, False,
                                                     False, state == "STOPPED")
            except Exception:
                cycle = "—"
            try:
                self._draw_board_canvas(
                    str((data.get("internal_fen") or snap.get("fen")) or ""),
                    last_uci=snap.get("last_move"),
                    diff=data.get("diff") or (),
                    flipped=bool(getattr(self, "_board_flip_view", False)))
            except Exception:
                pass
            grid = "—"
            try:
                placement = str(snap.get("fen", "") or "").split(" ")[0]
                rows = placement.split("/") if placement else []
                flipped = bool(getattr(player, "flipped", False)) if player is not None else False
                if len(rows) == 8:
                    if flipped:
                        rows = rows[::-1]
                    out = []
                    for row in rows:
                        line = ""
                        for ch in row:
                            if ch.isdigit():
                                line += "·" * int(ch)
                            else:
                                piece = glyphs.get(ch, "?")
                                line += piece.upper() if ch.isupper() else piece.lower()
                        out.append(line)
                    grid = "\n".join(out)
            except Exception:
                grid = "—"
            try:
                pgn_full = manager.to_pgn() if manager is not None else ""
                pgn = pgn_full[-160:] if len(pgn_full) > 160 else pgn_full
            except Exception:
                pgn = ""
            try:
                native = data.get("native") or {}
                nat_age = -1.0
                try:
                    _nat_at = float(native.get("at", 0.0) or 0.0)
                    nat_age = time.monotonic() - _nat_at if _nat_at > 0 else -1.0
                except Exception:
                    nat_age = -1.0
                if native and native.get("fen"):
                    native_txt = ("connected srv_rev=%s sess=%s %s" % (
                        native.get("server_revision", native.get("revision", "?")),
                        str(native.get("session_token") or "")[:8] or "—",
                        "live" if 0 <= nat_age <= 3.0 else "STALE"))
                else:
                    native_txt = "unavailable (SCREEN)"
            except Exception:
                native_txt = "—"
                nat_age = -1.0
            try:
                lat = getattr(player, "latency", None) if player is not None else None
                lat = dict(lat or {}) if isinstance(lat, dict) else {}
                latency_txt = "native_poll=%sмс hint_detect=%sмс" % (
                    lat.get("native_poll_ms", "—"), lat.get("hint_detect_ms", "—"))
            except Exception:
                latency_txt = "—"
            try:
                diff = data.get("diff") or []
                if diff:
                    try:
                        import chess as _ch2
                        names = sorted(_ch2.square_name(int(s)) for s in diff[:12])
                    except Exception:
                        names = []
                    diff_txt = "РАСХОЖДЕНИЕ %d (%s) %s" % (
                        len(diff), ",".join(names), data.get("cause") or "")
                else:
                    diff_txt = "совпадают" if data.get("internal_fen") else "—"
            except Exception:
                diff_txt = "—"
            try:
                _cell_age = -1.0
                try:
                    _at = float(snap.get("at", 0.0) or 0.0)
                    _cell_age = time.monotonic() - _at if _at > 0 else -1.0
                except Exception:
                    _cell_age = -1.0
                _stale = _cell_age < 0 or _cell_age > 3.0
            except Exception:
                _stale = False
                _cell_age = -1.0
            try:
                src_txt = str(data.get("real_source") or "—")
                if not data.get("internal_fen"):
                    src_txt = "DISCONNECTED"
                elif _stale:
                    src_txt += " STALE"
            except Exception:
                src_txt = "—"
            try:
                check_age = time.monotonic() - float(ssnap.get("last_check_at", 0.0) or 0.0)
                if float(ssnap.get("last_check_at", 0.0) or 0.0) <= 0:
                    check_age = -1.0
            except Exception:
                check_age = -1.0
            try:
                opp = data.get("opp") or {}
                armed = opp.get("armed") or {} if isinstance(opp, dict) else {}
                tasks = opp.get("tasks") or [] if isinstance(opp, dict) else []
                if isinstance(opp, dict) and opp.get("opponent_scheduler_armed"):
                    parts = ["armed=%s game=%s trig_rev=%s job=%s/%s" % (
                        opp.get("armed_color", armed.get("color", "?")),
                        opp.get("armed_game_id", "?"),
                        opp.get("trigger_revision", "?"),
                        opp.get("job_id", "?"), opp.get("job_status", "?"))]
                    for t in tasks:
                        if not isinstance(t, dict):
                            continue
                        age = ""
                        try:
                            base = t.get("started_at") or t.get("queued_at") or 0.0
                            age = " %.0fs" % max(0.0, time.monotonic() - float(base))
                        except Exception:
                            pass
                        parts.append("%s%s%s" % (
                            t.get("state", "?"), age,
                            (" err=" + str(t.get("failure_reason") or t.get("error") or "")) if (t.get("error") or t.get("failure_reason")) else ""))
                    site_opp_txt = "соперник сайта: " + " | ".join(parts)
                elif armed:
                    parts = ["armed=%s" % armed.get("color", "?")]
                    for t in tasks:
                        if not isinstance(t, dict):
                            continue
                        age = ""
                        try:
                            base = t.get("started_at") or t.get("queued_at") or 0.0
                            age = " %.0fs" % max(0.0, time.monotonic() - float(base))
                        except Exception:
                            pass
                        parts.append("%s%s%s" % (
                            t.get("state", "?"), age,
                            (" err=" + str(t.get("error") or "")) if t.get("error") else ""))
                    site_opp_txt = "соперник сайта: " + " | ".join(parts)
                else:
                    site_opp_txt = "соперник сайта: не запланирован"
            except Exception:
                site_opp_txt = "—"
            values = {
                "grid": grid,
                "move": str(snap.get("last_move") or "—") + " / " + str(snap.get("last_origin") or "—"),
                "turn": "white" if snap.get("turn") else ("black" if snap.get("turn") is False else "—"),
                "fen": str(snap.get("fen") or "—"),
                "sync": str(ssnap.get("state") or "—") + " conf=" + str(ssnap.get("confidence", "—")),
                "rev": "local_rev=" + str(snap.get("revision", "—")) + " srv_rev=" + str((data.get("native") or {}).get("server_revision", (data.get("native") or {}).get("revision", "—"))) + " game=" + str(snap.get("game_id") or "—") + " ply=" + str(snap.get("ply", "—")) + (" STALE" if _stale else " live"),
                "div": str(ssnap.get("last_divergence") or "—"),
                "check": ("%.1fs ago" % check_age) if check_age >= 0 else "—",
                "events": "confirmed=" + str(ssnap.get("confirmed", "—")) + " unconfirmed=" + str(ssnap.get("unconfirmed", "—")),
                "cycle": str(cycle),
                "pgn": pgn or "—",
                "source": src_txt,
                "native": native_txt,
                "latency": latency_txt,
                "diff": diff_txt,
                "phase": str(data.get("phase") or "—"),
                "site_opp": site_opp_txt,
            }
            for key, var in vars_.items():
                try:
                    var.set(values.get(key, "—"))
                except Exception:
                    pass
            try:
                self.root.after(500, self._refresh_board_window)
            except Exception:
                pass
        except Exception:
            pass

    def _close_overlay_windows_for_pid(self, pid):
        if os.name != "nt":
            return False
        try:
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            user32.GetWindowThreadProcessId.argtypes = [
                wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD
            user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                            wintypes.WPARAM, wintypes.LPARAM]
            user32.PostMessageW.restype = wintypes.BOOL
            callback_type = ctypes.WINFUNCTYPE(
                wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            posted = []

            def close_window(hwnd, _lparam):
                window_pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_pid))
                if int(window_pid.value) == int(pid):
                    posted.append(bool(user32.PostMessageW(
                        hwnd, 0x0010, 0, 0)))
                return True

            callback = callback_type(close_window)
            user32.EnumWindows(callback, 0)
            return any(posted)
        except (AttributeError, OSError, TypeError, ValueError):
            return False

    def _cleanup_stale_overlay_processes(self):
        if os.name != "nt":
            return 0
        try:
            import psutil
        except ImportError:
            self._worker_log(
                "[overlay] stale-process scan unavailable: psutil not installed")
            return 0
        root = Path(__file__).resolve().parent
        overlay_path = os.path.normcase(str(root / "gui" / "hint_overlay.py"))
        launcher_path = os.path.normcase(str(root / "chess_ai_pro_launcher.py"))
        closed = 0
        for process in psutil.process_iter(("pid", "ppid", "cmdline")):
            try:
                info = process.info
                command = list(info.get("cmdline") or [])
                if len(command) < 2 or int(info.get("pid") or 0) == os.getpid():
                    continue
                script = os.path.normcase(str(Path(command[1]).resolve()))
                if script != overlay_path:
                    continue
                parent_is_launcher = False
                parent_pid = int(info.get("ppid") or 0)
                if parent_pid > 0:
                    try:
                        parent_command = psutil.Process(parent_pid).cmdline()
                        parent_is_launcher = any(
                            os.path.normcase(str(Path(arg).resolve())) == launcher_path
                            for arg in parent_command[1:])
                    except (psutil.NoSuchProcess, psutil.AccessDenied,
                            OSError, ValueError):
                        parent_is_launcher = False
                if parent_is_launcher:
                    continue
                if not self._close_overlay_windows_for_pid(process.pid):
                    continue
                try:
                    process.wait(timeout=1.5)
                    closed += 1
                    self._worker_log(
                        f"[overlay] stale window closed pid={process.pid}")
                except psutil.TimeoutExpired:
                    self._worker_log(
                        f"[overlay-warning] close requested but process remains pid={process.pid}")
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError,
                    TypeError, ValueError):
                continue
        return closed

    def clear_all_overlays(self):
        try:
            self.stop()
        except Exception as exc:
            self._worker_log(
                f"[overlay-warning] stop before clear failed: {type(exc).__name__}")
        self._cancel_hint_poll()
        self._stop_hint_overlay()
        self._stop_review_overlay()
        closed = self._cleanup_stale_overlay_processes()
        try:
            _, _, env = self._hint_process_environment()
            paths = [env.get("CHESS_HINT_FILE"), env.get("CHESS_HINT_STOP_FILE"),
                     env.get("CHESS_HINT_TURN_SYNC_FILE")]
            sync_path = env.get("CHESS_HINT_TURN_SYNC_FILE")
            if sync_path:
                paths.append(str(hint_sync_ipc.response_path(Path(sync_path))))
            for value in paths:
                if value:
                    Path(value).unlink(missing_ok=True)
        except (OSError, ValueError, TypeError) as exc:
            self._worker_log(
                f"[overlay-warning] hint-state cleanup failed: {type(exc).__name__}")
        self._worker_log(
            f"[overlay] all overlays cleared; stale windows closed={closed}")
        try:
            self.status.set("Оверлеи удалены; автоигра, подсказки и судья остановлены.")
        except Exception:
            pass
        self._sync_hint_controls()

    def stop(self):
        self._stop_move_review()
        hint_was_active = self._hint_engine_alive()
        self._hard_stop_player("Stop")
        hint_stopped = self._stop_hint_engine()
        if hint_stopped or not self._hint_engine_alive():
            self._stop_hint_overlay()
            self._release_hint_owner()
            self._cancel_hint_poll()
        else:
            self._schedule_hint_poll()
        self._sync_hint_controls()
        if hint_was_active and not self.running:
            self.status.set(
                "Независимые подсказки остановлены."
                if hint_stopped else
                "Не удалось остановить независимые подсказки; процесс ещё работает.")

    def record_manual_win(self):
        player = self.player
        if not self.running or player is None:
            self.status.set("Нет активной партии для ручного учёта победы.")
            return
        try:
            accepted = bool(player.request_manual_result("win"))
        except Exception as exc:
            self._worker_log(
                f"[game-end] manual win request failed: {type(exc).__name__}: {exc}")
            accepted = False
        if accepted:
            self.status.set(
                "Ручная победа принята: завершаю партию, записываю результат и ELO.")
        else:
            self.status.set(
                "Победа не засчитана: дождитесь распознавания активной доски "
                "или проверьте, не завершена ли партия уже.")

    def _vision_port(self):
        try:
            return int(os.environ.get("CHESS_VISION_PORT", "9001") or 9001)
        except Exception:
            return 9001

    def _vision_alive(self):
        try:
            import socket as _sock
            port = self._vision_port()
            s = _sock.create_connection(("127.0.0.1", port), timeout=0.3)
            try:
                s.close()
            except Exception:
                pass
            return True
        except Exception:
            return False

    def _ensure_vision_server(self):
        """Start the vision WS server if nothing listens on its port.

        Returns True when the port is reachable afterwards. No popups —
        the caller decides how to report.
        """
        try:
            proc = getattr(self, "vision_proc", None)
            if proc is not None and proc.poll() is None and self._vision_alive():
                return True, "already running"
        except Exception:
            pass
        if self._vision_alive():
            return True, "external server already listening"
        try:
            import sys as _sys
            root = Path(__file__).resolve().parent
            srv = root / "tools" / "chess_vision_server.py"
            if not srv.exists():
                return False, "chess_vision_server.py not found"
            env = dict(os.environ)
            creation = 0
            try:
                creation = subprocess.CREATE_NO_WINDOW
            except Exception:
                creation = 0
            _vlog_path = root / "logs" / "autoplay" / "vision_server.log"
            try:
                _vlog_path.parent.mkdir(parents=True, exist_ok=True)
                _vlog = open(_vlog_path, "ab")
            except Exception:
                _vlog = None
            proc = subprocess.Popen(
                [_sys.executable or "python", "-m", "tools.chess_vision_server",
                 "--port", str(self._vision_port()),
                 "--key", str(env.get("CHESS_VISION_KEY", "chess_secret_2024"))],
                cwd=str(root), env=env,
                stdout=_vlog, stderr=subprocess.STDOUT,
                creationflags=creation)
            if _vlog is not None:
                _vlog.close()
            self.vision_proc = proc
            for _ in range(20):
                time.sleep(0.25)
                if self._vision_alive():
                    return True, f"started pid={proc.pid}"
                try:
                    if proc.poll() is not None:
                        detail = f"server exited code={proc.poll()}"
                        try:
                            lines = _vlog_path.read_text(
                                encoding="utf-8", errors="replace").splitlines()
                            useful = [line for line in lines[-30:]
                                      if line.strip()]
                            if useful:
                                detail += "; " + " | ".join(useful[-4:])[-900:]
                        except Exception:
                            pass
                        return False, detail
                except Exception:
                    pass
            return False, "server did not open the port in 5s"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def start_vision_server(self):
        try:
            proc = getattr(self, "vision_proc", None)
            if proc is not None and proc.poll() is None:
                self._append_terminal("[launcher] vision WS server already running "
                                      f"(pid={proc.pid})")
                return
        except Exception:
            pass
        ok, detail = self._ensure_vision_server()
        if ok:
            self._append_terminal(f"[launcher] vision WS server OK ({detail}, "
                                  f"ws://127.0.0.1:{self._vision_port()}); "
                                  f"hybrid backend will pick it up within ~30s")
        else:
            messagebox.showerror("Vision WS", f"failed to start: {detail}")

    def show_window(self):
        self.root.deiconify()
        self.root.state("normal")
        self.root.lift()
        self._apply_window_pin()
        try:
            self.root.focus_force()
        except Exception:
            pass

    def _handle_sigint(self, signum, frame):
        self._stop_from_ctrl_c()

    def on_close(self):
        if getattr(self, "_closing", False):
            return
        self._closing = True
        review_poll = getattr(self, "_review_poll_id", None)
        if review_poll is not None:
            try:
                self.root.after_cancel(review_poll)
            except tk.TclError:
                pass
            self._review_poll_id = None
        try:
            self._stop_move_review()
        except Exception as exc:
            self._worker_log(f"[move-review] GUI shutdown: {exc}")
        review_thread = getattr(self, "_review_thread", None)
        if review_thread is not None and review_thread.is_alive():
            review_thread.join(timeout=2.0)
        self._stop_review_overlay()
        try:
            self._save_launcher_settings()
        except Exception:
            pass
        try:
            if self._previous_sigint is not None:
                signal.signal(signal.SIGINT, self._previous_sigint)
        except (ValueError, OSError):
            pass


        try:
            if self.player is not None and hasattr(self.player,
                                                   "request_stop"):
                self.player.request_stop("close")
        except Exception:
            pass
        try:
            self._stop_hint_engine()
            self._cancel_hint_poll()
        except Exception:
            pass
        try:
            self._stop_hint_overlay()
        except Exception:
            pass
        worker = self.worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        try:
            if self._session_log_fh is not None:
                self._session_log_fh.flush()
                self._session_log_fh.close()
        except Exception:
            pass
        self._session_log_fh = None
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ScreenAutoLauncher(root)
    root.mainloop()
                      wraplength=460, font=("Consolas", 9)).pack(side="left", fill="x", expand=True)
            self._board_win = win
            self._board_vars = vars_
            try:
                win.protocol("WM_DELETE_WINDOW", self.toggle_board_window)
            except Exception:
                pass
            self._refresh_board_window()
        except Exception:
            pass

    def _board_flip_toggle(self):
        try:
            self._board_flip_view = not bool(getattr(self, "_board_flip_view", False))
        except Exception:
            pass
        try:
            self._refresh_board_window()
        except Exception:
            pass

    def _gather_board_data(self):
        try:
            player = getattr(self, "player", None)
            manager = getattr(player, "internal_board", None) if player is not None else None
            snap = dict(manager.snapshot()) if manager is not None else {}
        except Exception:
            snap = {}
            manager = None
            player = getattr(self, "player", None)
        native = {}
        try:
            ad = getattr(player, "_native_adapter_obj", None) if player is not None else None
            st = getattr(ad, "_last", None) if ad is not None else None
            if isinstance(st, dict) and st.get("fen"):
                native = dict(st)
        except Exception:
            native = {}
        screen_fen = ""
        try:
            screen_fen = player.board.fen() if player is not None and getattr(player, "board", None) is not None else ""
        except Exception:
            screen_fen = ""
        real_fen = str(native.get("fen") or "") if native else screen_fen
        real_source = "NATIVE" if native else "SCREEN"
        internal_fen = str(snap.get("fen") or "")
        diff = []
        cause = ""
        try:
            import chess as _ch
            rb = _ch.Board(real_fen) if real_fen else None
            ib = _ch.Board(internal_fen) if internal_fen else None
            if rb is not None and ib is not None:
                for sq in _ch.SQUARES:
                    if rb.piece_at(sq) != ib.piece_at(sq):
                        diff.append(sq)
                if diff and native:
                    try:
                        nat = float(native.get("at", 0.0) or 0.0)
                        iat = float(snap.get("at", 0.0) or 0.0)
                        cause = "NATIVE новее" if nat >= iat else "INTERNAL новее"
                    except Exception:
                        cause = "расхождение"
                elif diff:
                    cause = "экран vs internal"
        except Exception:
            pass
        opp = {}
        try:
            ad = getattr(player, "_native_adapter_obj", None) if player is not None else None
            if ad is not None:
                try:
                    opp = dict(ad.opponent_status() or {})
                except Exception:
                    opp = {}
        except Exception:
            opp = {}
        phase = "—"
        try:
            own = {}
            try:
                if player is not None:
                    own = player.turn_ownership() or {}
            except Exception:
                own = {}
            mode = str(getattr(player, "game_mode", "") or "") if player is not None else ""
            state = str(getattr(player, "state", "") or "") if player is not None else ""
            if isinstance(own, dict) and own.get("expect") == "GAME_OVER":
                phase = "GAME_OVER"
            elif mode == "HINT_ONLY":
                try:
                    sess = player._hint_session() if player is not None else {}
                    phase = "HINT " + str((sess or {}).get("state") or "—")
                except Exception:
                    phase = "HINT"
            elif mode == "OBSERVE_ONLY":
                phase = "OBSERVE"
            elif state in ("EXECUTE_MOVE", "REALTIME_INPUT", "REALTIME_VERIFY"):
                phase = "AUTO_MOVING"
            elif isinstance(own, dict) and own.get("expect") == "THINK":
                phase = "AUTO_THINKING"
            elif isinstance(own, dict) and (own.get("sync_status") in ("UNCERTAIN", "RESYNC_REQUIRED")
                                            or own.get("expect") == "HOLD_RESYNC"):
                phase = "SYNCING"
            else:
                tasks = (opp.get("tasks") or []) if isinstance(opp, dict) else []
                running = [t for t in tasks if isinstance(t, dict)
                           and t.get("state") in ("queued", "running", "retry")]
                if running:
                    phase = "SITE_OPPONENT_THINKING"
                else:
                    phase = "WAITING_SITE_OPPONENT"
        except Exception:
            pass
        return {"snap": snap, "native": native, "screen_fen": screen_fen,
                "real_fen": real_fen, "real_source": real_source,
                "internal_fen": internal_fen, "diff": diff, "cause": cause,
                "player": player, "manager": manager, "opp": opp,
                "phase": phase}

    def _draw_board_canvas(self, board_fen, last_uci=None, diff=(), flipped=False):
        try:
            canvas = getattr(self, "_board_canvas", None)
            if canvas is None:
                return
            try:
                if not int(canvas.winfo_exists()):
                    return
            except Exception:
                return
            import chess as _ch
            if not str(board_fen or "").strip():
                size = max(200, min(int(canvas.winfo_width() or 480),
                                    int(canvas.winfo_height() or 480)))
                canvas.delete("all")
                cell = size / 8.0
                for rank in range(8):
                    for file in range(8):
                        x0, y0 = file * cell, rank * cell
                        fill = "#d5bd91" if (rank + file) % 2 else "#76573f"
                        canvas.create_rectangle(x0, y0, x0 + cell, y0 + cell,
                                                fill=fill, outline="")
                canvas.create_text(size / 2, size / 2,
                                   text="Нет подтверждённой позиции",
                                   fill="#efede8", font=("Segoe UI", 13, "bold"),
                                   justify="center")
                return
            board = _ch.Board(board_fen)
            glyphs = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟",
                      "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
            try:
                size = int(min(canvas.winfo_width(), canvas.winfo_height()) or 480)
            except Exception:
                size = 480
            if size < 200:
                size = 480
            sq = size / 8.0
            canvas.delete("all")
            last_sqs = set()
            try:
                if last_uci:
                    mv = _ch.Move.from_uci(str(last_uci))
                    last_sqs = {mv.from_square, mv.to_square}
            except Exception:
                pass
            check_sq = None
            try:
                if board.is_check():
                    king = board.king(board.turn)
                    if king is not None:
                        check_sq = int(king)
            except Exception:
                pass
            diffset = set(diff or [])
            for rank in range(8):
                for file in range(8):
                    disp_rank = 7 - rank if not flipped else rank
                    disp_file = file if not flipped else 7 - file
                    x0, y0 = disp_file * sq, disp_rank * sq
                    light = (rank + file) % 2 == 1
                    fill = "#d5bd91" if light else "#76573f"
                    canvas.create_rectangle(x0, y0, x0 + sq, y0 + sq,
                                            fill=fill, outline="")
                    sqid = _ch.square(file, rank)
                    if sqid in diffset:
                        canvas.create_rectangle(x0 + 2, y0 + 2, x0 + sq - 2, y0 + sq - 2,
                                                outline="#ff2222", width=3)
                    elif sqid in last_sqs:
                        canvas.create_rectangle(x0 + 2, y0 + 2, x0 + sq - 2, y0 + sq - 2,
                                                outline="#ffee00", width=3)
                    if sqid == check_sq:
                        canvas.create_oval(x0 + 4, y0 + 4, x0 + sq - 4, y0 + sq - 4,
                                           outline="#ff2222", width=3)
                    try:
                        piece = board.piece_at(sqid)
                    except Exception:
                        piece = None
                    if piece is not None:
                        try:
                            sym = piece.symbol()
                            g = glyphs.get(sym, "?")
                            color = "#ffffff" if piece.color == _ch.WHITE else "#111111"
                            canvas.create_text(x0 + sq / 2, y0 + sq / 2, text=g,
                                               font=("Segoe UI Symbol", int(sq * 0.62)),
                                               fill=color)
                        except Exception:
                            pass
            try:
                files = "abcdefgh" if not flipped else "hgfedcba"
                for i, ch in enumerate(files):
                    canvas.create_text(i * sq + 6, size - 8, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                    canvas.create_text(i * sq + 6, 8, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                ranks = "87654321" if not flipped else "12345678"
                for i, ch in enumerate(ranks):
                    canvas.create_text(8, i * sq + 6, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
                    canvas.create_text(size - 8, i * sq + 6, text=ch,
                                       font=("Consolas", 8), fill="#aaa69e")
            except Exception:
                pass
        except Exception:
            pass

    def _refresh_board_window(self):
        try:
            win = getattr(self, "_board_win", None)
            vars_ = getattr(self, "_board_vars", None)
            if win is None or vars_ is None:
                return
            try:
                alive = int(win.winfo_exists())
            except Exception:
                return
            if not alive:
                return
            glyphs = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟",
                      "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
            player = getattr(self, "player", None)
            snap = {}
            ssnap = {}
            cycle = "—"
            pgn = ""
            try:
                manager = getattr(player, "internal_board", None) if player is not None else None
                snap = dict(manager.snapshot()) if manager is not None else {}
            except Exception:
                snap = {}
            try:
                controller = getattr(player, "_realtime_controller", None) if player is not None else None
                sync = getattr(controller, "synchronizer", None) if controller is not None else None
                ssnap = dict(sync.snapshot()) if sync is not None else {}
            except Exception:
                ssnap = {}
            try:
                data = self._gather_board_data()
            except Exception:
                data = {}
            try:
                state = getattr(player, "state", None) if player is not None else None
                proven = bool(getattr(player, "_gameover_proven", False)) if player is not None else False
                clicked = bool(getattr(player, "_new_game_button_clicked_event", None).is_set()) \
                    if player is not None and getattr(player, "_new_game_button_clicked_event", None) is not None else False
                cycle = GameStateController.lifecycle(state, proven, clicked, False,
                                                     False, state == "STOPPED")
            except Exception:
                cycle = "—"
            try:
                self._draw_board_canvas(
                    str((data.get("internal_fen") or snap.get("fen")) or ""),
                    last_uci=snap.get("last_move"),
                    diff=data.get("diff") or (),
                    flipped=bool(getattr(self, "_board_flip_view", False)))
            except Exception:
                pass
            grid = "—"
            try:
                placement = str(snap.get("fen", "") or "").split(" ")[0]
                rows = placement.split("/") if placement else []
                flipped = bool(getattr(player, "flipped", False)) if player is not None else False
                if len(rows) == 8:
                    if flipped:
                        rows = rows[::-1]
                    out = []
                    for row in rows:
                        line = ""
                        for ch in row:
                            if ch.isdigit():
                                line += "·" * int(ch)
                            else:
                                piece = glyphs.get(ch, "?")
                                line += piece.upper() if ch.isupper() else piece.lower()
                        out.append(line)
                    grid = "\n".join(out)
            except Exception:
                grid = "—"
            try:
                pgn_full = manager.to_pgn() if manager is not None else ""
                pgn = pgn_full[-160:] if len(pgn_full) > 160 else pgn_full
            except Exception:
                pgn = ""
            try:
                native = data.get("native") or {}
                nat_age = -1.0
                try:
                    _nat_at = float(native.get("at", 0.0) or 0.0)
                    nat_age = time.monotonic() - _nat_at if _nat_at > 0 else -1.0
                except Exception:
                    nat_age = -1.0
                if native and native.get("fen"):
                    native_txt = ("connected srv_rev=%s sess=%s %s" % (
                        native.get("server_revision", native.get("revision", "?")),
                        str(native.get("session_token") or "")[:8] or "—",
                        "live" if 0 <= nat_age <= 3.0 else "STALE"))
                else:
                    native_txt = "unavailable (SCREEN)"
            except Exception:
                native_txt = "—"
                nat_age = -1.0
            try:
                lat = getattr(player, "latency", None) if player is not None else None
                lat = dict(lat or {}) if isinstance(lat, dict) else {}
                latency_txt = "native_poll=%sмс hint_detect=%sмс" % (
                    lat.get("native_poll_ms", "—"), lat.get("hint_detect_ms", "—"))
            except Exception:
                latency_txt = "—"
            try:
                diff = data.get("diff") or []
                if diff:
                    try:
                        import chess as _ch2
                        names = sorted(_ch2.square_name(int(s)) for s in diff[:12])
                    except Exception:
                        names = []
                    diff_txt = "РАСХОЖДЕНИЕ %d (%s) %s" % (
                        len(diff), ",".join(names), data.get("cause") or "")
                else:
                    diff_txt = "совпадают" if data.get("internal_fen") else "—"
            except Exception:
                diff_txt = "—"
            try:
                _cell_age = -1.0
                try:
                    _at = float(snap.get("at", 0.0) or 0.0)
                    _cell_age = time.monotonic() - _at if _at > 0 else -1.0
                except Exception:
                    _cell_age = -1.0
                _stale = _cell_age < 0 or _cell_age > 3.0
            except Exception:
                _stale = False
                _cell_age = -1.0
            try:
                src_txt = str(data.get("real_source") or "—")
                if not data.get("internal_fen"):
                    src_txt = "DISCONNECTED"
                elif _stale:
                    src_txt += " STALE"
            except Exception:
                src_txt = "—"
            try:
                check_age = time.monotonic() - float(ssnap.get("last_check_at", 0.0) or 0.0)
                if float(ssnap.get("last_check_at", 0.0) or 0.0) <= 0:
                    check_age = -1.0
            except Exception:
                check_age = -1.0
            try:
                opp = data.get("opp") or {}
                armed = opp.get("armed") or {} if isinstance(opp, dict) else {}
                tasks = opp.get("tasks") or [] if isinstance(opp, dict) else []
                if isinstance(opp, dict) and opp.get("opponent_scheduler_armed"):
                    parts = ["armed=%s game=%s trig_rev=%s job=%s/%s" % (
                        opp.get("armed_color", armed.get("color", "?")),
                        opp.get("armed_game_id", "?"),
                        opp.get("trigger_revision", "?"),
                        opp.get("job_id", "?"), opp.get("job_status", "?"))]
                    for t in tasks:
                        if not isinstance(t, dict):
                            continue
                        age = ""
                        try:
                            base = t.get("started_at") or t.get("queued_at") or 0.0
                            age = " %.0fs" % max(0.0, time.monotonic() - float(base))
                        except Exception:
                            pass
                        parts.append("%s%s%s" % (
                            t.get("state", "?"), age,
                            (" err=" + str(t.get("failure_reason") or t.get("error") or "")) if (t.get("error") or t.get("failure_reason")) else ""))
                    site_opp_txt = "соперник сайта: " + " | ".join(parts)
                elif armed:
                    parts = ["armed=%s" % armed.get("color", "?")]
                    for t in tasks:
                        if not isinstance(t, dict):
                            continue
                        age = ""
                        try:
                            base = t.get("started_at") or t.get("queued_at") or 0.0
                            age = " %.0fs" % max(0.0, time.monotonic() - float(base))
                        except Exception:
                            pass
                        parts.append("%s%s%s" % (
                            t.get("state", "?"), age,
                            (" err=" + str(t.get("error") or "")) if t.get("error") else ""))
                    site_opp_txt = "соперник сайта: " + " | ".join(parts)
                else:
                    site_opp_txt = "соперник сайта: не запланирован"
            except Exception:
                site_opp_txt = "—"
            values = {
                "grid": grid,
                "move": str(snap.get("last_move") or "—") + " / " + str(snap.get("last_origin") or "—"),
                "turn": "white" if snap.get("turn") else ("black" if snap.get("turn") is False else "—"),
                "fen": str(snap.get("fen") or "—"),
                "sync": str(ssnap.get("state") or "—") + " conf=" + str(ssnap.get("confidence", "—")),
                "rev": "local_rev=" + str(snap.get("revision", "—")) + " srv_rev=" + str((data.get("native") or {}).get("server_revision", (data.get("native") or {}).get("revision", "—"))) + " game=" + str(snap.get("game_id") or "—") + " ply=" + str(snap.get("ply", "—")) + (" STALE" if _stale else " live"),
                "div": str(ssnap.get("last_divergence") or "—"),
                "check": ("%.1fs ago" % check_age) if check_age >= 0 else "—",
                "events": "confirmed=" + str(ssnap.get("confirmed", "—")) + " unconfirmed=" + str(ssnap.get("unconfirmed", "—")),
                "cycle": str(cycle),
                "pgn": pgn or "—",
                "source": src_txt,
                "native": native_txt,
                "latency": latency_txt,
                "diff": diff_txt,
                "phase": str(data.get("phase") or "—"),
                "site_opp": site_opp_txt,
            }
            for key, var in vars_.items():
                try:
                    var.set(values.get(key, "—"))
                except Exception:
                    pass
            try:
                self.root.after(500, self._refresh_board_window)
            except Exception:
                pass
        except Exception:
            pass

    def _close_overlay_windows_for_pid(self, pid):
        if os.name != "nt":
            return False
        try:
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            user32.GetWindowThreadProcessId.argtypes = [
                wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD
            user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                            wintypes.WPARAM, wintypes.LPARAM]
            user32.PostMessageW.restype = wintypes.BOOL
            callback_type = ctypes.WINFUNCTYPE(
                wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            posted = []

            def close_window(hwnd, _lparam):
                window_pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_pid))
                if int(window_pid.value) == int(pid):
                    posted.append(bool(user32.PostMessageW(
                        hwnd, 0x0010, 0, 0)))
                return True

            callback = callback_type(close_window)
            user32.EnumWindows(callback, 0)
            return any(posted)
        except (AttributeError, OSError, TypeError, ValueError):
            return False

    def _cleanup_stale_overlay_processes(self):
        if os.name != "nt":
            return 0
        try:
            import psutil
        except ImportError:
            self._worker_log(
                "[overlay] stale-process scan unavailable: psutil not installed")
            return 0
        root = Path(__file__).resolve().parent
        overlay_path = os.path.normcase(str(root / "gui" / "hint_overlay.py"))
        launcher_path = os.path.normcase(str(root / "chess_ai_pro_launcher.py"))
        closed = 0
        for process in psutil.process_iter(("pid", "ppid", "cmdline")):
            try:
                info = process.info
                command = list(info.get("cmdline") or [])
                if len(command) < 2 or int(info.get("pid") or 0) == os.getpid():
                    continue
                script = os.path.normcase(str(Path(command[1]).resolve()))
                if script != overlay_path:
                    continue
                parent_is_launcher = False
                parent_pid = int(info.get("ppid") or 0)
                if parent_pid > 0:
                    try:
                        parent_command = psutil.Process(parent_pid).cmdline()
                        parent_is_launcher = any(
                            os.path.normcase(str(Path(arg).resolve())) == launcher_path
                            for arg in parent_command[1:])
                    except (psutil.NoSuchProcess, psutil.AccessDenied,
                            OSError, ValueError):
                        parent_is_launcher = False
                if parent_is_launcher:
                    continue
                if not self._close_overlay_windows_for_pid(process.pid):
                    continue
                try:
                    process.wait(timeout=1.5)
                    closed += 1
                    self._worker_log(
                        f"[overlay] stale window closed pid={process.pid}")
                except psutil.TimeoutExpired:
                    self._worker_log(
                        f"[overlay-warning] close requested but process remains pid={process.pid}")
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError,
                    TypeError, ValueError):
                continue
        return closed

    def clear_all_overlays(self):
        try:
            self.stop()
        except Exception as exc:
            self._worker_log(
                f"[overlay-warning] stop before clear failed: {type(exc).__name__}")
        self._cancel_hint_poll()
        self._stop_hint_overlay()
        self._stop_review_overlay()
        closed = self._cleanup_stale_overlay_processes()
        try:
            _, _, env = self._hint_process_environment()
            paths = [env.get("CHESS_HINT_FILE"), env.get("CHESS_HINT_STOP_FILE"),
                     env.get("CHESS_HINT_TURN_SYNC_FILE")]
            sync_path = env.get("CHESS_HINT_TURN_SYNC_FILE")
            if sync_path:
                paths.append(str(hint_sync_ipc.response_path(Path(sync_path))))
            for value in paths:
                if value:
                    Path(value).unlink(missing_ok=True)
        except (OSError, ValueError, TypeError) as exc:
            self._worker_log(
                f"[overlay-warning] hint-state cleanup failed: {type(exc).__name__}")
        self._worker_log(
            f"[overlay] all overlays cleared; stale windows closed={closed}")
        try:
            self.status.set("Оверлеи удалены; автоигра, подсказки и судья остановлены.")
        except Exception:
            pass
        self._sync_hint_controls()

    def stop(self):
        self._stop_move_review()
        hint_was_active = self._hint_engine_alive()
        self._hard_stop_player("Stop")
        hint_stopped = self._stop_hint_engine()
        if hint_stopped or not self._hint_engine_alive():
            self._stop_hint_overlay()
            self._release_hint_owner()
            self._cancel_hint_poll()
        else:
            self._schedule_hint_poll()
        self._sync_hint_controls()
        if hint_was_active and not self.running:
            self.status.set(
                "Независимые подсказки остановлены."
                if hint_stopped else
                "Не удалось остановить независимые подсказки; процесс ещё работает.")

    def record_manual_win(self):
        player = self.player
        if not self.running or player is None:
            self.status.set("Нет активной партии для ручного учёта победы.")
            return
        try:
            accepted = bool(player.request_manual_result("win"))
        except Exception as exc:
            self._worker_log(
                f"[game-end] manual win request failed: {type(exc).__name__}: {exc}")
            accepted = False
        if accepted:
            self.status.set(
                "Ручная победа принята: завершаю партию, записываю результат и ELO.")
        else:
            self.status.set(
                "Победа не засчитана: дождитесь распознавания активной доски "
                "или проверьте, не завершена ли партия уже.")

    def _vision_port(self):
        try:
            return int(os.environ.get("CHESS_VISION_PORT", "9001") or 9001)
        except Exception:
            return 9001

    def _vision_alive(self):
        try:
            import socket as _sock
            port = self._vision_port()
            s = _sock.create_connection(("127.0.0.1", port), timeout=0.3)
            try:
                s.close()
            except Exception:
                pass
            return True
        except Exception:
            return False

    def _ensure_vision_server(self):
        """Start the vision WS server if nothing listens on its port.

        Returns True when the port is reachable afterwards. No popups —
        the caller decides how to report.
        """
        try:
            proc = getattr(self, "vision_proc", None)
            if proc is not None and proc.poll() is None and self._vision_alive():
                return True, "already running"
        except Exception:
            pass
        if self._vision_alive():
            return True, "external server already listening"
        try:
            import sys as _sys
            root = Path(__file__).resolve().parent
            srv = root / "tools" / "chess_vision_server.py"
            if not srv.exists():
                return False, "chess_vision_server.py not found"
            env = dict(os.environ)
            creation = 0
            try:
                creation = subprocess.CREATE_NO_WINDOW
            except Exception:
                creation = 0
            _vlog_path = root / "logs" / "autoplay" / "vision_server.log"
            try:
                _vlog_path.parent.mkdir(parents=True, exist_ok=True)
                _vlog = open(_vlog_path, "ab")
            except Exception:
                _vlog = None
            proc = subprocess.Popen(
                [_sys.executable or "python", "-m", "tools.chess_vision_server",
                 "--port", str(self._vision_port()),
                 "--key", str(env.get("CHESS_VISION_KEY", "chess_secret_2024"))],
                cwd=str(root), env=env,
                stdout=_vlog, stderr=subprocess.STDOUT,
                creationflags=creation)
            if _vlog is not None:
                _vlog.close()
            self.vision_proc = proc
            for _ in range(20):
                time.sleep(0.25)
                if self._vision_alive():
                    return True, f"started pid={proc.pid}"
                try:
                    if proc.poll() is not None:
                        detail = f"server exited code={proc.poll()}"
                        try:
                            lines = _vlog_path.read_text(
                                encoding="utf-8", errors="replace").splitlines()
                            useful = [line for line in lines[-30:]
                                      if line.strip()]
                            if useful:
                                detail += "; " + " | ".join(useful[-4:])[-900:]
                        except Exception:
                            pass
                        return False, detail
                except Exception:
                    pass
            return False, "server did not open the port in 5s"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def start_vision_server(self):
        try:
            proc = getattr(self, "vision_proc", None)
            if proc is not None and proc.poll() is None:
                self._append_terminal("[launcher] vision WS server already running "
                                      f"(pid={proc.pid})")
                return
        except Exception:
            pass
        ok, detail = self._ensure_vision_server()
        if ok:
            self._append_terminal(f"[launcher] vision WS server OK ({detail}, "
                                  f"ws://127.0.0.1:{self._vision_port()}); "
                                  f"hybrid backend will pick it up within ~30s")
        else:
            messagebox.showerror("Vision WS", f"failed to start: {detail}")

    def show_window(self):
        self.root.deiconify()
        self.root.state("normal")
        self.root.lift()
        self._apply_window_pin()
        try:
            self.root.focus_force()
        except Exception:
            pass

    def _handle_sigint(self, signum, frame):
        self._stop_from_ctrl_c()

    def on_close(self):
        if getattr(self, "_closing", False):
            return
        self._closing = True
        review_poll = getattr(self, "_review_poll_id", None)
        if review_poll is not None:
            try:
                self.root.after_cancel(review_poll)
            except tk.TclError:
                pass
            self._review_poll_id = None
        try:
            self._stop_move_review()
        except Exception as exc:
            self._worker_log(f"[move-review] GUI shutdown: {exc}")
        review_thread = getattr(self, "_review_thread", None)
        if review_thread is not None and review_thread.is_alive():
            review_thread.join(timeout=2.0)
        self._stop_review_overlay()
        try:
            self._save_launcher_settings()
        except Exception:
            pass
        try:
            if self._previous_sigint is not None:
                signal.signal(signal.SIGINT, self._previous_sigint)
        except (ValueError, OSError):
            pass


        try:
            if self.player is not None and hasattr(self.player,
                                                   "request_stop"):
                self.player.request_stop("close")
        except Exception:
            pass
        try:
            self._stop_hint_engine()
            self._cancel_hint_poll()
        except Exception:
            pass
        try:
            self._stop_hint_overlay()
        except Exception:
            pass
        worker = self.worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        try:
            if self._session_log_fh is not None:
                self._session_log_fh.flush()
                self._session_log_fh.close()
        except Exception:
            pass
        self._session_log_fh = None
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ScreenAutoLauncher(root)
    root.mainloop()
