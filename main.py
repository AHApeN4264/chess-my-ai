import os
import subprocess
import sys
import time
import threading
import inspect
import signal

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

if (__name__ == "__main__" and (len(sys.argv) == 1
        or sys.argv[1].lower() in {"web", "gui", "play", "both", "all", "screen-control",
                                   "screen-ui", "screen-auto", "screen", "autoplay"})):
    os.environ.setdefault("CHESSNNUE_SCREEN_ONLY", "1")

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def ensure_ready():
    from launcher import VENV, prepare

    in_project_venv = (
        os.path.normcase(os.path.abspath(sys.prefix))
        == os.path.normcase(os.path.abspath(VENV))
    )
    if not in_project_venv:
        result = subprocess.run(
            [sys.executable, os.path.join(BASE_DIR, "launcher.py"), *sys.argv[1:]],
            cwd=BASE_DIR,
            env=os.environ.copy(),
        )
        raise SystemExit(result.returncode)

    if os.environ.get("CHESSNNUE_READY") != "1":
        prepare()
    return True


if __name__ == "__main__" and (len(sys.argv) == 1 or
        sys.argv[1].lower() not in {"help", "--help", "-h"}):
    try:
        from telemetry import start_session
        start_session("main.py")
    except Exception:
        pass
    ensure_ready()

from engine.checkpoint_manager import (
    JobManager, CheckpointManager,
    format_time, format_number, is_shutdown_requested,
)

_JM = JobManager()
_CM = CheckpointManager()

def run_web_gui():
    from gui.web_server import run_web_gui as start_web
    start_web()


def run_cli_board(argv=None):
    from gui.cli_board import main_cli
    main_cli(argv)


def run_uci():
    from engine.uci import main as uci_main
    uci_main()


def run_train(argv):
    sys.argv = ["train.py"] + argv
    from training.train import main as train_main
    train_main()


def run_selfplay(argv):
    sys.argv = ["selfplay.py"] + argv
    from training.selfplay import main as selfplay_main
    selfplay_main()


def run_tournament(argv):
    sys.argv = ["tournament.py"] + argv
    from training.tournament import main as tournament_main
    tournament_main()


def run_analyze(argv):
    sys.argv = ["analyze.py"] + argv
    from analysis.analyze import main as analyze_main
    analyze_main()


def run_screen_auto(argv):
    from screen_autoplay import main as screen_main
    return screen_main(argv)


def run_screen_control():
    control = os.path.join(BASE_DIR, "chess_ai_pro_launcher.py")
    return subprocess.call([sys.executable, control], cwd=BASE_DIR)


def _torch_application_control_blocked():
    if os.environ.get("CHESSNNUE_SAFE_STOCKFISH_ONLY") == "1":
        return False
    try:
        from config import PYTORCH_IMPORT_ERROR
    except Exception:
        return False
    if isinstance(PYTORCH_IMPORT_ERROR, OSError):
        exc = PYTORCH_IMPORT_ERROR
        return getattr(exc, "winerror", None) == 4551 or \
            "Application Control policy has blocked" in str(exc)
    return False


def get_gpu_stats():
    try:
        import torch

        if not torch.cuda.is_available():
            return None

        device = torch.cuda.current_device()
        name = torch.cuda.get_device_name(device)
        allocated = torch.cuda.memory_allocated(device) / 1024**3
        reserved = torch.cuda.memory_reserved(device) / 1024**3
        total = torch.cuda.get_device_properties(device).total_memory / 1024**3

        return {
            "name": name,
            "allocated": allocated,
            "reserved": reserved,
            "total": total,
        }
    except Exception:
        return None


def format_time(seconds):
    if seconds is None or seconds < 0:
        return "--:--:--"

    seconds = int(seconds)

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class EvaluationProgress:
    def __init__(self, total):
        self.total = max(1, int(total))
        self.completed = 0
        self.start_time = time.time()
        self.last_print = 0.0
        self.lock = threading.Lock()

    def update(self, completed):
        with self.lock:
            self.completed = min(self.total, max(0, int(completed)))

            now = time.time()

            if now - self.last_print < 0.5 and self.completed < self.total:
                return

            self.last_print = now
            self.print_progress()

    def print_progress(self):
        elapsed = time.time() - self.start_time

        if self.completed > 0 and elapsed > 0:
            speed = self.completed / elapsed
            remaining = max(0, self.total - self.completed)
            eta = remaining / speed if speed > 0 else None
            percent = self.completed / self.total * 100
        else:
            speed = 0
            eta = None
            percent = 0

        gpu = get_gpu_stats()

        gpu_text = ""

        if gpu:
            gpu_text = (
                f" | VRAM {gpu['allocated']:.2f}/"
                f"{gpu['total']:.2f} GB"
            )

        print(
            f"\r[evaluate] "
            f"{self.completed:,}/{self.total:,} "
            f"({percent:6.2f}%) | "
            f"{speed:,.0f} pos/s | "
            f"elapsed {format_time(elapsed)} | "
            f"ETA {format_time(eta)}"
            f"{gpu_text}",
            end="",
            flush=True,
        )

    def finish(self):
        with self.lock:
            self.completed = self.total
            self.print_progress()
            print()


def run_evaluate(argv):
    from evaluation_system import (
        BenchmarkConfig,
        get_models,
        run_position_benchmark,
    )
    from engine.checkpoint_manager import reset_shutdown_flag

    import argparse

    parser = argparse.ArgumentParser(prog="main.py evaluate")

    parser.add_argument("--model", default="")
    parser.add_argument("--positions", type=int, default=100000)
    parser.add_argument("--teacher", default=os.environ.get("STOCKFISH_PATH"))
    parser.add_argument("--seed", type=int, default=20260914)

    args = parser.parse_args(argv)
    reset_shutdown_flag()

    models = get_models()

    if not models:
        raise RuntimeError(
            "В models/ не найдено ни одной корректной checkpoint-модели"
        )

    # resolve --model as id, path suffix, or filesystem path
    def _resolve_model(m):
        for x in models:
            if m == x["id"] or m == x.get("path"):
                return x["id"]
        for x in models:
            if x["id"].endswith(m.lstrip("/\\")) or x.get("path", "").endswith(m.lstrip("/\\")):
                return x["id"]
        if os.path.isfile(m):
            # register ad-hoc path if it looks like our checkpoint
            ap = os.path.abspath(m)
            for x in models:
                if os.path.abspath(x.get("path", "")) == ap:
                    return x["id"]
        return m

    targets = ([_resolve_model(args.model)] if args.model
               else [m["id"] for m in models])

    for model_id in targets:
        print()
        print("=" * 90)
        print(f"[evaluate] model={model_id}")
        print(f"[evaluate] positions={args.positions:,}")
        print(f"[evaluate] teacher={args.teacher}")
        print("=" * 90)
        # auto-resume: run_position_benchmark finds the matching job by
        # stable config hash and continues from the durable checkpoint.
        # No --resume/--offset flags required.
        progress = EvaluationProgress(args.positions)
        progress.print_progress()

        try:
            result = run_position_benchmark(
                model_id,
                BenchmarkConfig(positions=args.positions, seed=args.seed),
                teacher_path=args.teacher,
                progress_callback=progress.update,
            )
        except KeyboardInterrupt:
            print()
            print("[shutdown] Graceful stop requested", flush=True)
            print("[shutdown] Checkpoint saved. Safe to exit.", flush=True)
            print("[resume] Re-run the same command to continue.", flush=True)
            return
        except Exception:
            import traceback
            traceback.print_exc()
            # checkpoint already persisted inside run_position_benchmark
            print("[resume] Re-run the same command to continue from checkpoint.",
                  flush=True)
            raise

        if isinstance(result, dict) and result.get("status") == "INTERRUPTED":
            print()
            print(f"[resume] Interrupted at "
                  f"{result.get('completed', result.get('eval_completed', 0))} "
                  f"/ {args.positions:,}. Re-run to continue.", flush=True)
            continue

        progress.finish()

        print()
        print("[evaluate] RESULT")
        print(result)
        print("=" * 90)


def run_jobs(argv):
    stats = _JM.get_stats()
    print("\n[JOB MANAGER]")
    print(f"Total jobs: {stats['total']}")
    print(f"Active: {stats['active']}")
    print(f"Complete: {stats['complete']}")
    print(f"Failed: {stats['failed']}")
    print()
    print(f"{'JOB ID':<28} {'TYPE':<10} {'STATUS':<20} {'PROGRESS':<28} "
          f"{'MODEL':<30} {'UPDATED'}")
    jobs = _JM.list_all_jobs(limit=30)
    if not jobs:
        print("No jobs found.")
        return
    for j in jobs:
        status = j.get("status", "?")
        completed = j.get("completed", 0) or 0
        eval_c = j.get("eval_completed", 0) or 0
        target = j.get("target", 0) or 0
        if target and isinstance(target, int) and target > 0:
            pct = completed / target * 100
            prog = f"{completed:,}/{target:,} ({pct:.1f}%)"
            if eval_c and j.get("operation") == "evaluate":
                prog += f" eval={eval_c:,}"
        else:
            prog = f"{completed:,}/?"
        try:
            upd = time.strftime('%Y-%m-%d %H:%M:%S',
                                time.localtime(j.get('updated_at') or time.time()))
        except Exception:
            upd = "?"
        print(f"  {j['job_id']:<26} {j.get('operation','?'):<10} {status:<20} "
              f"{prog:<28} {str(j.get('model_path','?'))[-30:]:<30} {upd}")
    print()


def run_resume(argv):
    active = _JM.get_active_jobs()
    if not active:
        print("[resume] No active jobs found.")
        return
    for job in active:
        completed = job.get("completed", 0) or 0
        target = job.get("target", 0) or 0
        print(f"[resume] Found: {job['job_id']} ({job.get('status')})")
        print(f"[resume] Progress: {completed:,}/{target:,}")
        if job.get("eval_completed"):
            print(f"[resume] Eval progress: {job['eval_completed']:,}/{target:,}")
        print(f"[resume] Status: {job.get('status')}")
        try:
            print(f"[resume] Last checkpoint: "
                  f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(job.get('updated_at') or time.time()))}")
        except Exception:
            pass
    print()
    print("[resume] Run 'python main.py evaluate' with the same command to auto-resume.")
    print("[resume] Or use 'python main.py jobs' to see all jobs.")


def run_research(argv):
    from evaluation_system import init_registry, get_models

    init_registry()
    models = get_models()
    print(f"[research] registered_models={len(models)}", flush=True)
    for model in models:
        meta = model.get("metadata", {})
        print(f"[research] {model['id']} params={model.get('params')} "
              f"epoch={meta.get('epoch')} "
              f"hash={model.get('model_hash', '')[:12]}", flush=True)
    print("[research] Для глубокого независимого benchmark: "
          "python main.py evaluate --positions 100000 --model <id>", flush=True)


def run_benchmark(argv):
    sys.argv = ["benchmark.py"] + argv

    from benchmark import main as benchmark_main

    benchmark_main()


def _fasteval_progress(done, total, tp):
    print(f"\r[fast-eval] {done:,}/{total:,} games | "
          f"{tp['games_per_sec']:,.1f} games/s | "
          f"{tp['moves_per_sec']:,.0f} moves/s | "
          f"{tp.get('decisions_per_sec', 0.0):,.0f} dec/s | "
          f"{tp['positions_per_sec']:,.0f} pos/s | "
          f"active={tp.get('active_games', 0):,} "
          f"decisive={tp.get('decisive_rate', 0.0):.1f}% "
          f"maxplies={tp.get('max_plies_rate', 0.0):.1f}%",
          end="", flush=True)


def _fasteval_common(parser):
    parser.add_argument("--model", default="models/v8_3m_strong.pt")
    parser.add_argument("--opponent", default="material")
    parser.add_argument("--games", type=int, default=0)
    parser.add_argument("--preset", default="",
                        choices=["", "quick", "standard", "serious", "large",
                                 "extreme", "conversion", "generalization"])
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--parallel-games", type=int, default=2048,
                        dest="parallel_games")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument("--device", default="")
    parser.add_argument("--archive", default="summary",
                        choices=["none", "summary", "full"])
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--paired", action="store_true",
                        help="paired games: same start twice, colors swapped")
    return parser


def _preset_games(args, tiers=None):
    """Resolve --preset/--games, incl. conversion & generalization presets."""
    from engine.fasteval.runner import PRESETS
    if args.preset == "generalization":
        return 25000, ["known", "unknown", "unknown-hard"], \
            {"known": 10000, "unknown": 10000, "unknown-hard": 5000}
    if args.preset == "conversion":
        return 10000, ["conversion", "short"], \
            {"conversion": 7000, "short": 3000}
    games = args.games or PRESETS.get(args.preset or "quick", 10000)
    return games, tiers, {}


def run_fast_eval_cmd(argv):
    import argparse
    from engine.fasteval.runner import PRESETS, run_fast_eval

    parser = argparse.ArgumentParser(prog="main.py fast-eval")
    _fasteval_common(parser)
    parser.add_argument("--tiers", default="known,unknown,unknown-hard")
    parser.add_argument("--tier-games", type=int, default=0)
    parser.add_argument("--no-hq", action="store_true")
    parser.add_argument("--hq-n", type=int, default=200)
    parser.add_argument("--stockfish", default=os.environ.get("STOCKFISH_PATH"))
    parser.add_argument("--eval-version", default="v1")
    args = parser.parse_args(argv)

    games, preset_tiers, preset_split = _preset_games(args)
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    if args.preset in ("generalization", "conversion") and \
            args.tiers == "known,unknown,unknown-hard":
        tiers = preset_tiers
    tier_games = args.tier_games or 0
    summary = run_fast_eval(
        args.model, opponent=args.opponent, games=games, tiers=tiers,
        batch_size=args.batch, parallel_games=args.parallel_games,
        temperature=args.temperature, seed=args.seed,
        device=args.device or None, archive=args.archive,
        max_plies=args.max_plies,
        hq_verify_n=0 if args.no_hq else args.hq_n,
        stockfish_path=args.stockfish,
        tier_games=tier_games, version=args.eval_version,
        progress_cb=_fasteval_progress, paired=args.paired,
        tier_games_map=preset_split or None)
    print()
    return 0


def run_benchmark_fast_cmd(argv):
    import argparse
    from engine.fasteval.runner import PRESETS, run_benchmark_fast

    parser = argparse.ArgumentParser(prog="main.py benchmark-fast")
    _fasteval_common(parser)
    parser.add_argument("--mode", default="games",
                        choices=["games", "throughput"])
    args = parser.parse_args(argv)

    if args.mode == "throughput":
        from engine.fasteval.runner import throughput_breakdown
        throughput_breakdown(args.model, batch=args.batch,
                             device=args.device or None, seed=args.seed)
        return 0
    games = args.games or PRESETS.get(args.preset or "quick", 10000)
    run_benchmark_fast(
        args.model, opponent=args.opponent, games=games, batch=args.batch,
        parallel_games=args.parallel_games, auto=args.auto, seed=args.seed,
        device=args.device or None, max_plies=args.max_plies,
        progress_cb=_fasteval_progress, paired=args.paired)
    print()
    return 0


def run_decisive_eval_cmd(argv):
    import argparse
    from engine.fasteval.runner import run_decisive_eval

    parser = argparse.ArgumentParser(prog="main.py fast-decisive-eval")
    _fasteval_common(parser)
    parser.add_argument("--tiers", default="conversion,short")
    parser.add_argument("--stockfish", default=os.environ.get("STOCKFISH_PATH"))
    parser.add_argument("--eval-version", default="v1")
    parser.add_argument("--no-hq", action="store_true")
    parser.add_argument("--hq-n", type=int, default=100)
    args = parser.parse_args(argv)

    games = args.games or 5000
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    run_decisive_eval(
        args.model, opponent=args.opponent, games=games, tiers=tiers,
        batch_size=args.batch, parallel_games=args.parallel_games,
        temperature=args.temperature, seed=args.seed,
        device=args.device or None, archive=args.archive,
        max_plies=args.max_plies, stockfish_path=args.stockfish,
        version=args.eval_version, progress_cb=_fasteval_progress,
        paired=args.paired,
        hq_verify_n=0 if args.no_hq else args.hq_n)
    print()
    return 0


def run_conversion_eval_cmd(argv):
    """Build conversion + short immutable eval sets (§8, §10)."""
    import argparse
    from engine.fasteval import datasets as DS

    parser = argparse.ArgumentParser(prog="main.py conversion-eval")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--mate", type=int, default=120)
    parser.add_argument("--promo", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument("--min-cp", type=int, default=250)
    parser.add_argument("--model", default="models/v8_3m_strong.pt")
    parser.add_argument("--version", default="v1")
    args = parser.parse_args(argv)

    conv = DS.build_conversion_tier(args.count, seed=args.seed,
                                    min_cp=args.min_cp, model_path=args.model,
                                    version=args.version)
    print(f"[conversion-eval] conversion_v1: {conv}")
    short = DS.build_short_tier(args.mate, args.promo, seed=args.seed + 1,
                                version=args.version)
    print(f"[conversion-eval] short_v1: {short}")
    return 0


def run_train_eval_cmd(argv):
    import argparse
    from engine.fasteval.runner import PRESETS, run_train_eval

    parser = argparse.ArgumentParser(prog="main.py train-eval")
    _fasteval_common(parser)
    parser.add_argument("--tiers", default="known,unknown,unknown-hard")
    parser.add_argument("--tier-games", type=int, default=0)
    parser.add_argument("--no-hq", action="store_true")
    parser.add_argument("--baseline", default="")
    parser.add_argument("--gate", type=float, default=0.0)
    parser.add_argument("--eval-version", default="v1")
    args = parser.parse_args(argv)

    games, preset_tiers, preset_split = _preset_games(args)
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    if args.preset in ("generalization", "conversion") and \
            args.tiers == "known,unknown,unknown-hard":
        tiers = preset_tiers
    run_train_eval(
        args.model, opponent=args.opponent, games=games, tiers=tiers,
        batch_size=args.batch, parallel_games=args.parallel_games,
        temperature=args.temperature, seed=args.seed,
        device=args.device or None, archive=args.archive,
        max_plies=args.max_plies,
        baseline_benchmark=args.baseline or None, gate_threshold=args.gate,
        hq_verify_n=0, tier_games=args.tier_games or 0,
        version=args.eval_version, progress_cb=_fasteval_progress,
        paired=args.paired, tier_games_map=preset_split or None)
    print()
    return 0


def run_leaderboard_cmd(argv):
    import argparse
    from engine.fasteval.store import EvalStore

    parser = argparse.ArgumentParser(prog="main.py leaderboard")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args(argv)

    rows = EvalStore().leaderboard(args.limit)
    print(f"{'MODEL A':<28} {'VS':<20} {'GAMES':>7} {'WIN%':>7} "
          f"{'ELO':>8} {'G/S':>9} {'M/S':>9}")
    for r in rows:
        print(f"{str(r.get('model_a'))[-28:]:<28} "
              f"{str(r.get('model_b'))[-20:]:<20} "
              f"{r.get('games_done') or 0:>7} "
              f"{r.get('win_rate_a') or 0:>7.2f} "
              f"{r.get('elo_a') or 0:>8.1f} "
              f"{r.get('games_per_sec') or 0:>9.1f} "
              f"{r.get('moves_per_sec') or 0:>9.0f}")
    if not rows:
        print("(no completed benchmarks yet)")
    return 0


def run_regressions_cmd(argv):
    import argparse
    import json
    import sqlite3
    import os

    parser = argparse.ArgumentParser(prog="main.py regressions")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args(argv)

    base = os.path.dirname(os.path.abspath(__file__))
    db = os.path.join(base, "data", "evaluation.sqlite3")
    if not os.path.isfile(db):
        print("(no evaluation DB yet)")
        return 0
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT benchmark_new, benchmark_old, verdicts_json, delta_json,"
        " created_at FROM regressions ORDER BY created_at DESC LIMIT ?",
        (args.limit,)).fetchall()
    for r in rows:
        print(f"{r['benchmark_new']} vs {r['benchmark_old']}: "
              f"{r['verdicts_json']} delta={r['delta_json']}")
    if not rows:
        print("(no regressions recorded)")
    conn.close()
    return 0


def run_audit_cmd(argv):
    """Project audit (§76): modules, models, data, DBs, tests, refs.

    --fix only does safe repairs (reindex, stale counters, metadata).
    Never deletes data.
    """
    import argparse
    import glob
    import sqlite3

    parser = argparse.ArgumentParser(prog="main.py audit")
    parser.add_argument("--fix", action="store_true")
    args = parser.parse_args(argv)
    base = BASE_DIR
    report = {"legacy_refs": [], "fixed": []}

    print("== modules ==")
    for pkg in ("engine", "training", "model"):
        files = sorted(glob.glob(os.path.join(base, pkg, "*.py")))
        print(f"  {pkg}/: {len(files)} modules")
    # legacy references still present in ACTIVE code (archive/ excluded)
    legacy_names = ["train_enhanced_v2", "train_v3_strong", "distill_selfplay",
                    "distill_master_v4", "train_v6_strong",
                    "train_v7_5m_strong", "init_baseline", "train_victory_3m",
                    "victory_dataset", "special_datasets", "hard_examples",
                    "generate_v6_data", "benchmark_v6", "benchmark_v7",
                    "benchmark_victory", "model.victory", "model/victory",
                    "patch2", "bootstrap"]
    import re
    active_py = []
    for root, dirs, files in os.walk(base):
        if "archive" in dirs:
            dirs.remove("archive")
        if ".venv" in dirs:
            dirs.remove(".venv")
        for fn in files:
            if fn.endswith(".py"):
                active_py.append(os.path.join(root, fn))
    for path in active_py:
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception:
            continue
        for name in legacy_names:
            if re.search(r"(import|from)\s+[.\w]*" + re.escape(name)
                         + r"(\s|import|$|\"|')", text):
                rel = os.path.relpath(path, base)
                report["legacy_refs"].append(f"{rel} -> {name}")
    print(f"  legacy references in active code: {len(report['legacy_refs'])}")
    for r in report["legacy_refs"][:20]:
        print(f"    {r}")

    print("== models / checkpoints ==")
    for mp in sorted(glob.glob(os.path.join(base, "models", "*.pt"))):
        print(f"  {os.path.basename(mp)} {os.path.getsize(mp)//1024} KB")
    for d in (os.path.join(base, "models", "checkpoints"),
              os.path.join(base, "data", "checkpoints")):
        if os.path.isdir(d):
            fs = glob.glob(os.path.join(d, "*"))
            print(f"  {os.path.relpath(d, base)}: {len(fs)} files")

    print("== datasets ==")
    for d in (os.path.join(base, "data", "datasets"),
              os.path.join(base, "data", "eval")):
        if os.path.isdir(d):
            n = sum(len(fs) for _, _, fs in os.walk(d))
            print(f"  {os.path.relpath(d, base)}: {n} files")

    print("== jobs ==")
    try:
        from engine.checkpoint_manager import JobManager
        jm = JobManager()
        print(f"  {jm.get_stats() if hasattr(jm, 'get_stats') else ''}")
    except Exception as e:
        print(f"  jobs DB error: {e}")

    print("== databases ==")
    for dbn in ("evaluation.sqlite3", "chess_knowledge.sqlite3",
                "jobs.sqlite3", "model_registry.sqlite3"):
        p = os.path.join(base, "data", dbn)
        if not os.path.isfile(p):
            print(f"  {dbn}: MISSING")
            continue
        try:
            conn = sqlite3.connect(p)
            tables = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")]
            counts = {}
            for t in tables:
                try:
                    counts[t] = conn.execute(
                        f"SELECT COUNT(*) FROM \"{t}\"").fetchone()[0]
                except Exception:
                    pass
            print(f"  {dbn}: {os.path.getsize(p)//1024} KB tables={counts}")
            if args.fix:
                conn.execute("REINDEX")
                conn.commit()
                report["fixed"].append(f"{dbn}: REINDEX ok")
            conn.close()
        except Exception as e:
            print(f"  {dbn}: ERROR {e}")

    print("== tests ==")
    tfiles = sorted(glob.glob(os.path.join(base, "tests", "test_*.py")))
    print(f"  {len(tfiles)} test files")

    print("== dependencies ==")
    for mod, opt in (("torch", False), ("chess", False), ("numpy", False),
                     ("numba", True), ("ollama", True), ("psutil", True)):
        try:
            __import__(mod)
            print(f"  {mod}: ok")
        except Exception:
            print(f"  {mod}: MISSING{' (optional)' if opt else ''}")

    if args.fix:
        # stale job counters: completed beyond target -> clamp display only
        try:
            from engine.checkpoint_manager import JobManager
            jm = JobManager()
            fixed = jm.fix_stale_counters() if hasattr(
                jm, "fix_stale_counters") else 0
            report["fixed"].append(f"jobs stale counters: {fixed}")
        except Exception as e:
            report["fixed"].append(f"jobs fix skipped: {e}")
        print("== fixed ==")
        for f in report["fixed"]:
            print(f"  {f}")
    return 0


def run_clean_cmd(argv):
    """Safe cache cleanup (§77). Never touches models/datasets/checkpoints/
    games/knowledge/evaluation DBs/jobs."""
    import argparse
    import glob

    parser = argparse.ArgumentParser(prog="main.py clean")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    targets = []
    for root, dirs, files in os.walk(BASE_DIR):
        if ".venv" in dirs:
            dirs.remove(".venv")
        if "archive" in root.split(os.sep):
            continue
        if os.path.basename(root) == "__pycache__":
            targets.append(root)
            continue
        for fn in files:
            if fn.endswith((".pyc", ".pyo", ".tmp")) or fn == ".pytest_cache":
                targets.append(os.path.join(root, fn))
    pc = os.path.join(BASE_DIR, ".pytest_cache")
    if os.path.isdir(pc):
        targets.append(pc)
    # dedupe nested
    targets = sorted(set(targets))
    total = 0
    for t in targets:
        try:
            if os.path.isdir(t):
                total += sum(os.path.getsize(os.path.join(dp, f))
                             for dp, _, fs in os.walk(t) for f in fs)
            else:
                total += os.path.getsize(t)
        except Exception:
            pass
    if args.dry_run:
        print(f"[clean --dry-run] would remove {len(targets)} paths, "
              f"{total//1024} KB:")
        for t in targets[:30]:
            print(f"  {os.path.relpath(t, BASE_DIR)}")
        if len(targets) > 30:
            print(f"  ... +{len(targets)-30} more")
        return 0
    import shutil
    n = 0
    for t in targets:
        try:
            if os.path.isdir(t):
                shutil.rmtree(t)
            else:
                os.remove(t)
            n += 1
        except Exception:
            pass
    print(f"[clean] removed {n}/{len(targets)} paths, {total//1024} KB freed")
    return 0


def run_knowledge(argv):
    import argparse

    from engine.knowledge.config import KnowledgeConfig
    from engine.knowledge.db import KnowledgeDB

    parser = argparse.ArgumentParser(prog="main.py knowledge")
    parser.add_argument("action", nargs="?", default="stats",
                        help="stats|top|novel|hard|winning|errors|patterns|"
                             "regressions|mine|maintain")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--order", default="")
    parser.add_argument("--positions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--teacher", default=os.environ.get("STOCKFISH_PATH"))
    parser.add_argument("--model", default="")
    parser.add_argument("--teacher-model", default="")
    args = parser.parse_args(argv)

    db = KnowledgeDB()
    action = (args.action or "stats").lower()

    if action == "stats":
        import json
        stats = db.stats()
        print("[knowledge] stats")
        for k, v in stats.items():
            print(f"  {k:<20} {v:,}")
        pats = db.pattern_stats()[:10]
        if pats:
            print("[knowledge] top patterns")
            for p in pats:
                print(f"  {p['pattern']:<20} seen={p['seen']:<6} "
                      f"acc={p['accuracy']:.2f} score={p['score']:.2f} "
                      f"weight={p['weight']:.2f}")
        return 0

    if action in ("top", "novel", "hard", "winning", "errors"):
        table = {"top": "winning_positions", "novel": "novel_positions",
                 "hard": "hard_positions", "winning": "winning_positions",
                 "errors": "model_errors"}[action]
        default_order = {"winning_positions": "cp", "novel_positions": "novelty",
                         "hard_positions": "hard",
                         "model_errors": "repeats"}[table]
        rows = db.top(table, args.order or default_order, args.limit)
        print(f"[knowledge] {action} ({len(rows)} rows from {table})")
        for r in rows:
            keys = [k for k in ("fen", "pos_hash", "tier", "hard", "novelty",
                                "cp", "repeats", "best_move", "model_version",
                                "priority") if k in r]
            print("  " + " | ".join(f"{k}={r[k]}" for k in keys))
        return 0

    if action == "patterns":
        from engine.knowledge.sampler import KnowledgeSampler
        sampler = KnowledgeSampler(db, KnowledgeConfig())
        print("[knowledge] pattern weights (weakness -> sampling weight)")
        for pat, w in sorted(sampler.pattern_weights().items(),
                             key=lambda x: -x[1])[:args.limit]:
            print(f"  {pat:<20} weight={w}")
        print("[knowledge] weakest patterns")
        for p in sampler.weakest_patterns(5):
            print(f"  {p['pattern']:<20} acc={p['accuracy']:.2f} "
                  f"seen={p['seen']}")
        return 0

    if action == "regressions":
        rows = db._conn.execute(
            "SELECT pos_hash,model_version,repeats,cp_loss FROM model_errors "
            "WHERE status IN ('REPEATED','REGRESSED') ORDER BY repeats DESC "
            "LIMIT ?", (args.limit,)).fetchall()
        print(f"[knowledge] regressions/repeated errors: {len(rows)}")
        for r in rows:
            print(f"  {r['pos_hash'][:16]} {r['model_version']} "
                  f"repeats={r['repeats']} cp_loss={r['cp_loss']:.0f}")
        rows2 = db._conn.execute(
            "SELECT pos_hash,kind FROM replay_samples WHERE status='REGRESSED'"
            " LIMIT ?", (args.limit,)).fetchall()
        for r in rows2:
            print(f"  regressed sample {r['pos_hash'][:16]} kind={r['kind']}")
        return 0

    if action == "maintain":
        rep = db.maintenance()
        print("[knowledge] maintenance complete")
        for k, v in rep.items():
            print(f"  {k}: {v}")
        return 0

    if action == "mine":
        from engine.checkpoint_manager import reset_shutdown_flag
        from engine.knowledge.pipeline import KnowledgeMiner
        from evaluation_system import generate_positions

        reset_shutdown_flag()
        cfg = KnowledgeConfig()
        workers = args.workers or cfg.default_workers
        # FAST build: positions only, no teacher in main process (§34).
        # Dedicated shard dir per (positions, seed): never collides with
        # evaluate jobs or other mine runs; resume-safe via same mechanism.
        import hashlib
        from engine.checkpoint_manager import ShardManager
        from config import DATA_DIR
        fb_key = hashlib.blake2b(
            f"{args.positions}:{args.seed}".encode(),
            digest_size=8).hexdigest()
        fb_dir = os.path.join(DATA_DIR, "datasets", "fastbuild", fb_key)
        fb_job = f"fastbuild_{fb_key}"
        print(f"[knowledge] FAST build: {args.positions:,} positions "
              f"(seed={args.seed})", flush=True)
        fens = [f for f, _ in generate_positions(
            args.positions, seed=args.seed, max_plies=100,
            job_id=fb_job, shard_dir=fb_dir)]
        print(f"[knowledge] built {len(fens):,}, mining with "
              f"{workers} HQ workers...", flush=True)
        pool = None
        try:
            from engine.knowledge.teachers import TeacherPool
            pool = TeacherPool(workers=workers,
                               stockfish_path=args.teacher,
                               model_path=args.teacher_model or args.model
                               or None)
            print(f"[knowledge] teacher backend: {pool.kind}", flush=True)
        except Exception as e:
            print(f"[knowledge] pool unavailable ({e}), single mode",
                  flush=True)
        try:
            miner = KnowledgeMiner(cfg, db, _JM,
                                   model_version=args.model or "v8_3m_strong")
            stats = miner.mine_positions(
                fens, source="knowledge_mine",
                model_path=args.model or None, pool=pool,
                stockfish_path=args.teacher,
                teacher_model_path=args.teacher_model or None)
        finally:
            if pool is not None:
                pool.close()
        print("[knowledge] done:")
        for k, v in stats.items():
            print(f"  {k:<16} {v:,}")
        return 0

    print(f"Unknown knowledge action: {action}")
    return 2



def run_ollama_bench_cmd(argv):
    """Benchmark the model against a local Ollama LLM (Qwen 2.5 3B).

    Strictly a measurement tool: it never feeds LLM moves into training.
    Illegal LLM moves forfeit; games where our own side had to fall back are
    excluded and reported separately. Score and win rate are printed as two
    different numbers with confidence intervals.
    """
    import argparse
    import json
    from engine.ollama_bench import (OllamaBenchConfig, run_ollama_benchmark,
                                     save_report)

    parser = argparse.ArgumentParser(prog="main.py ollama-bench")
    parser.add_argument("--model", default="models/best.pt")
    parser.add_argument("--llm", default="qwen2.5-3b",
                        choices=["qwen2.5-3b", "qwen2.5-1.5b"])
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--time-ms", type=int, default=1000)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument("--host", default="")
    parser.add_argument("--out", default="reports/ollama_bench.json")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    cfg = OllamaBenchConfig(model_key=args.llm, games=args.games,
                            time_control_ms=args.time_ms,
                            depth_cap=args.depth, max_plies=args.max_plies,
                            seed=args.seed, host=args.host)

    def _prog(done, total):
        print("\r[ollama] %d/%d games" % (done, total), end="", flush=True)

    rep = run_ollama_benchmark(args.model, cfg, progress_cb=_prog)
    print()
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print("=" * 72)
        print("OLLAMA BENCHMARK  model=%s  llm=%s" % (args.model, args.llm))
        print("=" * 72)
        if not rep.get("available"):
            print("UNAVAILABLE:", rep.get("message"))
            print("Nothing was measured - no score is claimed.")
        else:
            print("games scored      : %d (excluded fallbacks: %d)"
                  % (rep["games"], rep["games_excluded_fallback"]))
            print("W/D/L             : %d/%d/%d"
                  % (rep["wins"], rep["draws"], rep["losses"]))
            print("SCORE  (W+0.5D)/N : %.4f  CI95=%s"
                  % (rep["score"], rep["score_ci"]))
            print("WINRATE W/N       : %.4f" % rep["win_rate"])
            print("decisive/draw     : %.3f / %.3f"
                  % (rep["decisive_rate"], rep["draw_rate"]))
            print("ELO estimate      : %+.1f  CI95=[%+.1f, %+.1f]"
                  % (rep["elo"], rep["elo_ci"]["lo"], rep["elo_ci"]["hi"]))
            print("LLM illegal moves : %d" % rep["illegal_llm_moves"])
            print("LLM errors        : %d" % rep["llm_errors"])
            print("avg plies / g/s   : %s / %s"
                  % (rep["avg_plies"], rep["games_per_sec"]))
        print("=" * 72)
    save_report(rep, args.out)
    print("[ollama] report saved: %s" % args.out)
    return 0


def run_arena_cmd(argv):
    # Headless access to the honest AI-vs-AI arena.
    # Subcommands:
    #   models              list every discovered model + real status
    #   health <model_id>   run a real 100-position health check
    #   match <A> <B>       run a real match (no fallback, no substitution)
    #   leaderboard         show Elo / W-D-L / invalid / errors per model
    import argparse
    from arena.registry import get_registry
    from arena.health import run_health_check, format_health_report
    from arena.store import ArenaStore
    parser = argparse.ArgumentParser(prog="main.py arena")
    parser.add_argument("action", nargs="?", default="models",
                        choices=["models", "health", "match", "leaderboard"])
    parser.add_argument("model_a", nargs="?")
    parser.add_argument("model_b", nargs="?")
    parser.add_argument("--games", type=int, default=100)
    _thr_default = 0.70
    try:
        from training.version_policy import PROMOTION_WIN_RATE_THRESHOLD as _t
        _thr_default = float(_t)
    except Exception:
        pass
    parser.add_argument("--threshold", type=float, default=_thr_default)
    parser.add_argument("--min-games", type=int, default=100, dest="min_games")
    parser.add_argument("--movetime", type=int, default=200)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--max-plies", type=int, default=300)
    args = parser.parse_args(argv)

    reg = get_registry()
    models = reg.discover()

    if args.action == "models":
        print(f"{'PROVIDER':<12} {'ID':<44} {'STATUS':<15} {'SIZE':<8} PARAMS")
        for m in models:
            print(f"{m['provider']:<12} {m['id']:<44} {m['status']:<15} "
                  f"{m['size_label'] or '':<8} {m['parameters'] or ''}")
        print(f"\ntotal: {len(models)} | ollama reachable: "
              f"{reg.ollama_reachable}")
        return 0
    if args.action == "health":
        if not args.model_a:
            print("usage: main.py arena health <model_id>")
            return 2
        adapter = reg.get(args.model_a)
        if adapter is None:
            from arena.registry import resolve_adapter
            adapter, _ = resolve_adapter(args.model_a)
        if adapter is None:
            print(f"unknown model: {args.model_a}")
            return 2
        report = run_health_check(adapter)
        print(format_health_report(report))
        return 0 if report.get("ready") else 1
    if args.action == "leaderboard":
        store = ArenaStore()
        rows = store.all_ratings()
        if not rows:
            print("(no completed matches yet)")
            return 0
        print(f"{'MODEL':<40} {'ELO':>6} {'GAMES':>6} {'W':>4} {'D':>4} "
              f"{'L':>4} {'INV':>4} {'ERR':>4}")
        for r in rows:
            print(f"{str(r['model_id'])[-40:]:<40} {r['elo']:>6.0f} "
                  f"{r['games']:>6} {r['wins']:>4} {r['draws']:>4} "
                  f"{r['losses']:>4} {r['invalid']:>4} {r['errors']:>4}")
        return 0
    if args.action == "match":
        if not args.model_a or not args.model_b:
            print("usage: main.py arena match <model_a> <model_b>")
            return 2
        from arena.registry import resolve_adapter
        from arena.benchmark import MatchRunner, MatchConfig
        a = reg.get(args.model_a) or resolve_adapter(args.model_a)[0]
        b = reg.get(args.model_b) or resolve_adapter(args.model_b)[0]
        if a is None or b is None:
            print("unknown model id(s)")
            return 2
        for m in (a, b):
            if not getattr(m, "ready", False):
                m.load()
        cfg = MatchConfig(games=args.games, max_plies=args.max_plies,
                          threshold=args.threshold, min_games=args.min_games,
                          movetime_ms=args.movetime, depth=args.depth)
        runner = MatchRunner(a, b, cfg)
        out = runner.run()
        s = out["summary"]
        print("=" * 72)
        print(f"{getattr(a,'name','?')} vs {getattr(b,'name','?')}")
        print(f"games(valid): {s['valid_games']}  "
              f"W/D/L: {runner.wins}/{runner.draws}/{runner.losses}  "
              f"invalid: {runner.invalid}  errors: {runner.errors}")
        print(f"win rate: {s['win_rate']*100:.2f}%  elo: {s['elo']:+.1f}  "
              f"passed {int(args.threshold*100)}%: {s['passed']}")
        print(f"wall: {out['wall_time']}s  compute: {out['compute_time']}s")
        print("=" * 72)
        return 0
    return 0

def run_gate_cmd(argv):
    """Evaluate the promotion gate from a candidate-vs-best match result.

    USE THIS instead of promoting by validation loss.
    """
    import argparse
    import json
    from training.gate import GateConfig, evaluate_gate, PromotionLedger
    from config import DATA_DIR
    import os as _os
    parser = argparse.ArgumentParser(prog="main.py gate")
    parser.add_argument("--match-json", default="",
                        help="JSON file with {wins,draws,losses}")
    parser.add_argument("--wins", type=int, default=None)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--losses", type=int, default=None)
    parser.add_argument("--min-games", type=int, default=None)
    parser.add_argument("--stage", default="A",
                        help="promotion stage (A=100, B=250, C=500, FINAL=1000)")
    parser.add_argument("--candidate", default="")
    parser.add_argument("--parent", default="")
    args = parser.parse_args(argv)
    from training.gate import GateConfig as _GC
    if args.min_games is None:
        args.min_games = _GC(stage=args.stage).min_games
    print(f"[gate] Current Gate: Stage {args.stage} | "
          f"Required games: {args.min_games}")

    if args.match_json:
        with open(args.match_json, "r", encoding="utf-8") as f:
            match = json.load(f)
    else:
        if args.wins is None or args.draws is None or args.losses is None:
            print("provide --match-json or all of --wins --draws --losses")
            return 2
        match = {"wins": args.wins, "draws": args.draws,
                 "losses": args.losses}

    dec = evaluate_gate(match, cfg=GateConfig(min_games=args.min_games))
    print("[gate] match:", match)
    print("[gate] score=%.4f elo=%+.1f CI=[%+.1f,%+.1f] games=%d"
          % (dec.score, dec.elo, dec.elo_lo, dec.elo_hi, dec.games))
    print("[gate] verdicts=%s" % dec.verdicts)
    print("[gate] DECISION: %s" % ("PROMOTE" if dec.promote else "REJECT"))
    print("[gate] reason: %s" % dec.reason)
    led = PromotionLedger(_os.path.join(DATA_DIR, "promotion_ledger.jsonl"))
    led.record({"candidate": args.candidate, "parent": args.parent,
                "match": match, "decision": dec.__dict__})
    return 0


def run_replay_cmd(argv):
    """Inspect the priority replay buffer."""
    import argparse
    import json
    from engine.replay import PriorityReplayBuffer
    from config import DATA_DIR
    import os as _os
    parser = argparse.ArgumentParser(prog="main.py replay")
    parser.add_argument("action", nargs="?", default="stats",
                        choices=["stats", "top", "json"])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--path",
                        default=_os.path.join(DATA_DIR, "replay.jsonl"))
    args = parser.parse_args(argv)

    buf = PriorityReplayBuffer(args.path)
    s = buf.stats()
    if args.action == "json":
        print(json.dumps(s, ensure_ascii=False, indent=2))
        return 0
    print("[replay]", args.path)
    print("  records        : %d" % s["records"])
    print("  invalid rows   : %d" % s["invalid_rows"])
    print("  mean priority  : %s" % s["mean_priority"])
    print("  hard records   : %d (%.2f%%)"
          % (s["hard_records"], s["hard_rate"]))
    print("  by source      : %s" % s["by_source"])
    print("  by phase       : %s" % s["by_phase"])
    nz = {k: v for k, v in s["by_error_kind"].items() if v}
    print("  error counters : %s" % nz)
    if args.action == "top":
        top = sorted(buf._records, key=lambda r: r.priority,
                     reverse=True)[:args.limit]
        for r in top:
            print("  p=%7.2f %-18s %-16s %s"
                  % (r.priority, r.source, r.tactical_class, r.fen[:50]))
    return 0


def run_auto_improve_cmd(argv):
    """Iterative improvement: self-play -> mine -> train -> gate -> promote."""
    import argparse
    from training.auto_improve import AutoImproveConfig, AutoImprover
    from config import BEST_MODEL_PATH
    parser = argparse.ArgumentParser(prog="main.py auto-improve")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--games", type=int, default=2000,
                        dest="games_per_iteration")
    parser.add_argument("--max-wall-minutes", type=float, default=0.0)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--time-ms", type=int, default=120)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--gate-games", type=int, default=200)
    parser.add_argument("--current", default=BEST_MODEL_PATH)
    parser.add_argument("--best", default=BEST_MODEL_PATH)
    parser.add_argument("--previous", default="")
    parser.add_argument("--strong", default="")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--positions", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument("--dry-run", action="store_true",
                        help="self-play + mining only, no training/promotion")
    args = parser.parse_args(argv)

    cfg = AutoImproveConfig(
        iterations=args.iterations,
        games_per_iteration=args.games_per_iteration,
        max_wall_minutes=args.max_wall_minutes, max_plies=args.max_plies,
        time_control_ms=args.time_ms, base_depth=args.depth,
        min_gate_games=args.gate_games, seed=args.seed)

    def _prog(ev):
        stage = ev.get("stage", "?")
        if stage == "selfplay":
            st = ev.get("stats", {})
            print("\r[selfplay] %d/%d games decisive=%s hard=%s"
                  % (ev["games"], ev["total"], st.get("decisive", 0),
                     st.get("hard_examples", 0)), end="", flush=True)
        else:
            print("\n[auto-improve] %s: %s"
                  % (stage, {k: v for k, v in ev.items() if k != "stage"}),
                  flush=True)

    train_fn = None
    if not args.dry_run:
        from training.train_v8_3m_strong import main as train_main

        def train_fn(gen, replay, current, out_path, stats):
            import json as _json
            import os as _os
            from dataclasses import asdict as _asdict
            from config import DATA_DIR as _DATA
            data_path = _os.path.join(_DATA, "datasets",
                                      "gen%d_replay.jsonl" % gen)
            _os.makedirs(_os.path.dirname(data_path), exist_ok=True)
            n = min(args.positions, max(2000, len(replay._records)))
            rows = replay.sample(n)
            with open(data_path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(_json.dumps({
                        "fen": r.fen,
                        "best_move": r.target_move or r.played_move,
                        "value": r.value_target,
                        "alternatives": r.alternatives,
                        "win_probability": 0.5,
                        "mate_target": 0.5,
                        "conversion": 0.0,
                        "tactical": 0.0,
                    }, ensure_ascii=False) + "\n")
            train_main(["--teacher", current, "--data", data_path,
                        "--positions", str(args.positions),
                        "--epochs", str(args.epochs), "--out", out_path,
                        "--parent", current,
                        "--dataset-version", "gen%d" % gen])
            return out_path

    imp = AutoImprover(cfg, best_path=args.best, progress_cb=_prog)
    hist = imp.run(current_path=args.current, best_path=args.best,
                   previous_path=args.previous, strong_path=args.strong,
                   train_fn=train_fn)
    print()
    print("[auto-improve] generations run: %d" % len(hist))
    for g in hist:
        dec = g.get("decision", {})
        print("  gen %s: promote=%s score=%s reason=%s"
              % (g["generation"], g.get("promoted"), dec.get("score"),
                 dec.get("reason")))
    return 0


def print_help():
    print("""
Chess AI / ChessNNUE

Usage:
  python main.py
  python main.py web
  python main.py cli
  python main.py uci
  python main.py v8-train
  python main.py train
  python main.py selfplay
  python main.py tournament
  python main.py analyze
  python main.py benchmark
  python main.py evaluate
  python main.py research
  python main.py jobs
  python main.py resume
  python main.py knowledge stats|top|novel|hard|winning|errors|patterns|regressions|mine|maintain
  python main.py fast-eval --model <ckpt> [--opponent material] [--preset quick]
  python main.py fast-decisive-eval --model <ckpt> [--opponent material]
  python main.py conversion-eval [--count 2000]
  python main.py benchmark-fast --games 100000 [--auto] [--mode games|throughput]
  python main.py train-eval --model <ckpt> [--opponent material]
  python main.py leaderboard
  python main.py regressions
  python main.py audit [--fix]
  python main.py auto-improve [--iterations 3] [--games 2000]
  python main.py gate --match-json m.json | --wins W --draws D --losses L
  python main.py ollama-bench --model models/best.pt --llm qwen2.5-3b --games 200
  python main.py arena models
  python main.py arena health <model_id>
  python main.py arena match <model_a> <model_b> [--games 100]
  python main.py arena leaderboard
  python main.py replay stats|top|json
  python main.py clean [--dry-run]
  python main.py screen-control
  python main.py both
  python main.py screen-auto
""")


def main():
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else "both"
    if cmd in ("help", "--help", "-h"):
        print_help()
        return 0
    if _torch_application_control_blocked():
        if cmd in ("both", "all", "web", "gui", "play", "screen-control",
                   "screen-ui", "screen-auto", "screen", "autoplay"):
            os.environ["CHESSNNUE_SAFE_STOCKFISH_ONLY"] = "1"
            print("Windows App Control блокирует PyTorch. Продолжаю в безопасном "
                  "режиме Stockfish; NNUE и Ollama отключены.", flush=True)
            if cmd in ("screen-control", "screen-ui"):
                return run_screen_control()
        else:
            print("Windows App Control блокирует PyTorch. Эта команда требует "
                  "NNUE; запустите main.py screen-control для Stockfish.",
                  file=sys.stderr, flush=True)
            return 2

    ensure_ready()

    if len(sys.argv) < 2:
        cmd = "both"
        rest = []
    else:
        cmd = sys.argv[1].lower()
        rest = sys.argv[2:]

    if cmd in ("web", "gui", "play"):
        run_web_gui()

    elif cmd == "cli":
        run_cli_board(rest)

    elif cmd == "uci":
        run_uci()

    elif cmd == "train":
        run_train(rest)

    elif cmd == "selfplay":
        run_selfplay(rest)

    elif cmd == "tournament":
        run_tournament(rest)

    elif cmd == "analyze":
        run_analyze(rest)

    elif cmd == "benchmark":
        run_benchmark(rest)

    elif cmd in ("evaluate", "deep-test", "deep_benchmark"):
        run_evaluate(rest)

    elif cmd == "jobs":
        run_jobs(rest)

    elif cmd == "resume":
        run_resume(rest)

    elif cmd == "knowledge":
        return run_knowledge(rest)

    elif cmd in ("fast-eval", "tournament-fast", "fasteval"):
        return run_fast_eval_cmd(rest)

    elif cmd in ("benchmark-fast", "benchmarkfast"):
        return run_benchmark_fast_cmd(rest)

    elif cmd in ("train-eval", "traineval"):
        return run_train_eval_cmd(rest)

    elif cmd in ("fast-decisive-eval", "decisive-eval", "decisive"):
        return run_decisive_eval_cmd(rest)

    elif cmd in ("conversion-eval", "conversioneval"):
        return run_conversion_eval_cmd(rest)

    elif cmd == "leaderboard":
        return run_leaderboard_cmd(rest)

    elif cmd == "regressions":
        return run_regressions_cmd(rest)

    elif cmd in ("research", "model-audit"):
        run_research(rest)

    elif cmd in ("screen-control", "screen-ui"):
        return run_screen_control()

    elif cmd in ("both", "all"):
        env = os.environ.copy()
        env["CHESSNNUE_READY"] = "1"

        web = subprocess.Popen(
            [
                sys.executable,
                os.path.join(BASE_DIR, "main.py"),
                "web",
            ],
            cwd=BASE_DIR,
            env=env,
        )

        control = subprocess.Popen(
            [
                sys.executable,
                os.path.join(
                    BASE_DIR,
                    "chess_ai_pro_launcher.py",
                ),
            ],
            cwd=BASE_DIR,
            env=env,
        )

        print(
            f"[both] main.py PID={web.pid}",
            flush=True,
        )

        print(
            f"[both] chess_ai_pro_launcher.py PID={control.pid}",
            flush=True,
        )

        try:
            while True:
                if (
                    web.poll() is not None
                    and control.poll() is not None
                ):
                    return max(
                        web.returncode or 0,
                        control.returncode or 0,
                    )

                time.sleep(0.5)

        except KeyboardInterrupt:
            for proc in (web, control):
                if proc.poll() is None:
                    proc.terminate()

            return 0

    elif cmd in ("screen-auto", "screen", "autoplay"):
        return run_screen_auto(rest)

    elif cmd == "v8-train":
        trainer = os.path.join(
            BASE_DIR,
            "training",
            "train_v8_3m_strong.py",
        )

        subprocess.check_call(
            [sys.executable, trainer, *rest],
            cwd=BASE_DIR,
        )

    elif cmd in ("help", "--help", "-h"):
        print_help()

    elif cmd == "audit":
        return run_audit_cmd(rest)

    elif cmd == "clean":
        return run_clean_cmd(rest)

    elif cmd in ("ollama-bench", "qwen-bench", "ollama"):
        return run_ollama_bench_cmd(rest)

    elif cmd in ("gate", "promote-check"):
        return run_gate_cmd(rest)

    elif cmd == "replay":
        return run_replay_cmd(rest)

    elif cmd in ("auto-improve", "auto_improve", "improve"):
        return run_auto_improve_cmd(rest)

    elif cmd == "arena":
        return run_arena_cmd(rest)

    else:
        print(f"Unknown command: {cmd}")
        print_help()
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
