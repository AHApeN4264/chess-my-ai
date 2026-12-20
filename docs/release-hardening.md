# Release hardening: validation and remaining gates

Base: `6c96dd22887bf9f854af8ccfdcfd54171174554e` (`main`). No version bump.

## Runtime map

- `launcher.py` sets up dependencies and launches GUI/worker modes; the Windows
  screen launcher is `chess_ai_pro_launcher.py`. The active screen class is
  `screen_autoplay.ScreenAutoPlayer`; `screen_autoplay_unified.py` is a separate
  bundled entry point and was not made the canonical runtime.
- Screen capture, geometry, reconstruction and legal ROI tracking feed the
  confirmed board; `screen_authority` reconciles placement against a legal
  successor. `screen_observer` runs capture/recognition separately and
  `screen_selfverify` handles visual proof after input. The native adapter is
  separate from the visual recognizer.
- Hint geometry/events and manual sync requests use filesystem IPC. The active
  launcher starts `gui/hint_overlay.py`. The root and bundled overlays remain.
- The reviewer receives moves after a legal commit, evaluates them on its own
  UCI engine, publishes a Tk result queue and an atomic overlay snapshot, and
  writes offline HTML in `judge_reports` under the autoplay runtime directory.
- `inner_elo.py` holds the ELO JSON/ledger implementation. The screen writer now
  uses `CHESS_ELO_DIR` when set and otherwise the selected runtime directory.

## Validation

Install `requirements-test.txt` in the same environment as application/test
requirements. Run `python tools/run_tests.py`; `-k` expressions can be supplied
as the optional positional selector. `--suite` can point to one test module.
Pytest treats uncaught test-body exceptions as failures, and fixture/setup and
teardown exceptions as errors. Collection errors are reported separately.
The GitHub workflow checks the lightweight release tests on Linux and Windows;
it is not the full screen suite and does not open a Tk window.

The review compares the best root line and the played move with a forced
root search, from the mover's perspective. It shows the minimum achieved
search depth and marks alternative moves uncertain below depth 10. The loss
bands use Stockfish's WDL estimate as a heuristic, not a calibrated estimate
of player skill; no Brilliant label is claimed. HTML covers reviewed moves,
not every unreviewed move of a game. The second pass adds bounded engine recovery and a retained per-game journal (below).

## Release gates still open

Run the full suite in an environment with the ML and desktop dependencies.
Verify real capture, DPI, orientation, Tk overlay lifecycle and IPC on Windows;
run a live Stockfish review and an external Vision disconnect/reconnect trial.
There is no verified latency baseline. OCR and some optional launcher report
imports still reference modules absent from this checkout. Validate ELO
recovery/concurrency and JSON/SQLite agreement independently of the tested
same-key JSON replay guard. Do not treat smoke success as release approval.

## Second pass: retained reviews and manual sync

`judge_reports/<game UUID>.sqlite3` is the source of truth for one review
session. A successful enqueue commits the root, replay history, before/after
FEN, ply and UCI before submitting to Stockfish. Garbage or a failed UCI
response is never counted as a completed evaluation. Two attempts are allowed
for recoverable errors; a missing executable is recorded without retry.
Exit during analysis leaves pending work, and reopening recovers interrupted
`PROCESSING` rows. The generated report uses the same game UUID and is replaced
atomically only when its contents change. Durable rows are retained even when
report generation fails. A new observer does not silently resume a previous
game; recover explicitly **after closing the owning launcher**:

```text
python -m analysis.move_reviewer data/autoplay/judge_reports/<game UUID>.sqlite3 --stockfish <path>
```

This is a single-owner journal, not a multiworker queue. There is no automatic
retention or deletion. Failed rows remain failed and are listed in HTML.
Journal creation and per-move writes can fail on an unwritable/full volume;
failures are surfaced rather than pretending the move was journaled. Runtime
paths and HTML remain local. Avoid adding journals from custom runtime paths to Git.

The hint worker acknowledges the manual request with its original ID, records
when it received it, then publishes checking and the final result. The GUI
ignores replies for earlier requests; repeated clicks while a request is
pending do not enqueue a second one. The protocol does not turn a provisional
recognition into proof of whose turn it is.

### Original collection error inventory (34 modules)

- `torch` absent (11): `advanced_features`, `conversion`, `dashboard_perf`,
  `engine`, `fasteval`, `model`, `policy_alignment`, `search_deadline_reliability`,
  `search_regressions`, `v11_transfer`, `v6_fast_regression`.
- `tkinter` absent (2): `diagnostic_safe_mode`, `hint_wait_runtime`.
- `DISPLAY` absent at PyAutoGUI import (21): `click_modes`, `fantasy_skins`,
  `game_lifecycle`, `hint_observer_recovery`, `hint_screen_fast_path`,
  `hint_user_move`, `input_recovery`, `live_replay`, `realtime_autoplay`,
  `realtime_e2e_fullgame`, `realtime_freshness`, `realtime_recovery_regressions`,
  `recovery_controller`, `runtime_races`, `runtime_repairs`, `screen_authority`,
  `screen_board_style_templates`, `screen_stability`, `startup_regression`,
  `stockfish_engine`, `strength_elo`.

After separating display-dependent input from module import, only
`test_click_modes.py` still requires `DISPLAY` during local collection. That
module imports the real desktop backend directly. Ubuntu Actions uses Xvfb;
only the full job installs CPU PyTorch. The new launcher IPC test additionally
requires the real Tkinter module (it does not create a window). Behind the old
Tk import failure were missing `gui.clipboard` and `gui.desktop_theme` modules;
both are now implemented. The full job runs collected tests even if a module
fails to collect, retains a nonzero exit, and bounds individual test runtime.

### Windows acceptance (interactive, not CI)

Use an allowed local board, a real Stockfish binary and a fresh test profile.
Run `tools/windows_review_acceptance.ps1` to verify the prerequisites and run
the deterministic contracts first. Then start the launcher, confirm a move under
100% and non-100% scaling, move the window, lose and regain focus, check arrow
stability and manual sync in both turns, and finish games by mate and draw. Open
the resulting HTML after closing the launcher. Repeat shutdown during live
analysis and during a capture/Vision wait; verify the specific child PIDs have
exited without affecting any unrelated Stockfish instance. Reopen a retained
journal with the launcher stopped. A passing script is not interactive acceptance.

## Third pass: comparing failures without assuming a green baseline

The clean baseline is `6c96dd22887bf9f854af8ccfdcfd54171174554e`.
In identical local Python 3.11.2 environments *without* X11/Tk/PyTorch, native
collection at the base found 438 cases and 47 collection errors; incoming head
`a900589` found 1,303 cases and 15 errors. This is **not** a CPU-PyTorch/Xvfb
behavioral comparison. In particular the old eager `BEST_MODEL_PATH` check can
prevent a baseline case from reaching its test body; such cases are unknown,
not passes and not proven regressions.

The full Ubuntu job now runs the **same** harness twice (clean archive of each
revision, shared Python environment, Xvfb and engine configuration) and uploads
`base.log`, `branch.log`, both JUnit files and `comparison.tsv` as
`baseline-and-candidate`, even when the candidate exits nonzero. The table
joins by JUnit classname and test name. Matching failures require matching
messages to be provisionally classified `PRE_EXISTING`; missing rows and
changed errors remain `UNKNOWN`. This is not a substitute for root-cause
review. The job's status still reflects the candidate's result.

Native pytest can print a failed call and a teardown error for one test item,
and can count failures from multiple unittest subtests. The custom summary
counts each parent node ID once (`ERRORS` > `FAILED` > `SKIPPED` > `PASSED`),
prints subtest reports separately, and does not claim equality with the native
per-report totals. A skipped subtest alone does not skip the parent.

| Reproduced or inspected case | Classification / action |
| --- | --- |
| `test_clean_config_without_model` | Eager `config.DEVICE` caused PyTorch initialization with it installed. Lazy legacy attribute; exact startup test retained. |
| `test_post_api_ai_move`, `test_post_api_hint`, `test_post_api_set_models` | `ASSET_REQUIRED` for the original NNUE success requests. Added real Stockfish and invalid-model HTTP coverage rather than changing expected status codes. |
| UCI deadline tests with injected `DelayedPolicyEvaluator` | Test exercised UCI scheduling, not weight loading. Injected evaluators no longer require an unrelated V15 file; normal UCI loads stay strict. |
| `TestStockfishWrappers` and `test_strength_elo` engine classes | Wrong OS executable and class-level call to instance `skipTest`. Use the configured or installed real binary; broken configured/startable paths do not pass as skips. |
| `TestGateRecovery::test_logged_qxh5_frame_is_not_adopted_as_the_tracked_position` | `ASSET_REQUIRED`: depends on an ignored capture under `logs/autoplay/input_debug`. If supplied, the original assertions still run. |
| `TestRealtimeProfiles::test_unified_wait_for_opponent_move_handles_{empty,missing}_baseline` | `TEST_DEFECT`: named an absent `tools.legacy` module. Correct root entry point; it needs Tk and a display. |
| `TestOverlayIdentity`, `test_covered_board_reports_covering_window`, foreground scan and Discord/Roblox HWND tests | `ENVIRONMENT` on Linux: Win32-only production gates. Routed selected assertions to Windows CI, not implemented as fake global platform state. |

No checkpoint binaries are tracked and GitHub release listing returned no
releases. `launcher.py` validates a local V8 checkpoint or trains one using
its existing teacher/resume flow; it does not provide evidence of published
V10, V15 or `best.pt` downloads. Only tests with an identified real asset
requirement have been reclassified; the remaining historical failures are
not waived. For an asset-backed run, install the named checkpoint in the
original location, then rerun the same test node. Do not create placeholder
weight files or commit local models or captured user windows.

Journal recovery now enforces single-owner access through a nonblocking
OS lock on a persistent sibling `.lock` file. The file itself is not evidence
of ownership and must not be deleted while a process is active. Both normal
shutdown and process exit release the advisory lock. Report generation
makes at most two attempts per terminal result in one worker; explicit
recovery can rebuild the same HTML afterward without modifying saved scores.

A focused local run of the five requested realtime/recovery/startup modules at
the incoming head produced 264 passes, 50 failures, 1 skip and 20 passing
subtests. The [per-test triage](realtime-pass3-triage.tsv) records the observed
failures and separates verified fixes from unresolved symptoms. This is not
a reconstruction of the previous Actions log: `gh run view --log` failed when
GitHub redirected the download to a network endpoint unavailable in the sandbox.

Two more fixes from this run: clock OCR now calls the existing EasyOCR reader
instead of importing the absent `gui.screen.player_labels` wrapper; the
search/STALL fixture injects the blocked-input gate verdict rather than
reaching for a real broker on a synthetic controller. Both exact tests passed.
