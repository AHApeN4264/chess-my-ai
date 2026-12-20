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
not every unreviewed move of a game. A failed job is diagnosed; a later move
can restart Stockfish. No retry of the failed job or persistent queue is provided.

## Release gates still open

Run the full suite in an environment with the ML and desktop dependencies.
Verify real capture, DPI, orientation, Tk overlay lifecycle and IPC on Windows;
run a live Stockfish review and an external Vision disconnect/reconnect trial.
There is no verified latency baseline. OCR and some optional launcher report
imports still reference modules absent from this checkout. Validate ELO
recovery/concurrency and JSON/SQLite agreement independently of the tested
same-key JSON replay guard. Do not treat smoke success as release approval.
