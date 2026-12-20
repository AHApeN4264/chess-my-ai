"""Bounded, thread-safe aggregation for the screen loop's problem reports."""
from collections import OrderedDict, deque
from datetime import datetime, timezone
import math
import threading
import time


class RuntimeDiagnostics:
    def __init__(self, *, interval_s=10, max_keys=64, samples=256):
        if max_keys < 1 or samples < 1:
            raise ValueError('diagnostic limits must be positive')
        self._interval = interval_s
        self._capacity = max_keys
        self._samples = samples
        self._lock = threading.Lock()
        self._last_report = time.monotonic()
        self._timings = OrderedDict()
        self._issues = OrderedDict()

    def _entry(self, store, key, create):
        if key not in store:
            if len(store) >= self._capacity:
                store.popitem(last=False)
            store[key] = create()
        store.move_to_end(key)
        return store[key]

    def issue(self, stage, reason, detail='', level='warning'):
        # Free-form details can contain paths or external response data.
        key = (str(stage)[:80], str(reason)[:160], str(level)[:24])
        with self._lock:
            entry = self._entry(self._issues, key, lambda: {'count': 0})
            entry['count'] += 1
            entry['last_at'] = datetime.now(timezone.utc).isoformat()

    def timing(self, stage, milliseconds):
        value = float(milliseconds)
        if not math.isfinite(value) or value < 0:
            return
        with self._lock:
            self._entry(self._timings, str(stage)[:80],
                        lambda: deque(maxlen=self._samples)).append(value)

    def report(self, context, *, force=False):
        with self._lock:
            now = time.monotonic()
            if not force and now - self._last_report < self._interval:
                return None
            self._last_report = now
            issues = [dict(stage=stage, reason=reason, level=level, **entry)
                      for (stage, reason, level), entry in self._issues.items()]
            timings = {stage: sorted(values) for stage, values in self._timings.items()}
        rows = []
        for stage, values in timings.items():
            rows.append(dict(stage=stage, samples=len(values),
                             p50_ms=values[math.ceil(len(values) * .5) - 1],
                             p95_ms=values[math.ceil(len(values) * .95) - 1],
                             max_ms=values[-1]))
        rows.sort(key=lambda row: row['p95_ms'], reverse=True)
        issues.sort(key=lambda issue: issue['count'], reverse=True)
        return dict(at=datetime.now(timezone.utc).isoformat(), context=dict(context),
                    issues=issues, timings=rows,
                    slow_stages=[row for row in rows if row['p95_ms'] >= 100])
