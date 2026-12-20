from runtime_diagnostics import RuntimeDiagnostics


def test_diagnostics_aggregate_and_bound_samples():
    diagnostics = RuntimeDiagnostics(interval_s=3600, max_keys=2, samples=3)
    diagnostics.issue('capture', 'first')
    diagnostics.issue('capture', 'second')
    diagnostics.issue('capture', 'first', detail='do not publish')
    diagnostics.issue('vision', 'timeout')
    for value in (999, 5, 10, 150):
        diagnostics.timing('recognition', value)
    assert diagnostics.report({}) is None
    report = diagnostics.report({'state': 'WAIT_STABLE'}, force=True)
    assert [row['reason'] for row in report['issues']] == ['first', 'timeout']
    assert report['issues'][0]['count'] == 2
    assert report['slow_stages'] == [dict(stage='recognition', samples=3,
                                         p50_ms=10, p95_ms=150, max_ms=150)]
    assert 'do not publish' not in str(report)
