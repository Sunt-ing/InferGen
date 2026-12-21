# EXEMPT-REASON: shared measurement helper imported by tests/restore_fidelity.py.

import statistics

def spread_ok(spread_percent, limit=50.0):
    return spread_percent is not None and spread_percent <= limit

def summarise(values):
    ordered = sorted(values)
    median = statistics.median(ordered)
    spread = ((ordered[-1] - ordered[0]) / median * 100.0) if median else None
    return {'median': median, 'min': ordered[0], 'max': ordered[-1],
            'spread_percent': spread}

def refusal(name, summary, limit=50.0):
    if summary.get('spread_percent') is None:
        return f'{name}: no repeats recorded, so the number cannot be checked for reproducibility'
    if spread_ok(summary['spread_percent'], limit):
        return None
    return (f'{name}: spread is {summary["spread_percent"]:.1f}% (median '
            f'{summary["median"]:.4g}, {summary["min"]:.4g}..{summary["max"]:.4g}), '
            f'over the {limit:.0f}% bar, so it is not reproducible enough to quote')
