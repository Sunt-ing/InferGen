from __future__ import annotations

import argparse
import datetime
import fcntl
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from hubenv import normalize_quoted_paths  # noqa: E402

PYTHON = sys.executable
_PROCESS_START = time.time()
_RUN_START = None

NORMALIZED_ENV = {}
PAIR_LEFT_OUT = ()
DECLARED_PAIR = None
HEADER_PYTHON = None
PAIR_ALLOW_ENV = 'INFERGEN_ALLOW_MISMATCHED_PAIR'
SELECTION_ENV = 'INFERGEN_GATE_SELECTION'
PIN_REASON = re.compile(r'declared pair|wrong pair|hf-matrix\.json declares', re.I)

DECLARED_ROWS = frozenset()

OPTIONAL = frozenset({'cache-block-cost.json'})
NOT_CHEAP = frozenset()
ATOMIC = frozenset({'cache-strategy.json', 'state-plan.json'})
DEFERRED_SCRIPTS = frozenset()

BASELINE = [
    ('package.py', 'package.json', 5, 5, ('--output',)),
    ('suite.py', 'coverage.json', 14, 14),
    ('extended_suite.py', 'extended-coverage.json', 9, 9),
    ('comprehensive_suite.py', 'comprehensive-coverage.json', 17, 17),
    ('edge_cases.py', 'edge-cases.json', 9, 9),
    ('agent_patterns.py', 'agent-patterns.json', 6, 6),
    ('real_model_variants.py', 'real-model-variants.json', 9, 9),
    ('sliding_window.py', 'sliding-window.json', 36, 36),
    ('transformers_output_head.py', 'transformers-output-head.json', 9, 9),
    ('low_precision.py', 'low-precision.json', 4, 4),
    ('sampler_equivalence.py', 'sampler-equivalence.json', 8, 8),
    ('fallback_families.py', 'fallback-families.json', 21, 21),
    ('yoco.py', 'yoco.json', 7, 7),
    ('block_stepping.py', 'block-stepping.json', 26, 26),
    ('ssm_conv_repro.py', 'ssm-conv-repro.json', 4, 4),
    ('length_axis_repro.py', 'length-axis-repro.json', 5, 5),
    ('running_scan_repro.py', 'running-scan-repro.json', 3, 3),
    ('diffusion_block_revise.py', 'diffusion-block-revise.json', 6, 6),
    ('sequence_runtime.py', 'sequence-runtime.json', 3, 3),
    ('plan_vs_manual.py', 'cache-plan.json', 11, 11),
    ('state_table.py', 'state-plan.json', 9, 9),
    ('block_table.py', 'block-table.json', 296, 296),
    ('prefix_fork_cow.py', 'prefix-fork-cow.json', 16, 16),
    ('prefix_fork_cow.py', 'prefix-fork-cow-acceptance.json', 1, 1,
     ('--acceptance', '--output')),
    ('paged_batch.py', 'paged-batch.json', 28, 28),
    ('determinism.py', 'determinism.json', 10, 10),
    ('vllm_emit.py', 'vllm-emit.json', 2, 2),
    ('plan_split_check.py', 'plan-split-check.json', 84, 84),
    ('cache_policy.py', 'cache-strategy.json', 10, 10),
    ('cache_attribution.py', 'cache-attribution.json', 6, 6,
     ['--wide', '--only', 'gpt2_kv', '--only', 'gpt2_shared_prefix',
      '--only', 'yoco_perlayer_kv', '--only', 'yoco_shared_kv', '--only',
      'window_truncated', '--only', 'linear_kda_inplace']),
    ('cache_block_cost.py', 'cache-block-cost.json', 6, 6),
    ('parallel_dp.py', 'parallel-dp.json', 36, 36),
    ('pp_layer_owner.py', 'pp-layer-owner.json', 3, 3),
    ('tp_shard_map.py', 'tp-shard-map.json', 9, 9),
    ('tp_shard_map.py', 'tp-shard-map-intralayer.json', 6, 6,
     ('--intralayer', '--output')),
    ('parallel_pp.py', 'parallel-pp.json', 5, 5),
    ('parallel_pp_run.py', 'parallel-pp-run.json', 4, 4),
    ('vllm_e2e_paged.py', 'vllm-paged.json', 9, 9),
    ('vllm_e2e_specs.py', 'vllm-specs.json', 4, 4),
    ('restore_fidelity.py', 'restore-fidelity.json', 2, 2),
    ('modded_nanogpt_plan.py', 'modded-nanogpt-plan.json', 1, 1),
    ('native_batched_decode.py', 'native-batched-decode.json', 14, 14),
]

COST = {
    'package.json': 3.6, 'coverage.json': 59.4,
    'extended-coverage.json': 45.9, 'comprehensive-coverage.json': 105.0,
    'edge-cases.json': 31.4, 'agent-patterns.json': 24.6, 'real-model-variants.json': 44.4,
    'sliding-window.json': 18.0, 'transformers-output-head.json': 60.0,
    'low-precision.json': 32.2, 'sampler-equivalence.json': 27.3,
    'fallback-families.json': 33.0, 'yoco.json': 142.0, 'block-stepping.json': 6.0,
    'ssm-conv-repro.json': 5.7, 'length-axis-repro.json': 4.9,
    'running-scan-repro.json': 4.6, 'diffusion-block-revise.json': 3.1,
    'sequence-runtime.json': 22.2, 'cache-plan.json': 189.1, 'state-plan.json': 29.4,
    'block-table.json': 49.4, 'prefix-fork-cow.json': 1.0,
    'prefix-fork-cow-acceptance.json': 1.0, 'paged-batch.json': 62.7,
    'determinism.json': 57.1, 'vllm-emit.json': 16.4, 'plan-split-check.json': 1.0,
    'cache-strategy.json': 80.4, 'cache-attribution.json': 29.0,
    'cache-block-cost.json': 32.0, 'parallel-dp.json': 87.0, 'pp-layer-owner.json': 7.7,
    'tp-shard-map.json': 6.5, 'tp-shard-map-intralayer.json': 6.5, 'parallel-pp.json': 8.4,
    'parallel-pp-run.json': 14.0,
    'vllm-paged.json': 17.6, 'vllm-specs.json': 14.9,
    'restore-fidelity.json': 6.0, 'modded-nanogpt-plan.json': 18.1,
    'native-batched-decode.json': 8.0,
}

def environment(jobs=None):
    def installed(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    record = {
        'python': platform.python_version(),
        'torch': installed('torch'),
        'transformers': installed('transformers'),
        'measured_at': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    }
    if jobs is not None:
        record['jobs'] = jobs
    return record

def matrix_facts(kind):
    data = json.loads((HERE / 'hf-matrix.json').read_text())
    if kind == 'archs':
        facts = sorted(row['arch'] for row in data['rows'])
    elif kind == 'counts':
        counted = {}
        for row in data['rows']:
            counted[row['status']] = counted.get(row['status'], 0) + 1
        facts = sorted(counted.items())
    elif kind == 'rows':
        facts = [(row['arch'], row['status'], row['stage'], row.get('blocker') or '')
                 for row in sorted(data['rows'], key=lambda item: item['arch'])]
    else:
        raise ValueError(f'{kind}: unknown matrix fact kind')
    return {'kind': kind, 'digest': json.dumps(facts, sort_keys=True)}

def source_of(path):
    rel = Path(path).as_posix()
    head = subprocess.run(['git', 'show', f'HEAD:{rel}'], cwd=HERE.parent, capture_output=True)
    if head.returncode == 0:
        return head.stdout, 'HEAD'
    return (HERE.parent / rel).read_bytes(), 'worktree'

def worktree_differs(paths):
    differs = []
    for item in paths:
        path = Path(item)
        path = path if path.is_absolute() else HERE.parent / path
        if not path.exists():
            continue
        try:
            rel = path.resolve().relative_to(HERE.parent.resolve()).as_posix()
        except ValueError:
            continue
        head = subprocess.run(['git', 'show', f'HEAD:{rel}'], cwd=HERE.parent, capture_output=True)
        if head.returncode == 0 and head.stdout != path.read_bytes():
            differs.append(rel)
    return sorted(set(differs))

def input_versions(names):
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE.parent, text=True).strip()
    dirty = set(subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'],
                                        cwd=HERE.parent, text=True).splitlines())
    return {
        name: revision + (':working-tree' if name in dirty or 'tests/' + name in dirty else '')
        for name in names if (HERE.parent / name).exists() or (HERE / name).exists()
    }

def pair_report(only=None):
    header = {}
    matrix = HERE / 'hf-matrix.json'
    if matrix.exists():
        try:
            payload = json.loads(matrix.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = {}
        header = {'transformers': payload.get('transformers'), 'torch': payload.get('torch')}
    running = {}
    for name in ('transformers', 'torch'):
        try:
            running[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            running[name] = None

    def public(text):
        return (text or '').split('+')[0]

    mismatched = sorted(
        name for name in header
        if header[name] and running.get(name)
        and (public(running[name]) != public(header[name])
             if name == 'torch' else running[name] != header[name])
    )
    at_risk = sorted({
        spec[1] for spec in BASELINE
        if spec[1] in DECLARED_ROWS
        and (only is None or any(name in spec[0] for name in only))
    })
    return {'header': header, 'running': running, 'mismatched': mismatched, 'rows_at_risk': at_risk}

def pair_refusal(script):
    report = pair_report()
    if not report['mismatched'] or os.environ.get(PAIR_ALLOW_ENV):
        return None
    print(f'{script}: this interpreter runs {report["running"]}, '
          f'tests/hf-matrix.json declares {report["header"]}')
    print(f'{script}: rerun under the declared pair, set ${PAIR_ALLOW_ENV}=1, '
          f'or pass --header-python')
    return 1

def counts(payload):
    if not payload:
        return None, None, None
    if isinstance(payload, dict) and payload.get('not_graded'):
        if payload.get('not_graded_reason'):
            return None, None, None
        return None, None, 'not_graded without not_graded_reason'
    if not isinstance(payload, dict):
        return None, None, f'artifact is {type(payload).__name__}, expected object'
    if payload.get('refused_before_running'):
        return None, None, None
    for key in ('failures', 'problems', 'failed', 'blocked', 'pending'):
        if payload.get(key):
            return None, None, f'artifact reports {key}'
    rows = payload.get('rows', payload.get('cases', []))
    checks = payload.get('checks', [])
    if not isinstance(rows, list) or not isinstance(checks, list):
        return None, None, 'expected arrays of cases and checks'
    if 'case_count' in payload:
        if payload.get('passed') != payload['case_count']:
            return None, None, 'not all cases passed'
        if ('rows' in payload or 'cases' in payload or 'checks' in payload) and len(rows or checks) != payload['case_count']:
            return None, None, 'case count disagrees with artifact'
    checks = list(checks)
    verdicts = {field for row in rows if isinstance(row, dict) for field in ('status', 'passed') if field in row}
    for row in rows:
        if not isinstance(row, dict) or not row:
            return None, None, 'artifact contains an unsuccessful case'
        row_checks = row.get('checks', [])
        if not isinstance(row_checks, list):
            return None, None, 'expected an array of checks'
        has_verdict = bool(verdicts) and verdicts.issubset(row)
        if not has_verdict and not row_checks:
            return None, None, 'artifact row lacks an explicit verdict'
        if row.get('status', 'passed') != 'passed' or row.get('passed', True) is not True:
            return None, None, 'artifact contains an unsuccessful case'
        checks.extend(row_checks)
    for name, group in payload.items():
        if name.endswith('_checks') and isinstance(group, list):
            checks.extend(group)
    if any(not isinstance(check, dict) or not {'passed', 'ok', 'status', 'problems'}.intersection(check)
           or check.get('problems', []) != [] or check.get('passed', True) is not True
           or check.get('ok', True) is not True or check.get('status', 'passed') != 'passed' for check in checks):
        return None, None, 'artifact contains an unsuccessful check'
    if 'check_count' in payload and len(checks or rows) != payload['check_count']:
        return None, None, 'check count disagrees with artifact'
    has_passes = payload.get('checks_passed') is not None
    has_total = payload.get('check_count') is not None
    if has_passes and has_total:
        return payload['checks_passed'], payload['check_count'], None
    malformed = None
    if has_passes or has_total:
        present = 'checks_passed' if has_passes else 'check_count'
        missing = 'check_count' if has_passes else 'checks_passed'
        malformed = f'{present} without {missing}'
    passed = payload.get('passed', payload.get('counts', {}).get('passed'))
    total = payload.get('case_count', payload.get('count'))
    return passed, total, malformed

def run_one(script, out_json, argv=()):
    path = HERE / out_json
    path.unlink(missing_ok=True)
    started = time.time()
    interpreter = HEADER_PYTHON if out_json in DECLARED_ROWS and HEADER_PYTHON else PYTHON
    env = dict(os.environ)
    if HEADER_PYTHON:
        env['INFERGEN_HEADER_PYTHON'] = HEADER_PYTHON
    for name in ('HF_HOME', 'HF_DATASETS_CACHE', 'HUGGINGFACE_HUB_CACHE', 'HF_HUB_CACHE'):
        if env.get(name):
            env[name] = env[name].strip("'\"")
    began = started - (_RUN_START if _RUN_START is not None else _PROCESS_START)
    proc = subprocess.run([interpreter, str(HERE / script), *argv],
                          capture_output=True, text=True, env=env)
    seconds = time.time() - started
    fresh = path.exists()
    payload = None
    if fresh:
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            payload = None
    passed, total, malformed = counts(payload)
    ungraded_reason = None
    stack = None
    if isinstance(payload, dict):
        if payload.get('refused_before_running'):
            ungraded_reason = 'refused_before_running'
        elif payload.get('not_graded'):
            ungraded_reason = payload.get('not_graded_reason') or 'not_graded without a reason'
        recorded = payload.get('environment') or {}
        stack = {k: recorded.get(k) for k in ('python', 'torch', 'transformers') if recorded.get(k)}
    receipt_argv = []
    redact_next = False
    for item in argv:
        if redact_next:
            receipt_argv.append(Path(item).name)
            redact_next = False
            continue
        receipt_argv.append(item)
        if item == '--output':
            redact_next = True
    return dict(
        script=script, output=out_json, argv=receipt_argv,
        ungraded_reason=ungraded_reason, pinned_stack=stack,
        interpreter=('header-python' if interpreter != PYTHON else None),
        exit_code=proc.returncode, seconds=round(seconds, 1),
        started_offset=round(began, 2), finished_offset=round(began + seconds, 2),
        passed=passed, total=total, malformed=malformed, fresh_artifact=fresh,
    )

def partition(specs, count):
    group = [i for i, spec in enumerate(specs) if spec[1] in ATOMIC]
    singles = [i for i, spec in enumerate(specs) if spec[1] not in ATOMIC]
    priced = sorted(c for c in (COST.get(spec[1]) for spec in specs) if c is not None)
    default = priced[len(priced) // 2] if priced else 1.0
    items = []
    if group:
        items.append((sum(COST.get(specs[i][1], default) for i in group), group))
    items += [(COST.get(specs[i][1], default), [i]) for i in singles]
    items.sort(key=lambda item: (-item[0], item[1][0]))
    shards = [[] for _ in range(count)]
    loads = [0.0] * count
    for cost, rows in items:
        lightest = min(range(count), key=lambda i: (loads[i], i))
        shards[lightest].extend(rows)
        loads[lightest] += cost
    return [sorted(shard) for shard in shards]

def selected(args):
    specs = []
    for spec in BASELINE:
        script, out_json, want, total = spec[:4]
        argv = list(spec[4]) if len(spec) > 4 else []
        if argv:
            if argv[-1] == '--output':
                argv = argv[:-1]
            argv += ['--output', str(HERE / out_json)]
        if out_json in PAIR_LEFT_OUT:
            continue
        named = bool(args.only) and any(name in script for name in args.only)
        if args.only and not named:
            continue
        if out_json in OPTIONAL and not named and not args.include_optional:
            continue
        if args.cheap is not None and not named:
            if out_json in NOT_CHEAP or COST.get(out_json, float('inf')) > args.cheap:
                continue
        specs.append((script, out_json, want, total, argv))
    return specs

def schedule(specs, jobs):
    deferred = [(i, s) for i, s in enumerate(specs) if s[0] in DEFERRED_SCRIPTS]
    live = [(i, s) for i, s in enumerate(specs) if s[0] not in DEFERRED_SCRIPTS]
    if jobs <= 1:
        for i, s in live:
            yield i, run_one(s[0], s[1], s[4])
        for i, s in deferred:
            yield i, run_one(s[0], s[1], s[4])
        return
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(run_one, s[0], s[1], s[4]): i for i, s in live}
        for future in as_completed(pending):
            yield pending[future], future.result()
    for i, s in deferred:
        yield i, run_one(s[0], s[1], s[4])

def row_status(row, ok):
    if ok:
        return 'passed'
    if row.get('exit_code') not in (None, 0) and row.get('ungraded_reason') != 'refused_before_running':
        return 'regressed'
    if not row.get('malformed') and row.get('passed') is None and row.get('total') is None:
        return 'not-measured'
    return 'regressed'

def grade(row, want, total):
    row['declared'] = f'{want}/{total}'
    row['expected'] = f'{want}/{total}'
    if isinstance(row['passed'], bool) and not row.get('malformed'):
        row['malformed'] = 'passed is a boolean; a suite must report a count'
    graded = f"{row['passed']}/{row['total']}"
    ok = (row.get('exit_code') == 0 and not row.get('ungraded_reason') and not row.get('malformed') and row.get('fresh_artifact')
          and isinstance(row['passed'], int) and isinstance(row['total'], int)
          and graded == row['declared'])
    row['status'] = 'passed' if ok else row_status(row, ok)
    if row['status'] == 'not-measured':
        if row.get('ungraded_reason') == 'refused_before_running' or PIN_REASON.search(
                str(row.get('ungraded_reason') or '')):
            row['not_measured_kind'] = 'wrong-side-of-pin'
        else:
            row['not_measured_kind'] = 'no-count-recorded'
    if graded != row['declared']:
        row['note'] = (f"artifact says {graded}, BASELINE declared {row['declared']}; "
                       f"run `--suggest` to print updated tuple")
    return row

def receipt_mode(args):
    if args.whole_gate:
        return '--whole-gate'
    if args.only:
        return '--only'
    if args.cheap is not None:
        return '--cheap'
    if args.shard:
        return '--shard'
    return '--whole-gate'

def _parse_shard(text):
    parts = text.split('/')
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise argparse.ArgumentTypeError('shard must be I/N (e.g. 1/2)')
    index, count = int(parts[0]), int(parts[1])
    if index < 1 or index > count:
        raise argparse.ArgumentTypeError('shard index must be in 1..N')
    return index, count

def parser():
    p = argparse.ArgumentParser(description='Run InferGen regression suites.')
    p.add_argument('--only', nargs='+', help='Run only scripts matching substring(s).')
    p.add_argument('--cheap', type=float, default=None,
                   help='Run only rows priced at or below this many seconds.')
    p.add_argument('--jobs', type=int, default=max(1, min(4, os.cpu_count() or 1)),
                   help='Parallel worker count.')
    p.add_argument('--shard', type=_parse_shard, default=None, help='Run shard I/N.')
    p.add_argument('--whole-gate', action='store_true',
                   help='Require full coverage for exit 0.')
    p.add_argument('--include-optional', action='store_true',
                   help='Include optional recomputation rows.')
    p.add_argument('--header-python', default=os.environ.get('INFERGEN_HEADER_PYTHON'),
                   help='Interpreter with declared torch/transformers pair for DECLARED_ROWS.')
    p.add_argument('--allow-mismatched-pair', action='store_true',
                   help='Run declared rows even if torch/transformers differ from hf-matrix.json.')
    p.add_argument('--preflight', action='store_true',
                   help='Check environment and pair alignment without running suites.')
    p.add_argument('--suggest', action='store_true',
                   help='Print suggested BASELINE tuples from current artifacts.')
    p.add_argument('--list', action='store_true', help='List selected suites and exit.')
    p.add_argument('--receipt', type=Path, default=HERE / 'regression-receipt.json',
                   help='Path to write JSON receipt.')
    return p

def preflight():
    report = pair_report()
    info = {'environment': environment(), 'pair': report, 'baseline_rows': len(BASELINE)}
    print(json.dumps(info, indent=2))
    return 0

def suggest():
    for spec in BASELINE:
        path = HERE / spec[1]
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        passed, total, _ = counts(payload)
        if passed != spec[2] or total != spec[3]:
            print(f"    ({spec[0]!r}, {spec[1]!r}, {passed}, {total}),  # was {spec[2]}/{spec[3]}")
    return 0

def _run(args):
    if not __debug__:
        raise SystemExit("Regression suites require Python assertions")
    global _RUN_START, HEADER_PYTHON, PAIR_LEFT_OUT, DECLARED_PAIR
    run_started_wall = time.time()
    _RUN_START = run_started_wall

    if args.header_python:
        candidate = Path(args.header_python)
        if candidate.exists():
            HEADER_PYTHON = str(candidate)
        else:
            print(f'error: --header-python {args.header_python} not found; using {PYTHON}',
                  file=sys.stderr)

    report = pair_report(args.only)
    DECLARED_PAIR = report['header']
    if report['mismatched'] and not HEADER_PYTHON and not args.allow_mismatched_pair:
        PAIR_LEFT_OUT = tuple(report['rows_at_risk'])
        if PAIR_LEFT_OUT:
            print(f"  pair-drift: this interpreter runs {report['running']}, "
                  f"tests/hf-matrix.json declares {report['header']}")
            print(f"  pair-drift: leaving out {len(PAIR_LEFT_OUT)} row(s) "
                  f"({', '.join(PAIR_LEFT_OUT)}); pass --header-python or --allow-mismatched-pair")
    elif args.allow_mismatched_pair:
        os.environ[PAIR_ALLOW_ENV] = '1'

    specs = selected(args)
    if args.list:
        for script, out_json, want, total, _ in specs:
            print(f'{script:35s} {out_json:40s} expect {want}/{total}  cost={COST.get(out_json, "?")}')
        return 0
    if args.cheap is not None and not specs:
        print(f'error: --cheap {args.cheap:g} matched no row', file=sys.stderr)
        return 2
    if args.only and not specs:
        print(f'error: --only {args.only!r} matched no row in BASELINE', file=sys.stderr)
        return 2
    if args.shard:
        index, count = args.shard
        specs = [specs[i] for i in partition(specs, count)[index - 1]]
        print(f'shard {index}/{count}: {len(specs)} rows', flush=True)

    os.environ[SELECTION_ENV] = json.dumps(sorted(spec[1] for spec in specs))
    graded, regressions, unmeasured = {}, [], []
    for index, row in schedule(specs, args.jobs):
        script, _out, want, total, _argv = specs[index]
        row = grade(row, want, total)
        graded[index] = row
        if row['status'] == 'not-measured':
            unmeasured.append(row)
        elif row['status'] != 'passed':
            regressions.append(row)
        got = 'no count' if row['status'] == 'not-measured' else f"{row['passed']}/{row['total']}"
        print(f"{script:26s} {got:>8s} expect {want}/{total:<3} "
              f"{row['status']:10s} {row['seconds']:6.1f}s", flush=True)
        if row.get('note'):
            print(f"  note: {row['note']}", flush=True)

    rows = [graded[i] for i in sorted(graded)]
    ran_outputs = {r['output'] for r in rows}
    finished = time.time()
    default_rows = len([s for s in BASELINE if s[1] not in OPTIONAL])
    left_out = len([s for s in BASELINE if s[1] not in OPTIONAL and s[1] not in ran_outputs])
    payload = dict(
        generated=time.strftime('%Y-%m-%dT%H:%M:%S'),
        mode=receipt_mode(args),
        covers=f'{len(rows)}/{default_rows}',
        covering=len(rows),
        baseline_rows=default_rows,
        head=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                            text=True, cwd=str(HERE.parent)).stdout.strip(),
        started_at=run_started_wall,
        finished_at=round(finished, 3),
        wall_seconds=round(finished - run_started_wall, 1),
        row_seconds=round(sum(r['seconds'] for r in rows if isinstance(r.get('seconds'), (int, float))), 1),
        jobs=args.jobs,
        suites=len(rows),
        regressions=len(regressions),
        not_measured=len(unmeasured),
        not_measured_rows=[r['script'] for r in unmeasured],
        environment=environment(args.jobs),
        rows=rows,
        selection=sorted(ran_outputs),
        left_out=left_out,
    )
    if PAIR_LEFT_OUT:
        payload['pair_drift'] = {'left_out': list(PAIR_LEFT_OUT), 'declared': DECLARED_PAIR}
    args.receipt.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(dict(suites=len(rows), regressions=len(regressions),
                          not_measured=len(unmeasured), left_out=left_out)))
    return int(bool(regressions or unmeasured or (left_out and receipt_mode(args) == '--whole-gate')))

def main(argv=None):
    global NORMALIZED_ENV
    NORMALIZED_ENV = normalize_quoted_paths(os.environ) or {}
    args = parser().parse_args(argv)
    if args.preflight:
        return preflight()
    if args.suggest:
        return suggest()
    lock_path = HERE / '.regression.lock'
    with lock_path.open('w') as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('error: another regression.py run holds tests/.regression.lock', file=sys.stderr)
            return 2
        return _run(args)

if __name__ == '__main__':
    sys.exit(main())
