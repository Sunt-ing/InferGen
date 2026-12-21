'Data parallelism at two replicas: each process holds the whole state.'
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import numeric  # noqa: E402
import torch  # noqa: E402

from infergen.runtime import sequences as runtime
from infergen.runtime import paged as batch_paging

CASE = 'gpt2_kv'
STEPS = (5, 9)
BLOCK_ROWS = 16
UNVERIFIED_RANKS = (8,)
SHARD_STEPS = (5, 9, 7, 11)

def values_of(tensor):
    payload = tensor.detach().to(torch.float64).contiguous() if tensor.is_floating_point() \
        else tensor.detach().contiguous()
    return {'dtype': str(tensor.dtype),
            'shape': list(tensor.shape),
            'values': payload.reshape(-1).tolist()}

def compare_to_reference(got, expected):
    if got.get('shape') != expected.get('shape') or got.get('dtype') != expected.get('dtype'):
        return {'ok': False, 'max_abs': None,
                'why': f"{got.get('shape')} {got.get('dtype')} against "
                       f"{expected.get('shape')} {expected.get('dtype')}"}
    left = torch.tensor(got['values'], dtype=torch.float64)
    right = torch.tensor(expected['values'], dtype=torch.float64)
    limit = numeric.bound(getattr(torch, got['dtype'].split('.')[-1]),
                          numeric.chain(left.numel()))
    reading = numeric.compare(left.reshape(got['shape']), right.reshape(got['shape']),
                              limit['max_abs'], limit['max_rel'])
    return {'ok': reading['ok'], 'max_abs': reading['max_abs'], 'bound': limit['max_abs'],
            'source': limit['source']}

def replica_record(label, steps=STEPS, shard=None):
    import time

    from paged_batch import CASES_BY_NAME, sequence  # the same fixture the batch row uses

    _, factory, d = CASES_BY_NAME[CASE][:3]
    programs = {f's{index}': sequence(factory, d, count) for index, count in enumerate(steps)}
    if shard is not None:
        unknown = sorted(set(shard) - set(programs))
        if unknown:
            raise SystemExit(f'shard {sorted(shard)} names sequences that do not exist: {unknown}')
        programs = {name: programs[name] for name in shard}
    started = time.perf_counter()

    pool = runtime.Sequences(next(iter(programs.values())))
    outputs = {}
    for name, program in programs.items():
        pool.open[name] = program
    for name in programs:
        outputs[name] = {'position': int(pool.open[name].position),
                         'state_bytes': pool.state_bytes(),
                         'shared_bytes': pool.shared_bytes()}

    batch = batch_paging.batch_block_table(programs, BLOCK_ROWS)
    pools = batch_paging.allocate_batch(batch)
    batch_paging.scatter_batch(programs, batch, pools)
    gathered = batch_paging.gather_batch(programs, batch, pools)
    served_seconds = time.perf_counter() - started

    slots = {name: {entry['operand']: list(entry['slots'])
                    for entry in batch['tables'][name]['operands']}
             for name in batch['sequences']}
    return {
        'replica': label,
        'torch': torch.__version__,
        'case': CASE,
        'steps': list(steps),
        'block_rows': BLOCK_ROWS,
        'served_seconds': served_seconds,
        'shard': None if shard is None else list(shard),
        'outputs': outputs,
        'slots': slots,
        'operand_blocks': dict(batch['operand_blocks']),
        'pool_shapes': {operand: list(tensor.shape) for operand, tensor in pools.items()},
        'pool_values': {operand: values_of(tensor) for operand, tensor in pools.items()},
        'gathered': {name: {operand: values_of(tensor) for operand, tensor in per.items()}
                     for name, per in gathered.items()},
        'bank': {name: {operand: values_of(tensor) for operand, tensor in program.bank.items()}
                 for name, program in programs.items()},
    }

def spawn(worker, label, steps=None, shard=None):
    command = [sys.executable, str(Path(__file__)), '--worker', '--label', label]
    if steps is not None:
        command += ['--steps', ','.join(str(value) for value in steps)]
    if shard is not None:
        command += ['--shard', ','.join(shard)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f'replica {label} failed:\n{done.stderr[-2000:]}')
    for line in reversed(done.stdout.splitlines()):
        if line.startswith('{'):
            return json.loads(line)
    raise SystemExit(f'replica {label} printed no record:\n{done.stdout[-1000:]}')

def check(reference, replicas):
    checks = []

    def case(name, passed, detail):
        checks.append({'check': name, 'passed': bool(passed), 'detail': detail})

    for field in ('outputs', 'pool_shapes', 'operand_blocks'):
        same = all(entry[field] == reference[field] for entry in replicas)
        case(f'{field} match the single replica', same,
             {'reference': reference[field], 'replicas': [entry[field] for entry in replicas]})
    for field in ('bank', 'gathered', 'pool_values'):
        worst, bad = 0.0, []
        for entry in replicas:
            for key, got in entry[field].items():
                want = reference[field][key]
                if isinstance(got, dict) and 'values' in got:
                    reading = compare_to_reference(got, want)
                else:
                    per_operand = {operand: compare_to_reference(value, want[operand])
                                   for operand, value in got.items()}
                    worst_here = [entry_['max_abs'] for entry_ in per_operand.values()
                                  if entry_.get('max_abs') is not None]
                    reading = {'ok': all(one['ok'] for one in per_operand.values()),
                               'max_abs': max(worst_here) if worst_here else None,
                               'detail': {operand: one for operand, one in per_operand.items()
                                          if not one['ok']}}
                worst = max(worst, reading.get('max_abs') or 0.0)
                if not reading['ok']:
                    bad.append({'replica': entry['replica'], 'key': key, **reading})
        case(f'{field} agree inside the bound', not bad,
             {'worst_max_abs': worst, 'disagreements': bad[:3]})

    ids = [frozenset((operand, slot)
                     for name, per in entry['slots'].items()
                     for operand, slots in per.items() for slot in slots)
           for entry in [reference] + list(replicas)]
    overlap = all(set(first) & set(second) for first in ids for second in ids if first is not second)
    case('replicas reuse the same block ids', overlap,
         {'ids': [sorted(entry) for entry in ids]})

    for entry in [reference] + list(replicas):
        per_operand = {}
        clash = None
        for name, per in entry['slots'].items():
            for operand, slots in per.items():
                seen = per_operand.setdefault(operand, set())
                if seen & set(slots):
                    clash = (operand, sorted(seen & set(slots)))
                seen |= set(slots)
        case(f"{entry['replica']}: its own sequences hold disjoint blocks", clash is None,
             {'clash': clash, 'slots': entry['slots']})

    for entry in replicas:
        case(f"{entry['replica']}: state is whole, shared bytes zero",
             all(item['shared_bytes'] == 0 for item in entry['outputs'].values()),
             entry['outputs'])
    return checks

def sharded_checks(reference, shards):
    checks = []

    def case(name, passed, detail):
        checks.append({'check': name, 'passed': bool(passed), 'detail': detail})

    served = {}
    for entry in shards:
        names = entry['shard'] or []
        case(f"{entry['replica']}: holds only its shard {names}", 
             sorted(entry['outputs']) == sorted(names),
             {'holds': sorted(entry['outputs']), 'shard': names})
        for name in names:
            served[name] = entry
    missing = sorted(set(reference['outputs']) - set(served))
    case('every sequence of the batch is served by exactly one shard', not missing,
         {'missing': missing, 'served': sorted(served), 'shards': len(shards)})
    for name in sorted(set(reference['outputs']) & set(served)):
        entry = served[name]
        for field in ('bank', 'gathered'):
            case(f'{name} {field} match the single replica', entry[field][name] == reference[field][name],
                 {'reference': reference[field][name], 'shard': entry[field][name]})
        case(f'{name}: position and shared bytes match the single replica',
             (entry['outputs'][name]['position'] == reference['outputs'][name]['position']
              and entry['outputs'][name]['shared_bytes'] == reference['outputs'][name]['shared_bytes']),
             {'reference': reference['outputs'][name], 'shard': entry['outputs'][name]})
        case(f'{name}: the shard holds only its own state',
             entry['outputs'][name]['state_bytes'] <= reference['outputs'][name]['state_bytes'],
             {'shard_state_bytes': entry['outputs'][name]['state_bytes'],
              'batch_state_bytes': reference['outputs'][name]['state_bytes']})
    ids_differ = [name for name in sorted(served)
                  if served[name]['slots'][name] != reference['slots'][name]]
    case('a shard derives its own block ids', bool(ids_differ),
         {'sequences whose ids differ from the batch reference': ids_differ,
          'shard ids': {name: served[name]['slots'][name] for name in sorted(served)},
          'reference ids': {name: reference['slots'][name] for name in sorted(served)}})
    return checks

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--replicas', type=int, default=2)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--label', default='worker')
    parser.add_argument('--steps', default=None,
                        help='comma-separated append counts; the counterexample uses it')
    parser.add_argument('--shard', default=None,
                        help='comma-separated sequence names this worker serves, not all')
    parser.add_argument('--repeats', type=int, default=3,
                        help='paired measurements of the batch comparison; one reading per arm '
                             'cannot be compared with its own spread')
    parser.add_argument('--output', default=str(HERE / 'parallel-dp.json'))
    args = parser.parse_args()

    if args.worker:
        steps = (tuple(int(value) for value in args.steps.split(','))
                 if args.steps else STEPS)
        shard = args.shard.split(',') if args.shard else None
        print(json.dumps(replica_record(args.label, steps, shard)))
        return 0

    torch.set_num_threads(1)
    reference = spawn(False, 'serial')
    replicas = [spawn(False, f'replica-{index}') for index in range(args.replicas)]
    checks = check(reference, replicas)
    import time
    from concurrent.futures import ThreadPoolExecutor
    serial_runs, sharded_runs = [], []
    serial_end_to_end, sharded_end_to_end = [], []
    batch_reference, shards = None, None
    for attempt in range(max(1, args.repeats)):
        batch_started = time.perf_counter()
        batch_ref = spawn(False, f'batch-serial-{attempt}', steps=SHARD_STEPS)
        serial_end_to_end.append(time.perf_counter() - batch_started)
        shards_started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(SHARD_STEPS)) as pool:
            futs = [pool.submit(spawn, False, f'shard-{attempt}-{index}', SHARD_STEPS, [f's{index}'])
                    for index in range(len(SHARD_STEPS))]
            served = [f.result() for f in futs]
        sharded_end_to_end.append(time.perf_counter() - shards_started)
        serial_runs.append(batch_ref['served_seconds'])
        sharded_runs.append(max(entry['served_seconds'] for entry in served))
        if attempt == 0:
            batch_reference, shards = batch_ref, served
    batch_serial_seconds = statistics.median(serial_end_to_end)
    batch_sharded_seconds = statistics.median(sharded_end_to_end)
    checks.extend(sharded_checks(batch_reference, shards))
    served_serial = statistics.median(serial_runs)
    served_sharded = statistics.median(sharded_runs)
    throughput = {
        'sequences': len(SHARD_STEPS),
        'replicas': len(shards),
        'serial_served_runs': [round(value, 9) for value in serial_runs],
        'sharded_served_runs': [round(value, 9) for value in sharded_runs],
        'serial_served_seconds': served_serial,
        'sharded_served_seconds': served_sharded,
        'serial_sequences_per_second': len(SHARD_STEPS) / served_serial,
        'sharded_sequences_per_second': len(SHARD_STEPS) / served_sharded,
        'served_speedup': served_serial / served_sharded,
        'serial_end_to_end_seconds': batch_serial_seconds,
        'sharded_end_to_end_seconds': batch_sharded_seconds,
        'serial_end_to_end_runs': [round(value, 4) for value in serial_end_to_end],
        'sharded_end_to_end_runs': [round(value, 4) for value in sharded_end_to_end],
        'repeats': len(serial_runs),
        'end_to_end_speedup': batch_serial_seconds / batch_sharded_seconds,
    }
    divergent_steps = list(SHARD_STEPS)
    divergent_steps[0] += 1
    shard_divergent = spawn(False, 'shard-counterexample', steps=tuple(divergent_steps),
                            shard=['s0'])
    shard_caught = [entry['check'] for entry in sharded_checks(batch_reference, [shard_divergent])
                    if not entry['passed']]
    checks.append({'check': 'a differing shard is caught', 'passed': bool(shard_caught),
                   'detail': {'checks that fired': shard_caught}})
    divergent = spawn(False, 'counterexample', steps=(STEPS[0] + 1, STEPS[1]))
    counter = check(reference, [divergent])
    caught = [entry['check'] for entry in counter if not entry['passed']]
    checks.append({'check': 'a differing replica is caught', 'passed': bool(caught),
                   'detail': {'checks that fired': caught}})
    failures = [entry for entry in checks if not entry['passed']]
    record = {
        'case': CASE, 'steps': list(STEPS), 'block_rows': BLOCK_ROWS,
        'replicas': args.replicas,
        'checks_passed': len(checks) - len(failures), 'check_count': len(checks),
        'verdict': 'agreeing' if not failures else 'mismatch',
        'ranks_verified': [2, len(shards)] if args.replicas == 2 else [args.replicas],
        'sharded_batch': {'sequences': [f's{index}' for index in range(len(SHARD_STEPS))],
                          'steps': list(SHARD_STEPS), 'shards': [entry['replica'] for entry in shards]},
        'throughput': throughput,
        'provenance': {'kind': 'measured', 'repeats': len(serial_runs),
                       'measured_at': __import__('time').strftime('%Y-%m-%dT%H:%M:%S%z')},
        'ranks_unverified': list(UNVERIFIED_RANKS),
        'checks': checks,
    }
    Path(args.output).write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({'replicas': args.replicas, 'checks_passed': record['checks_passed'],
                      'check_count': record['check_count'], 'verdict': record['verdict']}))
    return 0 if not failures else 1

if __name__ == '__main__':
    raise SystemExit(main())
