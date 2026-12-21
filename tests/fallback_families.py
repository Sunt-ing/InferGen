'Every construct the derived path used to refuse.'
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(HERE))

from infergen import planning
from tolerance import FP64  # noqa: E402
from _fallback_models import (  # noqa: E402
    CAPTURE,
    D,
    H,
    T,
    BatchedAttn,
    BatchedTwoInput,
    BioAdditiveMask,
    BufferSlice,
    ChunkPaddedScan,
    DisabledAutocastRegion,
    DynamicTopk,
    GatherMoe,
    GrowingAxisMax,
    GrowingAxisTopk,
    HybridAttnSsm,
    LengthBranch,
    LibraryTimeLoop,
    MambaCore,
    MambaScan,
    MambaScanHop,
    Moe,
    PaddedWindowScan,
    QuantizedPath,
    SelectiveSsm,
    TwoInput,
    WindowTruncated,
    merge_heads,
    scan_op,
    split_heads,
)


def feature_input(d=D, dtype=torch.float64, Tn=T):
    return ((torch.linspace(.05, .95, Tn * d, dtype=dtype).reshape(Tn, d) - .5) * 1.4)


def reference_stream(model, x, Tn):
    return torch.cat([model(x[:t])[-1:] for t in range(1, Tn + 1)], dim=0)


def reference_native(model, x, axis, Tn, args=()):
    return torch.cat([model(x.narrow(axis, 0, t), *[a.narrow(axis, 0, t) for a in args]).narrow(axis, -1, 1)
                      for t in range(1, Tn + 1)], dim=axis)


def stream_error(program, x, expected, Tn=T):
    errs = []
    for chunk in (1, 5, 8):
        program.reset()
        pieces = [program.append(x[t:t + chunk].contiguous(),
                                 allow_unverified_numerics=True)
                  for t in range(0, Tn, chunk)]
        actual = torch.cat(pieces)
        torch.testing.assert_close(actual, expected, atol=FP64.atol, rtol=FP64.rtol)
        errs.append(float((actual - expected).abs().max()))
    return max(errs)

RUNTIME_EXPECTED = ('batch_lanes', 'two_live_inputs', 'batch_and_multi', 'loop_recurrence',
                    'length_branch', 'chunk_padded_scan', 'library_time_loop',
                    'growing_axis_max', 'autocast_spelling')

CASES = [
    ('moe_routing', 'stream', Moe),
    ('moe_topk_gather', 'stream', GatherMoe),
    ('selective_ssm', 'stream', SelectiveSsm),
    ('window_truncated', 'stream', WindowTruncated),
    ('quantized_int8', 'stream', QuantizedPath),
    ('dynamic_topk', 'stream', DynamicTopk),
    ('growing_axis_topk', 'stream', GrowingAxisTopk),
    ('buffer_slice', 'stream', BufferSlice),
    ('mamba_core', 'stream', MambaCore),
    ('hybrid_attn_ssm', 'stream', HybridAttnSsm),
    ('buffer_bias_addmask', 'stream', BioAdditiveMask),
    ('padded_window_scan', 'stream', PaddedWindowScan),
]

MODE = {
    'moe_routing': 'derived',
    'moe_topk_gather': 'derived',
    'selective_ssm': 'derived',
    'window_truncated': 'derived',
    'quantized_int8': 'derived',
    'dynamic_topk': 'replay',
    'growing_axis_topk': 'replay',
    'buffer_slice': 'replay',
    'mamba_core': 'derived',
    'hybrid_attn_ssm': 'derived',
    'buffer_bias_addmask': 'replay',
    'padded_window_scan': 'derived',
    'batch_lanes': 'derived',
    'two_live_inputs': 'replay',
    'batch_and_multi': 'replay',
    'loop_recurrence': 'derived',
}

REFUSE = {
    'length_branch': 'length-branch',
    'chunk_padded_scan': 'length-branch',
    'library_time_loop': 'library-time-loop',
    'growing_axis_max': 'growing-axis-selection',
}

from infergen.compiler.capture.contract import TIME_AXIS_LAW

def run_length_law(name, factory):
    torch.manual_seed(151)
    model = factory().to(torch.float64).eval()
    row = dict(case=name)
    x = feature_input()
    with torch.no_grad():
        expected = reference_stream(model, x, T)
    refusal = None
    try:
        planning.synthesize_forward(model, x[:CAPTURE].clone(), max_length=T, derived_only=True)
    except Exception as error:
        refusal = f'{type(error).__name__}: {error}'
    else:
        row.update(status='wrong', error='the derived path accepted this spelling')
        print(f'{name:18s} WRONG the derived path accepted it', flush=True)
        return row
    law = REFUSE[name]
    missing = [f'law={law}' if f'law={law}' not in refusal else None,
               'the sentence' if TIME_AXIS_LAW[law] not in refusal else None]
    missing = [item for item in missing if item]
    if missing:
        row.update(status='wrong', refusal=refusal[:200],
                   error=f'refused without {" and ".join(missing)}')
        print(f'{name:18s} WRONG {row["error"][:60]}', flush=True)
        return row
    try:
        program = planning.synthesize_forward(model, x[:CAPTURE].clone(), max_length=T)
    except Exception as error:
        row.update(status='wrong', refusal=refusal[:200],
                   error=f'the baseline refused as well: {type(error).__name__}: {error}'[:200])
        print(f'{name:18s} WRONG {row["error"][:60]}', flush=True)
        return row
    program.reset()
    with torch.no_grad():
        actual = torch.cat([program.append(x[t:t + 5].contiguous(),
                                           allow_unverified_numerics=True)
                            for t in range(0, T, 5)])
    try:
        torch.testing.assert_close(actual, expected, atol=FP64.atol, rtol=FP64.rtol)
    except Exception as error:
        row.update(status='wrong', refusal=refusal[:200],
                   error=f'the baseline does not reproduce the reference: {error}'[:200])
        print(f'{name:18s} WRONG {row["error"][:60]}', flush=True)
        return row
    described = program.describe()
    row.update(status='passed', law=REFUSE[name], refusal=refusal[:200],
               mode=described.get('mode'), boundary=described.get('boundary'),
               max_error=float((actual - expected).abs().max()))
    print(f'{name:18s} passed  law={REFUSE[name]}  mode={row["mode"]}', flush=True)
    return row

def run_stream(name, factory):
    torch.manual_seed(151)
    model = factory().to(torch.float64).eval()
    row = dict(case=name)
    x = feature_input()
    with torch.no_grad():
        expected = reference_stream(model, x, T)
    try:
        program = planning.synthesize_forward(model, x[:CAPTURE].clone(), max_length=T)
    except Exception as error:
        message = f'{type(error).__name__}: {error}'
        row.update(status='refused', error=message[:200])
        if name in REFUSE:
            phrase = REFUSE[name]
            if phrase in message:
                row.update(status='passed', law=phrase)
                print(f'{name:18s} passed  refused by: {phrase}', flush=True)
            else:
                row.update(status='wrong',
                           error=f'refused without the expected law ({phrase}): {message}'[:200])
                print(f'{name:18s} WRONG {row["error"][:70]}', flush=True)
            return row
        print(f'{name:18s} REFUSED {row["error"][:70]}', flush=True)
        return row
    if name in REFUSE:
        row.update(status='wrong', mode=program.describe().get('mode'),
                   error=f'synthesized as {program.describe().get("mode")}; this case requires '
                         f'refusal by "{REFUSE[name]}"')
        print(f'{name:18s} WRONG it synthesized; the case requires a refusal', flush=True)
        return row
    description = program.describe()
    mode = description.get('mode', 'derived')
    if MODE.get(name, mode) != mode:
        row.update(status='wrong', mode=mode, boundary=description.get('boundary'),
                   error=f'synthesized as {mode}, this case requires {MODE[name]}')
        print(f'{name:18s} WRONG synthesized as {mode}, requires {MODE[name]}', flush=True)
        return row
    try:
        worst = stream_error(program, x, expected)
    except Exception as error:
        row.update(status='wrong', mode=mode, boundary=description.get('boundary'),
               error=f'{type(error).__name__}: {error}'[:200])
        print(f'{name:18s} WRONG ({mode}) {row["error"][:60]}', flush=True)
        return row
    row.update(status='passed', mode=mode, boundary=description.get('boundary'), max_error=worst)
    print(f'{name:18s} passed  mode={mode:16s} max_err={worst:.2e}', flush=True)
    return row

def run_loop_recurrence(name):
    torch.manual_seed(151)
    loop_form = MambaCore().to(torch.float64).eval()
    state = loop_form.state_dict()
    x = feature_input()
    row = dict(case=name, spellings=[])
    with torch.no_grad():
        reference = loop_form(x[:T])
    for label, cls in (('loop', None), ('closed', MambaScan), ('scan', MambaScanHop)):
        if label == 'scan' and scan_op is None:
            row['spellings'].append(dict(spelling=label, status='skipped',
                                         reason='higher-order scan unavailable in this torch'))
            continue
        if cls is None:
            model = loop_form
        else:
            model = cls().to(torch.float64).eval()
            model.load_state_dict(state)
        with torch.no_grad():
            agree = float((reference - model(x[:T])).abs().max())
        if not agree <= 1e-14:
            row.update(status='wrong',
                       error=f'the {label} spelling differs from the loop by {agree:.3e}')
            print(f'{name:18s} WRONG the {label} spelling is not the same function', flush=True)
            return row
        try:
            program = planning.synthesize_forward(model, x[:CAPTURE].clone(), max_length=T)
        except Exception as failure:
            row.update(status='wrong',
                       error=(f'the {label} spelling did not synthesize: '
                              f'{type(failure).__name__}: {failure}')[:200])
            print(f'{name:18s} WRONG {row["error"][:60]}', flush=True)
            return row
        described = program.describe()
        mode = described.get('mode', 'derived')
        expected_mode = MODE[name]
        if mode != expected_mode:
            row.update(status='wrong', mode=mode,
                       error=f'the {label} spelling synthesized as {mode}, requires {expected_mode}')
            print(f'{name:18s} WRONG ({label}) synthesized as {mode}, requires {expected_mode}', flush=True)
            return row
        with torch.no_grad():
            expected = reference_stream(model, x, T)
        try:
            worst = stream_error(program, x, expected)
        except Exception as failure:
            row.update(status='wrong', mode=mode,
                       error=f'{type(failure).__name__}: {failure}'[:200])
            print(f'{name:18s} WRONG ({label}) {row["error"][:60]}', flush=True)
            return row
        row['spellings'].append(dict(spelling=label, mode=mode,
                                     boundary=described.get('boundary'),
                                     forms_agree=agree, max_error=worst))
    first = row['spellings'][0]
    row.update(status='passed', mode=first['mode'], boundary=first['boundary'],
               max_error=max(entry['max_error'] for entry in row['spellings']
                             if 'max_error' in entry))
    print(f'{name:18s} passed  ' + '  '.join(
        f'{entry["spelling"]}={entry.get("mode")} {entry.get("max_error", 0.0):.1e}'
        for entry in row['spellings']), flush=True)
    return row

def run_native(name, kind):
    torch.manual_seed(157)
    row = dict(case=name)
    d = D
    if kind == 'batch':
        model = BatchedAttn().to(torch.float64).eval()
        x = torch.randn(2, T, d, dtype=torch.float64) * 0.3
        axis, args, kwargs = 1, (), {}
    elif kind == 'two_inputs':
        model = TwoInput().to(torch.float64).eval()
        x = feature_input()
        args = (feature_input() * 0.7,)
        axis, kwargs = 0, {}
    else:
        model = BatchedTwoInput().to(torch.float64).eval()
        x = torch.randn(2, T, d, dtype=torch.float64) * 0.3
        args = (torch.randn(2, T, d, dtype=torch.float64) * 0.3,)
        axis, kwargs = 1, {}
    with torch.no_grad():
        expected = reference_native(model, x, axis, T, args)
    capture = x.narrow(axis, 0, CAPTURE).clone()
    try:
        program = planning.synthesize_forward(
            model, capture, max_length=T, input_time_axis=axis,
            output_time_axis=axis, forward_args=args)
    except Exception as error:
        row.update(status='refused', error=f'{type(error).__name__}: {error}'[:200])
        print(f'{name:18s} REFUSED {row["error"][:70]}', flush=True)
        return row
    described = program.describe()
    mode = described.get('mode', 'derived')
    expected_mode = MODE[name]
    if mode != expected_mode:
        row.update(status='wrong', mode=mode, boundary=described.get('boundary'),
                   error=f'synthesized as {mode}, this case requires {expected_mode}')
        print(f'{name:18s} WRONG synthesized as {mode}, requires {expected_mode}', flush=True)
        return row
    try:
        pieces = [program.append(x.narrow(axis, t, min(5, T - t)).contiguous(),
                                 allow_unverified_numerics=True)
                  for t in range(0, T, 5)]
        actual = torch.cat(pieces, dim=axis)
        torch.testing.assert_close(actual, expected, atol=FP64.atol, rtol=FP64.rtol)
        error = float((actual - expected).abs().max())
    except Exception as failure:
        row.update(status='wrong', mode=mode, error=f'{type(failure).__name__}: {failure}'[:200])
        print(f'{name:18s} WRONG ({mode}) {row["error"][:60]}', flush=True)
        return row
    row.update(status='passed', mode=mode, boundary=described.get('boundary'),
               max_error=error)
    print(f'{name:18s} passed  mode={mode:16s} max_err={error:.2e}', flush=True)
    return row

def run_autocast_spelling():
    from infergen.compiler.capture.normalize import disabled_autocast_regions

    torch.manual_seed(157)
    model = DisabledAutocastRegion().to(torch.float32).eval()
    x = torch.arange(T, dtype=torch.int64) % DisabledAutocastRegion.WIDTH
    row = dict(case='autocast_spelling', kind='spelling')
    problems = []

    def non_aten(program):
        return sorted({str(node.target) for node in program.graph.nodes
                       if node.op in ('call_function', 'call_module')
                       and not str(node.target).startswith('aten.')})

    with torch.no_grad():
        reference = model(x)
    plain = torch.export.export(model, (x,))
    with disabled_autocast_regions():
        spelled = torch.export.export(model, (x,))
    plain_ops, spelled_ops = non_aten(plain), non_aten(spelled)
    if not any('autocast' in op for op in plain_ops):
        problems.append(f'the hop did not appear without the spelling: {plain_ops}')
    if any('autocast' in op or op.startswith('submod') for op in spelled_ops):
        problems.append(f'the hop survived the spelling: {spelled_ops}')
    with torch.no_grad():
        exported = spelled.module()(x)
    import numeric
    limit = numeric.bound(reference.dtype,
                          numeric.chain(int(reference.shape[-1]), int(reference.shape[0])))
    reading = numeric.compare(exported, reference, limit['max_abs'], limit['max_rel'],
                              limit['source'])
    delta = float(reading['max_abs'])
    if not reading['ok']:
        problems.append(f'the spelled export moved the numbers by {delta:.3e}, outside '
                        f'{limit["max_abs"]:.3e}')
    row.update(status='wrong' if problems else 'passed',
               plain=plain_ops, spelled=spelled_ops, max_abs=delta,
               error='; '.join(problems) or None)
    print(f'{"autocast_spelling":18s} {row["status"].upper()}'
          f'{"" if not problems else " " + problems[0][:60]}', flush=True)
    return row

def run_law_only(name, factory):
    torch.manual_seed(151)
    model = factory().to(torch.float64).eval()
    row = dict(case=name, kind='spelling')
    x = feature_input()
    try:
        planning.synthesize_forward(model, x[:CAPTURE].clone(), max_length=T, derived_only=True)
    except Exception as error:
        refusal = f'{type(error).__name__}: {error}'
    else:
        row.update(status='wrong', error='the derived path accepted this spelling')
        print(f'{name:18s} WRONG the derived path accepted it', flush=True)
        return row
    law = REFUSE[name]
    missing = [item for item, present in ((f'law={law}', f'law={law}' in refusal),
                                          ('the sentence', TIME_AXIS_LAW[law] in refusal))
               if not present]
    if missing:
        row.update(status='wrong', refusal=refusal[:200],
                   error=f'refused without {" and ".join(missing)}')
        print(f'{name:18s} WRONG {row["error"][:60]}', flush=True)
        return row
    row.update(status='passed', law=law, refusal=refusal[:200])
    print(f'{name:18s} passed  law={law}', flush=True)
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'fallback-families.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [run_stream(name, factory) for name, _, factory in CASES]
    rows.append(run_native('batch_lanes', 'batch'))
    rows.append(run_native('two_live_inputs', 'two_inputs'))
    rows.append(run_native('batch_and_multi', 'batch_multi'))
    rows.append(run_loop_recurrence('loop_recurrence'))
    rows.append(run_length_law('length_branch', LengthBranch))
    rows.append(run_length_law('chunk_padded_scan', ChunkPaddedScan))
    rows.append(run_length_law('library_time_loop', LibraryTimeLoop))
    rows.append(run_law_only('growing_axis_max', GrowingAxisMax))
    rows.append(run_autocast_spelling())
    for row in rows:
        row.setdefault('kind', 'plan')
    passed = sum(r['status'] == 'passed' for r in rows)
    literal = {entry[0] for entry in CASES}
    expected = [entry[0] for entry in CASES] + list(RUNTIME_EXPECTED)
    case_sources = {name: ('literate' if name in literal else 'runtime') for name in expected}
    listed, ran = set(expected), {row['case'] for row in rows}
    if listed != ran:
        missing_rows = sorted(listed - ran)
        unnamed = sorted(ran - listed)
        print(f'the case list and the rows disagree: {missing_rows} not in rows, '
              f'{unnamed} in rows but not listed', flush=True)
        return 1
    if len(rows) != len(expected):
        print(f'{len(rows)} rows but {len(expected)} declared case names; one name ran twice '
              'or two rows share a name', flush=True)
        return 1
    args.output.write_text(json.dumps(dict(case_count=len(rows), passed=passed,
                                          cases=expected,
                                          case_sources=case_sources,
                                          regenerable=passed == len(rows),
                                          not_regenerable_reason=(None if passed == len(rows)
                                              else 'fallback_families.py records a failing row on this host'),
                                          rows=rows),
                                      indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), passed=passed)))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
