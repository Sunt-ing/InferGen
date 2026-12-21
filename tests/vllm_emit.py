'Does the emitted vLLM module actually work on its own?'
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from infergen.backends.vllm import plugin as vllm_plugin  # noqa: E402
from plan_vs_manual import CASES  # noqa: E402
from tolerance import FP64  # noqa: E402

EMITTED = HERE / 'emitted'

CASES_HERE = [
    dict(name='gpt2_kv', architecture='InferGenGpt2', factory='extended_suite:Gpt2Block',
         kwargs=dict(d=8, h=2, T=96), width=8),
    dict(name='window_truncated', architecture='InferGenWindow', factory='sliding_window:WindowAttn',
         kwargs=dict(d=16, h=4, w=4), width=16),
]

T = 12
CAPTURE = 9
TOL = FP64.rtol

def _reference(factory_name, kwargs, d, seed):
    importlib.invalidate_caches()
    module_name, _, attr = factory_name.partition(':')
    torch.manual_seed(seed)
    model = getattr(importlib.import_module(module_name), attr)(**kwargs)
    model = model.to(dtype=torch.float64).eval()
    x = ((torch.linspace(.05, .95, T * d, dtype=torch.float64).reshape(T, d) - .5) * 1.4)
    with torch.no_grad():
        return torch.cat([model(x[:t])[-1:] for t in range(1, T + 1)], dim=0), x

def _drive(path):
    spec = importlib.util.spec_from_file_location('emitted_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def _page_path(module):
    def refuses(call, kind):
        try:
            call()
        except kind:
            return True
        except Exception:
            return False
        return False

    operand = module._PagedOperand('w', (2,), 4)
    refusals = dict(
        offset_high=refuses(lambda: operand.read(0, 4), IndexError),
        offset_negative=refuses(lambda: operand.read(0, -1), IndexError),
        unbound=refuses(lambda: module._PagedOperand('u', (2,), 4).write(
            0, 0, torch.zeros(2)), RuntimeError),
        partial_block=refuses(
            lambda: module._PagedOperand('n', (2,), 4).bind_kv_cache(
                torch.zeros(7)), ValueError),
        backend_unresolved=refuses(operand.get_attn_backend, RuntimeError))
    buffer = torch.zeros(3, 2, 4, 2, dtype=torch.float64)
    operand.bind_kv_cache(buffer)
    operand.write(1, 2, torch.tensor([0.5, 0.75]))
    flat = buffer.reshape(-1).tolist()
    addressed = (flat[20:22] == [.5, .75]
                 and not any(flat[16:20]) and not any(flat[22:32])
                 and operand.read(1, 2).tolist() == [0.5, 0.75])
    return dict(page_refusals=refusals, page_addressed=addressed,
                page_ok=addressed and all(refusals.values()))

def run_case(case, workdir):
    out_dir = Path(workdir) / case['name']
    target = out_dir / 'infergen_vllm_model.py'
    if target.exists():
        target.unlink()
    absent_before = not target.exists()
    path = vllm_plugin.emit(
        out_dir, architecture=case['architecture'], cls='InferGenModel',
        factory=case['factory'], kwargs=case['kwargs'], width=case['width'],
        capture=CAPTURE, max_length=T, allow_unverified_numerics=True)
    row = dict(case=case['name'], path=f"{case['name']}/{path.name}", fresh=absent_before and path.exists())
    if not row['fresh']:
        row.update(bytes=None, imports_alone=False, correct=False, err=None,
                   register_arch_matches=False, forward_refuses=False,
                   state_bytes=0, passed=False, detail='emit wrote no file')
        return row
    row['bytes'] = path.stat().st_size

    module = _drive(path)
    model = module.InferGenModel()

    check = subprocess.run(
        [sys.executable, '-I', '-c',
         'import importlib.util,sys;'
         f's=importlib.util.spec_from_file_location("m", {str(path)!r});'
         'm=importlib.util.module_from_spec(s);s.loader.exec_module(m);'
         'print(getattr(m,"ARCHITECTURES")[0])'],
        capture_output=True, text=True, cwd=str(path.parent))
    row['imports_alone'] = check.returncode == 0 and case['architecture'] in check.stdout
    if not row['imports_alone']:
        row['import_error'] = check.stderr.strip().splitlines()[-1:] if check.stderr else []

    expected, x = _reference(case['factory'], case['kwargs'], case['width'],
                             case.get('seed', 0))
    with torch.no_grad():
        logits = torch.cat([model.prefill(x[:1]), *[model.decode(x[t:t + 1])
                                                   for t in range(1, T)]], dim=0)
    scale = expected.abs().max().clamp(min=1.0)
    row['err'] = float((logits - expected).abs().max() / scale)
    row['tolerance'] = TOL
    row['correct'] = bool(torch.isfinite(logits).all()) and row['err'] < TOL

    class Registry:
        def __init__(self):
            self.calls = []

        def register_model(self, arch, target):
            self.calls.append((arch, target))

    registry = Registry()
    registered = module.register_model(registry)
    row['registered'] = [list(c) for c in registry.calls]
    row['register_arch_matches'] = (
        len(registry.calls) == 1 and registry.calls[0][0] == case['architecture']
        and registry.calls[0][1] == module.__name__ + ':InferGenModel')
    row['register_returns'] = registered

    try:
        model()
        row['forward_refuses'] = False
    except NotImplementedError:
        row['forward_refuses'] = True
    row['state_bytes'] = model.state_bytes()
    row.update(_page_path(module))
    row['passed'] = bool(row['fresh'] and row['imports_alone'] and row['correct']
                         and row['register_arch_matches'] and row['forward_refuses']
                         and row['page_ok'] and row['state_bytes'] > 0)
    return row

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'vllm-emit.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    if EMITTED.exists():
        shutil.rmtree(EMITTED)
    for case in CASES_HERE:
        row = run_case(case, EMITTED)
        rows.append(row)
        print(f"{row['case']:20s} passed={row['passed']!s:5s} "
              f"fresh={row['fresh']!s:5s} alone={row['imports_alone']!s:5s} "
              f"correct={row['correct']!s:5s} err={row['err']:.3g} "
              f"register={row['register_arch_matches']!s:5s} "
              f"forward_refuses={row['forward_refuses']!s:5s} "
              f"state_bytes={row['state_bytes']}", flush=True)
    summary = dict(passed=sum(1 for r in rows if r['passed']), case_count=len(rows),
                   vllm_installed=False,
                   note='registration asserted against a recording stub, not real vLLM',
                   rows=rows)
    args.output.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}))
    if summary['passed'] != summary['case_count']:
        raise SystemExit('emitted module failed')

if __name__ == '__main__':
    main()
