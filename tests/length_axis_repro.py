'The `T + c` axis: a constant block concatenated onto the token axis.'
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from tolerance import FP64  # noqa: E402

D, T, CAPTURE = 8, 9, 5

class PrependDiffScan(nn.Module):

    def __init__(self, d=D):
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        columns = x[:, :1]
        first = torch.zeros_like(columns[:1])
        prepended = torch.cat([first, columns], dim=0)
        diff = prepended[1:] - prepended[:-1]
        mask = (diff != 1).cumsum(0)
        return self.proj(x) + mask

class PaddedContraction(nn.Module):

    def __init__(self, d=D):
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        columns = x[:, :1]
        first = torch.zeros_like(columns[:1])
        prepended = torch.cat([first, columns], dim=0)
        state = prepended.transpose(0, 1) @ prepended
        return self.proj(x) * (1.0 + state)

class DataDependentPrepend(nn.Module):

    def __init__(self, d=D):
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        columns = x[:, :1]
        first = columns[-1:] * 0.5
        prepended = torch.cat([first, columns], dim=0)
        diff = prepended[1:] - prepended[:-1]
        return self.proj(x) + diff

def _cases():
    torch.manual_seed(31)
    module = PrependDiffScan().to(torch.float64).eval()
    tokens = torch.randn(T, D, dtype=torch.float64) * 0.3
    return module, tokens

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', default=str(HERE / 'length-axis-repro.json'))
    args = parser.parse_args()
    from infergen import planning
    from infergen.compiler.capture.algebra_core import Unsupported
    from infergen.compiler.capture.contract import export_forward

    rows = []
    carried = {}

    def case(name, check):
        try:
            detail = check()
        except Exception as exc:
            rows.append({'case': name, 'status': 'failed',
                         'detail': f'{type(exc).__name__}: {exc}'[:300]})
            return None
        rows.append({'case': name, 'status': 'passed', 'detail': detail})
        return detail

    module, tokens = _cases()

    def exports():
        with torch.no_grad():
            exported = export_forward(
                module, (tokens[:CAPTURE].clone(),),
                dynamic_shapes=({0: torch.export.Dim('time', min=2, max=T)},), strict=True)
        cats = [node for node in exported.graph_module.graph.nodes
                if str(node.target) == 'aten.cat.default']
        if not cats:
            raise ArithmeticError('the exported graph carries no concatenation')
        shifts = []
        for node in cats:
            shape = [str(size) for size in node.meta['val'].shape]
            shifts.append(shape)
        carried['export'] = shifts
        if not any(any('+' in size for size in shape) for shape in shifts):
            raise ArithmeticError(f'no axis carries a constant offset: {shifts}')
        return {'concatenations': shifts}

    def derived():
        with torch.no_grad():
            program = planning.synthesize_forward(
                module, tokens[:CAPTURE].clone(), max_length=T, derived_only=True)
        carried['program'] = program
        mode = program.describe()['mode']
        if mode != 'derived':
            raise ArithmeticError(f'plan mode is {mode}')
        return {'mode': mode}

    def replay():
        program = carried.get('program')
        if program is None:
            raise ArithmeticError('no plan to replay')
        with torch.no_grad():
            reference = module(tokens.clone())
            produced = torch.cat([program.append(token.unsqueeze(0),
                                                  allow_unverified_numerics=True)
                                  for token in tokens], dim=0)
        if produced.shape != reference.shape or not bool(torch.isfinite(produced).all()):
            raise ArithmeticError(f'replay invalid: shape={tuple(produced.shape)} != {tuple(reference.shape)}')
        scale = max(reference.abs().max().item(), 1.0)
        relative = (produced - reference).abs().max().item() / scale
        if not relative <= FP64.rtol:
            raise ArithmeticError(f'max relative error {relative:.3e} exceeds {FP64.rtol:.1e}')
        return {'max_relative_error': relative, 'tolerance': FP64.rtol}

    def refuses():
        other = DataDependentPrepend().to(torch.float64).eval()
        with torch.no_grad():
            try:
                planning.synthesize_forward(other, tokens[:CAPTURE].clone(),
                                            max_length=T, derived_only=True)
            except Unsupported as exc:
                return {'refusal': f'{type(exc).__name__}: {exc}'[:200]}
        raise ArithmeticError('a stream-derived block was admitted as a shift')

    def contraction():
        other = PaddedContraction().to(torch.float64).eval()
        with torch.no_grad():
            try:
                planning.synthesize_forward(other, tokens[:CAPTURE].clone(),
                                            max_length=T, derived_only=True)
            except Unsupported as exc:
                return {'refusal': f'{type(exc).__name__}: {exc}'[:200]}
        raise ArithmeticError('a contraction over the padded axis was admitted; the rules '
                              'only read that axis one row at a time')

    case('exports', exports)
    case('derived', derived)
    case('replay', replay)
    case('refuses', refuses)
    case('contraction', contraction)

    passed = sum(1 for row in rows if row['status'] == 'passed')
    record = {'torch': torch.__version__, 'case_count': len(rows), 'passed': passed, 'rows': rows}
    Path(args.output).write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'cases': len(rows), 'passed': passed}))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
