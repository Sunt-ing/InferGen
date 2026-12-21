'A prefix product along the token axis, as a scan the plan can carry.'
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

class RunningProduct(nn.Module):

    def __init__(self, d=D):
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        factor = torch.sigmoid(x[:, :1])
        return self.proj(x) * factor.cumprod(dim=0)

class RunningMaximumWithIndices(nn.Module):

    def __init__(self, d=D):
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        values, indices = torch.cummax(x[:, :1], dim=0)
        return self.proj(x) * values + indices.to(x.dtype)

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', default=str(HERE / 'running-scan-repro.json'))
    args = parser.parse_args()
    from infergen import planning
    from infergen.compiler.capture.algebra_core import Unsupported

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

    torch.manual_seed(17)
    module = RunningProduct().to(torch.float64).eval()
    tokens = torch.randn(T, D, dtype=torch.float64) * 0.3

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
        other = RunningMaximumWithIndices().to(torch.float64).eval()
        with torch.no_grad():
            try:
                planning.synthesize_forward(other, tokens[:CAPTURE].clone(),
                                            max_length=T, derived_only=True)
            except Unsupported as exc:
                return {'refusal': f'{type(exc).__name__}: {exc}'[:200]}
        raise ArithmeticError('cummax index output was admitted; its index output is not in the plan')

    case('derived', derived)
    case('replay', replay)
    case('refuses', refuses)

    passed = sum(1 for row in rows if row['status'] == 'passed')
    record = {'torch': torch.__version__, 'case_count': len(rows), 'passed': passed, 'rows': rows}
    Path(args.output).write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'cases': len(rows), 'passed': passed}))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
