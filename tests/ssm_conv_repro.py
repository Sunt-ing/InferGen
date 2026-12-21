'The depthwise causal convolution every SSM mixer runs before its scan.'
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tolerance import FP64  # noqa: E402

D, K, T, CAPTURE = 8, 4, 9, 5

class CausalMixer(nn.Module):

    def __init__(self, d=D, k=K):
        super().__init__()
        self.in_proj = nn.Linear(d, 2 * d)
        self.conv = nn.Conv1d(d, d, k, groups=d, padding=k - 1)
        self.out_proj = nn.Linear(d, d)

    def forward(self, x):
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        y = self.conv(u.t().unsqueeze(0))[0].t()[: x.shape[0]]
        return self.out_proj(y * F.silu(gate))

class NonCausalConv(nn.Module):

    def __init__(self, d=D, k=3):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=1)

    def forward(self, x):
        return self.conv(x.t().unsqueeze(0))[0].t()

def _cases():
    torch.manual_seed(23)
    module = CausalMixer().to(torch.float64).eval()
    tokens = (torch.randn(T, D, dtype=torch.float64) * 0.3)
    conv = next(parameter for name, parameter in module.named_parameters() if name.endswith('conv.weight'))
    return module, tokens, conv

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', default=str(HERE / 'ssm-conv-repro.json'))
    args = parser.parse_args()
    from infergen import planning
    from infergen.compiler.capture.algebra_core import Unsupported
    from infergen.compiler.capture.contract import export_forward

    rows = []

    def case(name, check):
        try:
            detail = check()
        except Exception as exc:  # a refusal is a row, not a crash
            rows.append({'case': name, 'status': 'failed', 'detail': f'{type(exc).__name__}: {exc}'[:300]})
            return None
        rows.append({'case': name, 'status': 'passed', 'detail': detail})
        return detail

    module, tokens, weight = _cases()
    speller = {}

    def exports():
        with torch.no_grad():
            exported = export_forward(
                module, (tokens[:CAPTURE].clone(),),
                dynamic_shapes=({0: torch.export.Dim('time', min=2, max=T)},), strict=True)
        functions = [node for node in exported.graph_module.graph.nodes if node.op == 'call_function']
        convolutions = [node for node in functions if 'conv' in str(node.target)]
        taps = [node for node in functions if str(node.target) == 'aten.slice.Tensor'
                and len(node.args) > 3 and node.args[1] == 2]
        pads = [node for node in functions if str(node.target) == 'aten.pad.default']
        if len(convolutions) == 1:
            speller['target'] = str(convolutions[0].target)
            shape = [str(size) for size in convolutions[0].meta['val'].shape]
        elif pads and len(taps) >= K:
            speller['target'] = 'tap spelling'
            shape = [str(size) for size in pads[0].meta['val'].shape]
        else:
            raise ArithmeticError(
                'expected one convolution or its tap spelling, found '
                f'convolutions={[str(node.target) for node in convolutions]}, '
                f'pads={len(pads)}, taps={len(taps)}')
        if len([size for size in shape if size.startswith('s')]) != 1:
            raise ArithmeticError(f'the padded axis is not the only symbolic one: {shape}')
        return {'convolution': speller['target'], 'output': shape}

    def derived():
        with torch.no_grad():
            program = planning.synthesize_forward(
                module, tokens[:CAPTURE].clone(), max_length=T, derived_only=True)
        mode = program.describe()['mode']
        if mode != 'derived':
            raise ArithmeticError(f'expected derived plan, got {mode}')
        speller['program'] = program
        return {'mode': mode}

    def replay():
        program = speller.get('program')
        if program is None:
            raise ArithmeticError('no derived plan available to replay')
        with torch.no_grad():
            reference = module(tokens.clone())
            rows_out = [program.append(token.unsqueeze(0), allow_unverified_numerics=True)
                        for token in tokens]
            replayed = torch.cat(rows_out, dim=0)
        if replayed.shape != reference.shape or not bool(torch.isfinite(replayed).all()):
            raise ArithmeticError(f'replay invalid: shape={tuple(replayed.shape)} vs {tuple(reference.shape)}')
        error = (replayed - reference).abs().max().item()
        scale = max(reference.abs().max().item(), 1.0)
        relative = error / scale
        if not relative <= FP64.rtol:
            raise ArithmeticError(f'max relative error {relative:.3e} exceeds {FP64.rtol:.1e}')
        return {'max_relative_error': relative, 'tolerance': FP64.rtol}

    def refuses():
        other = NonCausalConv().to(torch.float64).eval()
        with torch.no_grad():
            try:
                planning.synthesize_forward(other, tokens[:CAPTURE].clone(), max_length=T,
                                            derived_only=True)
            except Unsupported as exc:
                return {'refusal': f'{type(exc).__name__}: {exc}'[:200]}
        raise ArithmeticError('a non-causal convolution was admitted')

    case('exports', exports)
    case('derived', derived)
    case('replay', replay)
    case('refuses', refuses)

    passed = sum(1 for row in rows if row['status'] == 'passed')
    record = {'torch': torch.__version__, 'convolution': speller.get('target'),
              'case_count': len(rows), 'passed': passed, 'rows': rows}
    Path(args.output).write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'cases': len(rows), 'passed': passed}))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
