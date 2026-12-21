'Which layer each persistent state item belongs to, proven and disproven.'
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402

from infergen import planning
from infergen.compiler import program as state_program# noqa: E402

SEED = 11
TOKENS = 12
WIDTH = 8
BLOCK = 3

class Block(torch.nn.Module):

    def __init__(self, width, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.query = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)
        self.key = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)
        self.value = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)
        self.proj = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)

    def forward(self, x):
        scores = (x @ self.query) @ (x @ self.key).transpose(0, 1) / (WIDTH ** 0.5)
        index = torch.arange(x.shape[0], device=x.device)
        causal = index.unsqueeze(0) <= index.unsqueeze(1)
        masked = torch.where(causal, scores, torch.full((), torch.finfo(x.dtype).min, dtype=x.dtype))
        attended = torch.softmax(masked, -1) @ (x @ self.value)
        return x + attended @ self.proj

class TwoLayers(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Block(WIDTH, SEED), Block(WIDTH, SEED + 1)])
        self.head = torch.nn.Parameter(torch.randn(WIDTH, WIDTH) / 2.8)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x @ self.head

class CausalWrapper(torch.nn.Module):

    def __init__(self, inner):
        super().__init__()
        self.model = inner

    def forward(self, tokens):
        return self.model(tokens.unsqueeze(0), use_cache=False).logits.squeeze(0)

def real_capture(checkpoint, tokens=8):
    import transformers

    host = transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float64).eval()
    ids = torch.arange(tokens) % host.config.vocab_size
    return planning.synthesize_forward(CausalWrapper(host).eval(), ids.clone(),
                                          max_length=tokens, derived_only=True,
                                          external_libraries=('transformers',))

def real_case(program):
    try:
        owners = program.layer_owners(None)
    except state_program.Unattributable as exc:
        return {'case': 'real family', 'passed': False,
                'detail': {'refused': str(exc)[:300], 'item': exc.item,
                           'layers': exc.owners}}
    layers = sorted(owner for owner in owners.values() if isinstance(owner, int))
    roles = sorted(owner for owner in owners.values() if not isinstance(owner, int))
    return {'case': 'real family',
            'passed': len(layers) >= 2 and not (set(roles) - {'input'}),
            'detail': {'attributed': len(owners), 'items': len(owners),
                       'layers': layers, 'roles': {role: roles.count(role) for role in set(roles)},
                       'owners': owners}}

def tokens():
    generator = torch.Generator().manual_seed(SEED)
    return torch.randn(TOKENS, WIDTH, generator=generator, dtype=torch.float64)

def capture(model):
    return planning.synthesize_forward(model.to(torch.float64).eval(), tokens().clone(),
                                          max_length=TOKENS, derived_only=True)

def labelled_case():
    program = capture(TwoLayers())
    try:
        owners = program.layer_owners(TOKENS)
    except state_program.Unattributable as exc:
        return {'case': 'labelled', 'passed': False, 'detail': f'refused: {exc}'}, None
    unique = all(isinstance(index, int) for index in owners.values())
    layers = sorted(set(owners.values()))
    passed = unique and layers == [0, 1]
    return {'case': 'labelled', 'passed': passed,
            'detail': {'owners': owners, 'layers': layers,
                       'items': len(owners)}}, program

def ambiguous_case(program):
    plan = program.retention(TOKENS)
    item = plan['items'][0]
    frontier = sorted(item.get('frontier_rows') or {})
    if not frontier:
        return {'case': 'one item, two layers', 'passed': False,
                'detail': 'the item has no frontier to relabel'}
    node = program.region.nodes[frontier[0]]
    original = node.meta.get('nn_module_stack')
    victim = next(name for name in [item['item']] + frontier
                  if state_program.layer_of(program.region.nodes[name].meta
                                          .get('nn_module_stack')) == 0)
    target_layer = 1
    patched = dict(original) if isinstance(original, dict) else {}
    patched[f'/{target_layer}'] = (f'layers.{target_layer}', 'pp_layer_owner.Block')
    node.meta['nn_module_stack'] = patched
    try:
        owners = program.layer_owners(TOKENS)
    except state_program.Unattributable as exc:
        named = exc.owners == [0, 1] and exc.item
        return {'case': 'one item, two layers', 'passed': bool(named),
                'detail': {'item': exc.item, 'layers': exc.owners,
                           'relabelled': frontier[0], 'victim_item': victim,
                           'message': str(exc)[:260]}}
    finally:
        node.meta['nn_module_stack'] = original
    return {'case': 'one item, two layers', 'passed': False,
            'detail': {'owners': owners, 'why': 'a two-layer item was attributed to one layer'}}

def unlabelled_case():
    from cache_policy import CASES, build, inputs

    _, factory, d, _manual, _tolerance = next(case for case in CASES if case[0] == 'gpt2_kv')
    torch.manual_seed(SEED)
    program, _ = build(factory().to(torch.float64).eval(), inputs(d, 96), 96)
    try:
        owners = program.layer_owners(96)
    except state_program.Unattributable as exc:
        return {'case': 'unlabelled capture', 'passed': not exc.owners,
                'detail': {'item': exc.item, 'layers': exc.owners,
                           'message': str(exc)[:220]}}
    return {'case': 'unlabelled capture', 'passed': False,
            'detail': {'owners': owners, 'why': 'a capture with no layer names was attributed'}}

def main():
    import hubenv
    hubenv.normalize_before_hub('pp_layer_owner')
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', default=str(HERE / 'pp-layer-owner.json'))
    parser.add_argument('--real', default=None,
                        help='a published checkpoint to attribute (e.g. gpt2)')
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.real:
        check = real_case(real_capture(args.real))
        label = hubenv.checkpoint_label(args.real)
        check['detail']['checkpoint'] = label
        record = {'checkpoint': label, 'passed': 1 if check['passed'] else 0,
                  'case_count': 1, **check['detail']}
        out = Path(args.output).with_name('pp-layer-owner-real.json')
        out.write_text(json.dumps(record, indent=1) + "\n")
        print(json.dumps(check['detail'], indent=1))
        return 0 if check['passed'] else 1

    labelled, program = labelled_case()
    checks = [labelled, ambiguous_case(program) if program is not None else
              {'case': 'one item, two layers', 'passed': False,
               'detail': 'no labelled capture to build the ambiguity on'},
              unlabelled_case()]
    failures = [check for check in checks if not check['passed']]
    record = {
        'checks_passed': len(checks) - len(failures), 'check_count': len(checks),
        'layer_path': state_program.LAYER_PATH.pattern,
        'checks': checks,
        'scope': 'item -> layer only; no stage assignment, no microbatch, no TP',
    }
    Path(args.output).write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({'checks_passed': record['checks_passed'],
                      'check_count': record['check_count'],
                      'failures': [entry['case'] for entry in failures]}))
    return 0 if not failures else 1

if __name__ == '__main__':
    raise SystemExit(main())
