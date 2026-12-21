"""Pipeline-parallel emission and stage pack/unpack helpers."""
import copy
import math

import torch

from infergen.acceleration.emission import EmissionReference as _EmissionReference

def _partition_pipeline_cuts(nodes, index, specs, world_size):
    from infergen.compiler.program import layer_of
    from vllm.distributed.utils import get_pp_indices

    first = {}
    previous = -1
    for node in nodes:
        if node.op not in ('call_module', 'call_function', 'call_method'):
            continue
        layer = None
        if node.op == 'call_module' and str(node.target).startswith('kernels_'):
            source = specs[int(str(node.target).removeprefix('kernels_'))]['source']
            layer = layer_of({source: (source, '')})
        if layer is not None:
            if layer < previous:
                raise ValueError(f'pipeline layer order: {node.name} belongs to {layer} after {previous}')
            first.setdefault(layer, index[node])
            previous = layer
    layers = sorted(first)
    if layers != list(range(len(layers))) or len(layers) < world_size:
        raise ValueError('pipeline partition requires at least one captured layer per stage')
    ranges = [get_pp_indices(len(layers), rank, world_size) for rank in range(world_size)]
    if any(start == end for start, end in ranges):
        raise ValueError('empty pipeline stages are unsupported')
    cuts = [0, *(first[start] for start, _ in ranges[1:]), len(nodes)]
    boundaries = [
        [node for node in nodes[:cut]
         if node.op != 'get_attr' and node.target != 'positions' and any(index[user] >= cut for user in node.users)]
        for cut in cuts[1:-1]
    ]
    return ranges, cuts, boundaries


def _observe_boundary_shapes(module, boundaries, example, max_length, dtype):
    from torch.fx import Interpreter

    def _shape(value):
        if isinstance(value, torch.Tensor):
            return dict(shape=list(value.shape), dtype=str(value.dtype).removeprefix('torch.'))
        if isinstance(value, (tuple, list)):
            return dict(kind=type(value).__name__, items=[_shape(item) for item in value])
        raise ValueError(f'pipeline boundary has non-tensor value {type(value).__name__}')

    boundary_names = {node.name for boundary in boundaries for node in boundary}

    class _ShapeObserver(Interpreter):
        def run_node(self, node):
            value = super().run_node(node)
            if node.name in boundary_names:
                self.shapes[node.name] = _shape(value)
            return value

    reference = module if next(module.parameters()).dtype == dtype else copy.deepcopy(module).to(dtype=dtype)
    originals = [(item, item.example) for item in reference.modules() if isinstance(item, _EmissionReference)]
    lengths = (example.numel(), example.numel() - 1 if example.numel() > 1 else 2)
    if max(lengths) > max_length:
        raise ValueError('pipeline shape inference needs two valid token lengths')
    observations = []
    try:
        for length in lengths:
            ids = example.repeat(math.ceil(length / example.numel()))[:length]
            for item, _ in originals:
                item.example = ids
            interpreter = _ShapeObserver(reference)
            interpreter.shapes = {}
            with torch.no_grad():
                interpreter.run(ids, torch.arange(length, device=ids.device))
            observations.append(interpreter.shapes)
    finally:
        for item, original in originals:
            item.example = original
    return lengths, observations


def _boundary_descriptor(left, right, lengths):
    if 'items' in left:
        if left.get('kind') != right.get('kind') or len(left['items']) != len(right['items']):
            raise ValueError('pipeline boundary container changes with token count')
        return dict(kind=left['kind'], items=[_boundary_descriptor(a, b, lengths) for a, b in zip(left['items'], right['items'])])
    a, b = left['shape'], right['shape']
    varying = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if (left['dtype'] != right['dtype'] or len(a) != len(b) or len(varying) != 1
            or a[varying[0]] != lengths[0] or b[varying[0]] != lengths[1]):
        raise ValueError(f'pipeline boundary must have one token axis: {a}, {b}')
    axis = varying[0]
    return dict(axis=axis, tail=[x for i, x in enumerate(a) if i != axis], dtype=left['dtype'])


def _emit_pipeline_stage(rank, begin, end, world_size, nodes, boundaries, ranges, schemas):
    from torch.fx import Graph

    graph = Graph()
    env = {}
    positions = next(node for node in nodes if node.op == 'placeholder' and node.target == 'positions')
    env[positions] = graph.placeholder('positions')
    inputs = boundaries[rank - 1] if rank else [node for node in nodes if node.op == 'placeholder' and node is not positions]
    for node in inputs:
        env[node] = graph.placeholder(node.name)
    roots = set()

    def copy_node(node):
        if node in env:
            return env[node]
        if node.op != 'get_attr':
            raise ValueError(f'pipeline stage {rank} lost live operand {node.name}')
        roots.add(str(node.target).split('.')[0])
        env[node] = graph.node_copy(node, copy_node)
        return env[node]

    for node in nodes[begin:end]:
        if node.op in ('placeholder', 'get_attr', 'output'):
            continue
        if node.op == 'call_module':
            roots.add(str(node.target).split('.')[0])
        env[node] = graph.node_copy(node, copy_node)
    if rank == world_size - 1:
        output = next(node for node in nodes if node.op == 'output')
        graph.output(torch.fx.map_arg(output.args[0], copy_node))
        roots.update(('lm_head', 'head_transform', 'output_heads'))
    else:
        graph.output({node.name: copy_node(node) for node in boundaries[rank]})
    graph.lint()
    source = graph.python_code('self').src.replace('def forward(', f'def _forward_stage_{rank}(')
    stage_spec = dict(
        layers=list(ranges[rank]),
        roots=sorted(roots),
        inputs=schemas[rank - 1] if rank else {},
        outputs=schemas[rank] if rank < world_size - 1 else {},
    )
    return stage_spec, '\n' + source


def _pipeline_emission(module, specs, example, world_size, max_length, dtype):
    nodes = list(module.graph.nodes)
    index = {node: i for i, node in enumerate(nodes)}
    ranges, cuts, boundaries = _partition_pipeline_cuts(nodes, index, specs, world_size)
    lengths, observations = _observe_boundary_shapes(module, boundaries, example, max_length, dtype)
    schemas = [
        {node.name: _boundary_descriptor(observations[0][node.name], observations[1][node.name], lengths) for node in boundary}
        for boundary in boundaries
    ]
    stages = []
    code = ''
    for rank, (begin, end) in enumerate(zip(cuts, cuts[1:])):
        stage_spec, stage_src = _emit_pipeline_stage(rank, begin, end, world_size, nodes, boundaries, ranges, schemas)
        stages.append(stage_spec)
        code += stage_src
    return dict(size=world_size, dtype=str(dtype).removeprefix('torch.'), stages=stages), code

def _pipeline_pack(values, schema):
    result = {}
    def visit(value, description, key):
        if 'items' in description:
            for i, (item, item_schema) in enumerate(zip(value, description['items'])):
                visit(item, item_schema, f'{key}.{i}')
        else:
            wire = value.movedim(description['axis'], 0).contiguous()
            if list(wire.shape[1:]) != description['tail']:
                raise ValueError(f'pipeline boundary shape changed: {key}, {tuple(wire.shape)}')
            if str(wire.dtype).removeprefix('torch.') != description['dtype']:
                raise ValueError(f'pipeline boundary dtype changed: {key}, {wire.dtype}')
            result[key] = wire
    for key, description in schema.items():
        visit(values[key], description, key)
    return result

def _pipeline_unpack(values, schema):
    def visit(description, key):
        if 'items' in description:
            items = [visit(item, f'{key}.{i}') for i, item in enumerate(description['items'])]
            return tuple(items) if description['kind'] == 'tuple' else items
        return values[key].movedim(0, description['axis'])
    return {key: visit(description, key) for key, description in schema.items()}

