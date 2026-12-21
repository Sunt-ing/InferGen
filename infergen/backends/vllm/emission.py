"""vLLM kernel package emit() compiler."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.fx.graph import CodeGen

from infergen.acceleration.emission import (
    EmissionReference as _EmissionReference,
    check_emission as _check_emission,
)
from infergen.acceleration.lowering import lower
from infergen.backends._fx_lower import rope_config as _rope_config
from infergen.backends.vllm.emission_passes import (
    _bind_lifted_tensors,
    _build_base_spec,
    _check_compile_and_state_compatibility,
    _cleanup_emitted_fx_graph,
    _collect_module_aliases,
    _probe_base_hidden_and_expected,
    _rewrite_embeddings_and_positions,
    _rewrite_get_attrs_and_channel_scales,
    _rewrite_residual_linears,
    _validate_emit_inputs,
    _wrap_token_hidden_stream,
)
from infergen.backends.vllm.emission_prep import (
    _derive_check_example,
    _fuse_gated_short_conv,
)


_ATTENTION_KINDS = frozenset((
    'attention', 'routed_attention', 'block_sparse_attention',
    'prefix_attention', 'dense_mla', 'sparse_attention',
))


@dataclass(frozen=True)
class _PackageRenderContext:
    out_dir: str | Path
    source: nn.Module
    graph: Any
    spec: dict[str, Any]
    specs: list[dict[str, Any]]
    deltas: list[dict[str, Any]]
    constant_tensors: dict[str, torch.Tensor]
    check_example: torch.Tensor
    expected: Any
    architecture: str
    max_length: int
    pipeline_parallel_size: int
    pipeline_dtype: torch.dtype | None
    compile_model: bool
    validation_target: tuple | None
    declared_fp32_agreement: bool


def _render_and_validate_package(ctx: _PackageRenderContext):
    graph = ctx.graph
    spec = ctx.spec
    specs = ctx.specs
    graph.graph.set_codegen(CodeGen())
    graph.recompile()
    directory = Path(ctx.out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    constant_loader = ''
    if ctx.constant_tensors:
        spec['constant_file'] = 'model-constants.pt'
        torch.save(ctx.constant_tensors, directory / spec['constant_file'])
        constant_loader = (
            'from pathlib import Path\n'
            "SPEC['channel_scale_constants'] = torch.load(\n"
            "    Path(__file__).with_name(SPEC['constant_file']), map_location='cpu', weights_only=True)\n\n"
        )
    pipeline_code = ''
    if ctx.pipeline_parallel_size > 1:
        from infergen.backends.vllm.pipeline import _pipeline_emission
        resolved_dtype = ctx.pipeline_dtype or (
            ctx.validation_target[1] if ctx.validation_target else next(ctx.source.parameters()).dtype
        )
        spec['pipeline'], pipeline_code = _pipeline_emission(
            graph, specs, ctx.check_example, ctx.pipeline_parallel_size, ctx.max_length, resolved_dtype,
        )
    forward = graph.code.replace(
        'positions):',
        'positions, intermediate_tensors=None, **kwargs):\n    if positions.ndim == 2:\n        positions = positions[0]',
    )
    has_short_conv = any(k['kind'] == 'gated_short_conv' for k in specs)
    has_recurrence = any(k['kind'] == 'recurrence' for k in specs)
    has_mixer = any(k['kind'] == 'mixer' for k in specs)
    has_inner = has_recurrence or has_short_conv or bool(ctx.deltas) or has_mixer
    has_attention = any(k['kind'] in _ATTENTION_KINDS for k in specs)
    is_hybrid = has_inner and has_attention
    is_attention_free = has_inner and not has_attention
    base_cls = (
        'DeltaCacheProtocol, ' if ctx.deltas
        else '_MixerStateInterface, ' if has_mixer
        else '_GatedShortConvStateInterface, ' if has_short_conv
        else '_RecurrenceStateInterface, ' if has_recurrence else ''
    )
    contents = (
        '"""Generated kernel lowering of the captured forward graph."""\n'
        'import torch\nfrom torch import device\n'
        'from infergen.backends.vllm import KernelModel, _MixerStateInterface, _RecurrenceStateInterface, _GatedShortConvStateInterface\n'
        'from infergen.acceleration.primitives import DeltaCacheProtocol\n'
        f'SPEC = {spec!r}\n\n' + constant_loader
        + ('try:\n'
           '    from vllm.compilation.decorators import support_torch_compile\n'
           'except ImportError:\n'
           '    support_torch_compile = lambda **kw: (lambda cls: cls)\n'
           "@support_torch_compile(dynamic_arg_dims={'input_ids': 0, 'positions': -1, 'intermediate_tensors': 0})\n"
           if ctx.compile_model else '')
        + f'class {ctx.architecture}({base_cls}KernelModel):\n'
        + (f'    recurrence_spec = SPEC\n    has_inner_state = True\n    is_hybrid = {is_hybrid!r}\n' if has_recurrence else '')
        + (f'    short_conv_spec = SPEC\n    has_inner_state = True\n    is_hybrid = {is_hybrid!r}\n' if has_short_conv else '')
        + (f'    gated_delta_config = {ctx.deltas[0]["config"]!r}\n    has_inner_state = True\n    is_hybrid = {is_hybrid!r}\n' if ctx.deltas else '')
        + (f'    mixer_spec = SPEC\n    has_inner_state = True\n    is_hybrid = {is_hybrid!r}\n' if has_mixer else '')
        + ('    is_attention_free = True\n' if is_attention_free else '')
        + '    def __init__(self, vllm_config, prefix=""):\n'
        + '        super().__init__(vllm_config=vllm_config, spec=SPEC, prefix=prefix)\n'
        + '\n'.join('    ' + line for line in (forward + pipeline_code).strip().splitlines()) + '\n'
    )
    _check_emission(
        contents, ctx.architecture, graph, ctx.check_example, ctx.expected,
        directory / 'emission-validation.json', declared_fp32_agreement=ctx.declared_fp32_agreement,
    )
    if ctx.validation_target is not None:
        device, dtype = ctx.validation_target
        serving_source, serving_graph = copy.deepcopy((ctx.source, graph))
        serving_source.to(device=device, dtype=dtype)
        serving_graph.to(device=device, dtype=dtype)
        serving_example = ctx.check_example.to(device)
        for module in serving_graph.modules():
            if isinstance(module, _EmissionReference):
                module.example = serving_example
                module.serving_math = True
        with torch.no_grad():
            expected = serving_source(serving_example)
        _check_emission(
            contents, ctx.architecture, serving_graph, serving_example, expected,
            directory / 'emission-validation-serving.json',
        )
    target = directory / 'infergen_vllm_model.py'
    target.write_text(contents)
    (directory / 'kernel-plan.json').write_text(json.dumps(spec, indent=2) + '\n')
    return target


def emit(out_dir: str | Path, source: nn.Module, example: torch.Tensor, *, architecture: str, max_length: int,
         rope_theta: float | None = None, max_position: int | None = None, check_length: int | None = None,
         _validation_target: tuple | None = None, pipeline_parallel_size: int = 1,
         pipeline_dtype: torch.dtype | None = None, allow_unverified_numerics: bool = False,
         summary_recenter: bool = False, compile_model: bool | None = None,
         declared_fp32_agreement: bool = False, unused_checkpoint_keys: tuple[str, ...] | list[str] | set[str] = (),
         ignore_extra_checkpoint_keys: bool = False) -> Path | None:
    source = _wrap_token_hidden_stream(source, example)
    cfg = getattr(getattr(source, 'inner', source), 'config', None)
    if cfg is not None:
        if rope_theta is None:
            rope_theta, _ = _rope_config(cfg, default_theta=10000.0)
        if max_position is None:
            max_position = getattr(cfg, 'max_position_embeddings', None) or max_length
    embedding, heads, head = _validate_emit_inputs(source, architecture, max_length, check_length, _validation_target)
    head_suffix = {}
    specs, graph = lower(
        source, example, max_length=max_length, rope_theta=rope_theta, max_position=max_position,
        _mixer_acceleration=True, _finite_causal_floor=True,
        allow_unverified_numerics=allow_unverified_numerics, summary_recenter=summary_recenter,
        _head_suffix_capture=head_suffix,
    )
    _bind_lifted_tensors(graph, source)
    _fuse_gated_short_conv(graph, specs, source)
    deltas, resolved_compile = _check_compile_and_state_compatibility(specs, compile_model, pipeline_parallel_size)
    check_example = _derive_check_example(source, specs, example, max_length, check_length)
    expected, observed_hidden_dtype = _probe_base_hidden_and_expected(source, check_example)
    module_aliases, signatures = _collect_module_aliases(source, graph, specs)
    spec, parameters = _build_base_spec(
        source, graph, specs, embedding, heads, head, check_example, example,
        max_length, head_suffix, observed_hidden_dtype,
        unused_checkpoint_keys=unused_checkpoint_keys,
        ignore_extra_checkpoint_keys=ignore_extra_checkpoint_keys,
    )
    checkpoint_state = None
    def _checkpoint_state():
        nonlocal checkpoint_state
        if checkpoint_state is None:
            checkpoint_state = source.state_dict()
        return checkpoint_state
    position_module = _rewrite_embeddings_and_positions(
        graph, source, spec, specs, max_length, _checkpoint_state,
    )
    _rewrite_residual_linears(graph, source, spec, parameters, module_aliases, signatures)
    constant_tensors = _rewrite_get_attrs_and_channel_scales(graph, source, spec, specs, _checkpoint_state)
    _cleanup_emitted_fx_graph(graph, specs, embedding, head, position_module, example)
    if compile_model is None and resolved_compile and any(
            item.get('requires_full_prefix') or item.get('full_prefix_refresh') or item['kind'] == 'prefix_attention'
            for item in specs):
        resolved_compile = False
    return _render_and_validate_package(_PackageRenderContext(
        out_dir=out_dir, source=source, graph=graph, spec=spec, specs=specs, deltas=deltas,
        constant_tensors=constant_tensors, check_example=check_example, expected=expected,
        architecture=architecture, max_length=max_length, pipeline_parallel_size=pipeline_parallel_size,
        pipeline_dtype=pipeline_dtype, compile_model=resolved_compile,
        validation_target=_validation_target, declared_fp32_agreement=declared_fp32_agreement,
    ))
