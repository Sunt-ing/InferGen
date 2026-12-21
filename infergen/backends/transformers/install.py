"""Coordinate rebasing, context routing, position binding, and install()."""
from __future__ import annotations
from inspect import signature, unwrap
import operator
from types import MethodType
from typing import Any

import torch
from torch import nn
from torch.fx import Graph, GraphModule, Node
from transformers import PreTrainedModel

from infergen.acceleration.emission import (
    HeadSuffixMath as _HeadSuffixMath,
    coordinate_graph as _coordinate_graph,
    head_transform as _head_transform,
)
from infergen.acceleration.lowering import lower
from infergen.backends._fx_lower import (
    build_head_transform_module,
    rope_config,
    verify_linear_positions,
)
from infergen.ir import validate_state_contract

from infergen.backends._token_stream import (
    _check,
    _kernel_index,
    _find_placeholder,
    _finalize_graph,
    _bounded_rope_capture,
)
from infergen.backends.transformers.hidden_stream import (
    _CausalWindow,
    _HiddenStream,
    _Recurrence,
    _bind_causal_windows,
    _Attention,
    _adapt_mask_factory,
    _Retention,
    _SharedHistory,
    _CrossAttention,
    _forward,
    _stateful_forward,
)

_INDEX_TARGETS = (
    "aten.index.Tensor", "aten.gather.default", "aten.embedding.default",
    "aten.select.int", "aten.index_select.default", "aten.slice.Tensor", "aten.take.default",
)

def _ancestry(nodes):
    seen, pending = set(), list(nodes)
    while pending:
        if (current := pending.pop()) not in seen:
            seen.add(current)
            pending.extend(arg for arg in current.all_input_nodes if isinstance(arg, Node))
    return seen

def _copy_subgraph(graph, targets, *, keep_placeholders=False, single=False):
    region, env = Graph(), {}
    def copy(node):
        if node not in env:
            env[node] = region.placeholder(node.target) if node.op == "placeholder" else region.node_copy(node, copy)
        return env[node]
    if keep_placeholders:
        ancestors = _ancestry(targets)
        for node in graph.graph.nodes:
            if node in ancestors or node.op == "placeholder":
                copy(node)
    region.output(copy(targets[0]) if single else tuple(copy(n) for n in targets))
    if keep_placeholders:
        region.lint()
    return GraphModule(graph, region)

def _rebase_coordinates(graph, specs, max_length):
    nodes = list(dict.fromkeys(
        arg for node in graph.graph.nodes if (idx := _kernel_index(node)) is not None
        for arg in (node.args[2:4] if specs[idx]["kind"] == "retention"
                    else node.args[4:6] if specs[idx]["kind"] == "cross_attention" else ())
    ))
    if not nodes:
        return
    positions, closure = _find_placeholder(graph, "positions"), _ancestry(nodes)
    ranges = [n for n in closure if str(n.target) in ("aten.arange.default", "aten.arange.start", "aten.arange.start_step")]
    _check(not ranges, "stateful mixers do not build their coordinates from a token range; the plan cannot follow the committed position")
    for node in ranges:
        start, step = ((0, 1) if str(node.target) == "aten.arange.default"
                       else (node.args[0], 1 if str(node.target) == "aten.arange.start" else node.args[2]))
        val = node.meta.get("val")
        _check(type(start) is not int or start != 0 or type(step) is not int or step != 1
               or not isinstance(val, torch.Tensor) or val.ndim != 1 or val.dtype != torch.int64,
               f"{node.name}: the plan's positions are not a zero-based token range")
        _check(any(u not in closure and (u.op != "call_function" or str(u.target) in _INDEX_TARGETS) for u in node.users),
               f"{node.name}: token positions are used as indices outside the certified coordinates")

    def eval_coords(module, length, offset=0):
        names = [n.target for n in module.graph.nodes if n.op == "placeholder"]
        by_name = {"tokens": torch.zeros(length, dtype=torch.long), "positions": torch.arange(offset, offset + length)}
        if bad := next((n for n in names if n not in by_name), None):
            raise ValueError(f"coordinate plan reads an unexpected input {bad}")
        return module(*(by_name[n] for n in names))

    sample, before = [l for l in (1, 2, 3, 5, 8) if l <= max_length], _copy_subgraph(graph, nodes)
    reference = {l: eval_coords(before, l) for l in sample}
    for node in ranges:
        node.replace_all_uses_with(positions)
        graph.graph.erase_node(node)
    graph.graph.lint()
    after = _copy_subgraph(graph, nodes)
    for l in sample:
        _check(any(not torch.equal(b, s) for b, s in zip(reference[l], eval_coords(after, l))),
               f"coordinates at length {l} are not positions 0..{l - 1}")
    for offset, l in ((1, 2), (2, 3)):
        if offset + l in reference:
            _check(any(not torch.equal(b[offset:], s) for b, s in zip(reference[offset + l], eval_coords(after, l, offset))),
                   f"coordinates at offset {offset} depend on how many positions precede them")

def _route_context(graph, specs):
    placeholders = [n.target for n in graph.graph.nodes if n.op == "placeholder"]
    if placeholders != ["tokens", "positions"]:
        raise ValueError(f"stateful plans need one token input and the plan's own positions, got {placeholders}")
    first = next(n for n in graph.graph.nodes if n.op not in ("placeholder", "get_attr"))
    with graph.graph.inserting_before(first):
        context = graph.graph.placeholder("context")
    shared = {}
    for node in list(graph.graph.nodes):
        if (idx := _kernel_index(node)) is None:
            continue
        kind = specs[idx]["kind"]
        if kind in ("attention", "retention", "cross_attention") and len(node.args) > 1:
            node.args = (node.args[0], context, *node.args[2:])
        if kind != "cross_attention":
            continue
        key, value = node.args[2], node.args[3]
        _check(bool(shared) and (key, value) not in shared, "the plan projects two different shared pairs; the cache holds one")
        if (key, value) not in shared:
            if not hasattr(graph, "_infergen_shared_history"):
                graph.add_module("_infergen_shared_history", _SharedHistory())
            with graph.graph.inserting_before(node):
                shared[(key, value)] = graph.graph.call_module("_infergen_shared_history", (key, value, context))
        history = shared[(key, value)]
        with graph.graph.inserting_before(node):
            full_key = graph.graph.call_function(operator.getitem, (history, 0))
            full_value = graph.graph.call_function(operator.getitem, (history, 1))
        full_key.meta, full_value.meta = dict(key.meta), dict(value.meta)
        node.args = (*node.args[:2], full_key, full_value, *node.args[4:])

def _bind_position_tables(graph, max_length, specs):
    changed = False
    for node in list(graph.graph.nodes):
        if str(node.target) == "aten.embedding.default":
            weight, indices, index_arg = node.args[0], node.args[1], 1
        elif str(node.target) == "aten.index_select.default" and node.args[1] == 0:
            weight, indices, index_arg = node.args[0], node.args[2], 2
        else:
            continue
        if weight.op != "get_attr" or weight.meta["val"].ndim != 2:
            continue
        try:
            evaluate = _coordinate_graph(graph, (indices,))
        except ValueError:
            continue
        if not any(str(n.target).startswith("aten.arange.") for n in evaluate.graph.nodes):
            continue
        first, = evaluate(torch.zeros(1, dtype=torch.long))
        _check(first.numel() != 1 or first.dtype != torch.int64 or first.ndim not in (1, 2),
               "position table requires one integer index per token")
        offset = int(first.item())
        _check(offset < 0 or operator.attrgetter(str(weight.target))(graph).shape[0] < max_length + offset,
               "position table does not cover the certified context")
        verify_linear_positions(
            evaluate, offset, first.ndim, max_length,
            "position table indices are not consecutive token positions",
        )
        with graph.graph.inserting_before(node):
            if (context := _find_placeholder(graph, "context")) is None:
                _route_context(graph, specs)
                context = _find_placeholder(graph, "context")
            shifted = graph.graph.call_function(operator.getitem, (context, 3))
            if first.ndim == 1:
                shifted = graph.graph.call_function(torch.ops.aten.reshape.default, (shifted, [-1]))
            if offset:
                shifted = graph.graph.call_function(torch.ops.aten.add.Scalar, (shifted, offset))
        arguments = list(node.args)
        arguments[index_arg] = shifted
        node.args = tuple(arguments)
        changed = True
    return changed

def _check_retention_slots(specs, source):
    groups = {}
    for spec in specs:
        if spec["kind"] != "retention":
            continue
        mod = source.get_submodule(spec["source"])
        layer_idx = getattr(mod, "layer_idx", None)
        pieces = spec["source"].split(".")
        if isinstance(layer_idx, int):
            parent = ".".join(pieces[:-2]) if len(pieces) >= 2 and pieces[-2].isdigit() else ".".join(pieces[:-1])
            groups.setdefault(parent, []).append(layer_idx)
        else:
            match = next(((int(pieces[i + 1]), ".".join(pieces[:i + 1]))
                          for i in range(len(pieces) - 1) if pieces[i + 1].isdigit()), None)
            _check(match is None, f"retention source {spec['source']} has no layer_idx or indexed container; its cache slot cannot be proved")
            groups.setdefault(match[1], []).append(match[0])
    for container, numbers in groups.items():
        _check(numbers != list(range(len(numbers))),
               f"retention slots under {container} are {numbers}, but the model cache is indexed by self-decoder layer")

_SUPPORTED_KINDS = frozenset((
    'attention', 'retention', 'cross_attention', 'dense_mlp', 'norm', 'mlp',
    'moe', 'ungated_moe', 'biased_clamped_moe', 'token_routed_moe',
    'routed_expert_bank', 'weighted_shared_expert_bank', 'recurrence',
))

def _build_transformers_output_head(source, model, head_suffix, max_length):
    head, logit_transform = model.get_output_embeddings(), []
    with _bounded_rope_capture(model, max_length):
        head_transform = _head_transform(source, head, max_length, torch.arange(8),
                                         logit_transform, _captured_suffix=head_suffix or None)
    head_modules = [build_head_transform_module(it, source=source) for it in head_transform]
    logit_values = {item['kind']: item['value'] for item in logit_transform}
    output_head = nn.Sequential(*head_modules, _HeadSuffixMath(head, softcap=logit_values.get('softcap'), scale=logit_values.get('scale')))
    if any(item['kind'] == 'pointwise' for item in logit_transform):
        from infergen.acceleration.emission import LogitPointwise
        output_head.append(LogitPointwise(logit_transform))
    return output_head


def _install_transformers_kernels(graph, specs, source, model):
    slots = 0
    for index, spec in enumerate(specs):
        target, kind = f"kernels_{index}", spec["kind"]
        if kind == "retention":
            graph.set_submodule(target, _Retention(source.get_submodule(spec["source"]), slot=slots, chunk_size=spec.get("chunk_size")))
            slots += 1
        elif kind == "cross_attention":
            graph.set_submodule(target, _CrossAttention(source.get_submodule(spec["source"])))
        elif kind in ("dense_mlp", "moe", "biased_clamped_moe"):
            native = graph.get_submodule(target).native
            if kind == "biased_clamped_moe":
                native.region = source.get_submodule(spec["source"])
            graph.set_submodule(target, native)
        elif kind in ("norm", "mlp", "ungated_moe"):
            graph.set_submodule(target, source.get_submodule(spec["source"]))
        elif kind == "recurrence":
            ref = graph.get_submodule(target)
            graph.set_submodule(target, _Recurrence(ref.body, ref.count, convolution=spec.get("convolution")))
    cache_slots, scopes, invocations, depths = {}, {}, [], {}
    for node in graph.graph.nodes:
        idx = _kernel_index(node)
        if idx is None or specs[idx]["kind"] != "attention" or idx in scopes:
            continue
        scopes[idx] = len(scopes)
        invocations.append(dict(kernel=idx, source=specs[idx]["source"], scope=scopes[idx]))
        depths[specs[idx]["source"]] = depths.get(specs[idx]["source"], 0) + 1
    routing = cache_slots if max(depths.values(), default=1) > 1 else None
    for item in invocations:
        spec = specs[item["kernel"]]
        attn_mod = source.get_submodule(spec["source"])
        outputs = tuple(spec["outputs"]) if spec.get("named_kv") else None
        _check(outputs is not None and "shared_kv_states" not in signature(attn_mod.forward).parameters,
               f"{spec['source']}: Transformers backend shared KV requires a shared_kv_states attention parameter")
        graph.set_submodule(f"kernels_{item['kernel']}", _Attention(
            attn_mod, cache_slots=routing, scope=item["scope"],
            alibi_slopes=spec.get("alibi_slopes"), mask_inverted=spec.get("mask_inverted", False),
            sliding_window=spec.get("sliding_window"), outputs=outputs,
        ))
    model._infergen_final_exit = max(depths.values()) - 1 if depths else 0
    model._infergen_explicit_exit = model._infergen_final_exit > 0 and "exit_at_step" in signature(model.forward).parameters
    backbone_globals = getattr(unwrap(model.get_submodule(source._trunk_path).forward), "__globals__", {})
    source_mask_factory = backbone_globals.get("create_causal_mask")
    model._infergen_mask_factory_origin = "source" if source_mask_factory is not None else "generic"
    model._infergen_mask_factory = model._infergen_mask_source_factory = source_mask_factory
    model._infergen_dynamic_key_bias = any(spec.get("dynamic_key_bias") for spec in specs)
    if source_mask_factory is not None:
        model._infergen_mask_factory, model._infergen_mask_embeds_keyword, model._infergen_mask_accepts_cache_position = _adapt_mask_factory(source_mask_factory)
    source_sliding_factory = backbone_globals.get("create_sliding_window_causal_mask")
    mask_keys = {"sliding_attention" if specs[i["kernel"]].get("sliding_window") else "full_attention" for i in invocations}
    if source_sliding_factory is not None and "sliding_attention" in mask_keys:
        model._infergen_mask_factories = {"sliding_attention": _adapt_mask_factory(source_sliding_factory, force=True)[0]}
        if "full_attention" in mask_keys:
            model._infergen_mask_factories["full_attention"] = model._infergen_mask_factory
    model._infergen_attention_invocations = invocations
    model._infergen_trunk_path = source._trunk_path
    trunk = model.get_submodule(source._trunk_path)
    rotary = getattr(trunk, "rotary_emb", None)
    if callable(rotary) and "layer_type" in signature(rotary.forward).parameters:
        model._infergen_rotary_layer_types = tuple(dict.fromkeys(
            graph.get_submodule(f"kernels_{i['kernel']}").rotary_type for i in invocations))
    model._infergen_cache_slots = cache_slots


def _rewrite_batch_io(graph):
    tokens = next(n for n in graph.graph.nodes if n.op == "placeholder" and n.target != "positions")
    adapters, lengths = [], set()
    for user in list(tokens.users):
        if str(user.target) == "aten.sym_size.int" and user.args[1:] == (0,):
            user.args = (tokens, 1)
            lengths.add(user)
        elif str(user.target) == "aten.unsqueeze.default" and user.args[1] == 0:
            adapters.append(user)
        else:
            raise ValueError(f"unsupported token-input consumer: {user.target}")
    _check(len(adapters) != 1, "capture does not have a single leading batch adapter")
    adapters[0].replace_all_uses_with(tokens)
    graph.graph.erase_node(adapters[0])
    views = [n for n in graph.graph.nodes
             if str(n.target) in ("aten.view.default", "aten.reshape.default")
             and len(n.args[1]) >= 3 and n.args[1][0] == 1
             and isinstance(n.args[1][1], Node) and n.args[1][1] in lengths]
    if views:
        with graph.graph.inserting_after(tokens):
            batch = graph.graph.call_function(torch.ops.aten.sym_size.int, (tokens, 0))
        for node in views:
            node.args = (node.args[0], [batch, *node.args[1][1:]])
    output = next(n for n in graph.graph.nodes if n.op == "output")
    hidden = output.args[0][0]
    _check(str(hidden.target) != "aten.squeeze.dim" or hidden.args[1] != 0,
           "capture does not return a leading-batch hidden state")
    output.args = (hidden.args[0],)
    graph.graph.erase_node(hidden)


def install(model: PreTrainedModel, *, max_length: int = 256, dtype: torch.dtype | None = None,
            skip_cross_prefill: bool = False,
            restore_attn_implementation: str | None = "sdpa") -> list[dict[str, Any]]:
    _check(hasattr(model, "_infergen_graph"), "Transformers backend is already installed")
    parameters = next(model.parameters())
    _check(parameters.device.type != "cpu", "certify CPU weights before selecting the serving device")
    _check(dtype is not None and dtype != parameters.dtype,
           f"capture dtype {dtype} is not the model dtype {parameters.dtype}; cast the model first, so the certificate and the served weights are one dtype")
    _check(parameters.dtype != torch.float32 and dtype is None,
           "certify FP32 CPU weights before selecting the serving dtype/device, or pass dtype=<the model's dtype> to capture at the serving dtype")
    _check(parameters.dtype not in (torch.float32, torch.bfloat16, torch.float16),
           f"capture dtype {parameters.dtype} is not a supported serving dtype")
    model._infergen_skip_cross_prefill = bool(skip_cross_prefill)
    theta, _ = rope_config(model.config, default_theta=10000.0)
    max_position = next((v for k in ("max_position_embeddings", "max_seq_len") if (v := getattr(model.config, k, None)) is not None), None)
    _check(max_position is None, "model config must declare max_position_embeddings or max_seq_len")
    options = dict(max_length=max_length, rope_theta=theta, max_position=max_position,
                   fuse_residual_norm=False, bind_request_positions=False, detect_rope_fp16=False)
    orig_attn_impl = getattr(model.config, "_attn_implementation", None)
    if orig_attn_impl != "eager":
        model.config._attn_implementation = "eager"
    head_suffix, source = {}, _HiddenStream(model.eval())
    try:
        try:
            with _bounded_rope_capture(model, max_length):
                specs, graph = lower(source, torch.arange(8), _head_suffix_capture=head_suffix, **options)
        except Exception as error:
            torch._dynamo.reset()
            head_suffix = {}
            try:
                source = _HiddenStream(model.eval(), explicit_mask=True)
                with _bounded_rope_capture(model, max_length):
                    specs, graph = lower(source, torch.arange(8), **options)
            except Exception as fallback:
                raise error from fallback
    except Exception:
        if orig_attn_impl is not None:
            model.config._attn_implementation = orig_attn_impl
        raise
    if unsupported := sorted({spec['kind'] for spec in specs} - _SUPPORTED_KINDS):
        raise ValueError(f'Transformers backend has no execution/state mapping for {unsupported}')
    state_contracts = tuple(validate_state_contract(spec['state_contract']) for spec in specs)
    output_head = _build_transformers_output_head(source, model, head_suffix, max_length)
    _install_transformers_kernels(graph, specs, source, model)
    stateful = any(spec["kind"] in ("retention", "cross_attention") for spec in specs)
    model._infergen_stateful = model._infergen_context_input = stateful
    if stateful:
        factory = getattr(model, "_infergen_new_cache", None) or getattr(model, "_new_cache", None)
        _check(not callable(factory), "stateful mixers need a model-owned cache constructor (`_new_cache`)")
        model._infergen_cache_factory = factory
        _check_retention_slots(specs, source)
        _route_context(graph, specs)
        _rebase_coordinates(graph, specs, max_length)
        graph.graph.eliminate_dead_code()
    else:
        _check(skip_cross_prefill, "skip_cross prefill needs a stateful plan with one shared K/V history")
    if _bind_position_tables(graph, max_length, specs):
        if _find_placeholder(graph, "context") is None:
            _route_context(graph, specs)
        model._infergen_context_input = True
        graph.graph.eliminate_dead_code()
    model._infergen_causal_windows = _bind_causal_windows(graph, source, model)
    model._infergen_recurrences = tuple(m for m in graph.modules() if isinstance(m, _Recurrence))
    _rewrite_batch_io(graph)
    graph = _finalize_graph(graph, prune_submodules=True)
    model._infergen_uses_1d_positions = (
        bool(model._infergen_context_input)
        and any(n.op == "placeholder" and n.target == "positions" and len(n.users) > 0 for n in graph.graph.nodes)
    )
    if skip_cross_prefill:
        history = next((n for n in graph.graph.nodes if n.op == "call_module" and n.target == "_infergen_shared_history"), None)
        _check(history is None, "the plan has no shared K/V append to cut the cache-only prefill at")
        prefix_graph = _copy_subgraph(graph, [history], keep_placeholders=True, single=True)
        stateful_types = (_Retention, _SharedHistory, _Attention, _Recurrence, _CausalWindow)
        full_stateful = {name for name, mod in graph.named_modules() if isinstance(mod, stateful_types)}
        prefix_stateful = {name for name, mod in prefix_graph.named_modules() if isinstance(mod, stateful_types)}
        _check(not full_stateful <= prefix_stateful,
               f"skip_cross_prefill would bypass stateful layers: {sorted(full_stateful - prefix_stateful)}")
        model.add_module("_infergen_prefix_graph", prefix_graph)
    model.add_module("_infergen_graph", graph)
    model.add_module("_infergen_output_head", output_head)
    model._infergen_state_contracts = state_contracts
    model._infergen_cache_owner = 'model' if stateful else 'transformers'
    model._infergen_max_length = max_length
    model.forward = MethodType(_stateful_forward if stateful else _forward, model)
    if restore_attn_implementation is not None:
        has_eager_only_attn = any(
            spec.get("alibi_slopes") or spec.get("mask_inverted") or spec.get("logits_soft_cap") is not None
            for spec in specs
        )
        if restore_attn_implementation == "sdpa":
            if getattr(model, "_supports_sdpa", False) and not has_eager_only_attn:
                model.config._attn_implementation = "sdpa"
            elif orig_attn_impl is not None:
                model.config._attn_implementation = orig_attn_impl
        else:
            model.config._attn_implementation = restore_attn_implementation
    return specs
