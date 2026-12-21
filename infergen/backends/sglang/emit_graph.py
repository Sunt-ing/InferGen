"""Dense template certification, short-conv fusion, and graph emission."""
from __future__ import annotations

import copy, operator, pprint
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.fx import Graph, Node
from torch.fx.graph import CodeGen

from infergen.backends._fx_lower import (
    collect_module_aliases,
    match_gated_short_conv_core,
    normalize_fx_device_and_dtype,
)
from infergen.ir import validate_state_contract

from infergen.backends.sglang.modules import (
    _GRAPH_TEMPLATE,
    _CONTIGUOUS_OUTPUT_OPS,
    _RANK_AGNOSTIC_OPS,
    _TRANSPOSE_PAIRS,
    _ATTN_MAPPED,
    _ATTN_NEUTRAL,
    _DENSE_REQUIRED_KEYS,
    _fail_if,
    _strip_noop,
    _resolve_attr,
    _get_attr,
    _graph_placeholders,
    _strip_prefix,
    _all_aliases,
    _call_index,
    _is_standard_rmsnorm,
    _rope_config,
    _write_package,
    _match_output_head,
    _OneStream,
    _CertifiedAttentionFeatures,
)

def _certify_dense_template(kernels, graph):
    msg = 'SGLang dense template does not match the complete lowered forward'
    refuse = lambda _reason=None: _fail_if(True, msg)
    def op(node, target, count):
        node = _strip_noop(node)
        _fail_if(not isinstance(node, Node) or str(node.target) != target or len(node.args) != count or bool(node.kwargs), msg)
        return node.args

    calls = [n for n in graph.graph.nodes if n.op == 'call_module']
    _fail_if(len(calls) != len(kernels) or len(kernels) < 5 or bool((len(kernels) - 1) % 4), msg)
    count = (len(kernels) - 1) // 4
    _fail_if([e['kind'] for e in kernels] != ['norm', 'attention', 'norm', 'mlp'] * count + ['norm']
             or [n.target for n in calls] != [f'kernels_{i}' for i in range(len(kernels))]
             or any(n.kwargs for n in calls), msg)
    pos_node, tok_node = _graph_placeholders(graph, refuse)
    hidden = _strip_noop(calls[0].args[0])
    embedding, ids = op(hidden, 'aten.embedding.default', 2)
    _fail_if(op(ids, 'aten.unsqueeze.default', 2) != (tok_node, 0), msg)
    emb_name, emb_weight = _get_attr(graph, embedding, refuse)
    emb_names = [n for n in (emb_name, *graph.meta.get('parameter_aliases', {}).get(emb_name, ())) if n.endswith('embed_tokens.weight')]
    _fail_if(not emb_names or emb_weight.ndim != 2, msg)
    prefix, norms, mlps = emb_names[0].removesuffix('embed_tokens.weight'), [], []
    for layer in range(count):
        norm, attn, post, mlp = calls[layer * 4:layer * 4 + 4]
        specs = kernels[layer * 4:layer * 4 + 4]
        lp = f'{prefix}layers.{layer}.'
        paths = [lp + 'input_layernorm', specs[1]['source'], lp + 'post_attention_layernorm', lp + 'mlp']
        _fail_if(not paths[1].startswith(lp) or [e['source'] for e in specs] != paths
                 or norm.args != (hidden,) or attn.args != (norm, pos_node) or mlp.args != (post,), msg)
        residual = _strip_noop(post.args[0])
        _fail_if(op(residual, 'aten.add.Tensor', 2) != (hidden, attn), msg)
        hidden = _strip_noop(calls[layer * 4 + 4].args[0])
        _fail_if(op(hidden, 'aten.add.Tensor', 2) != (residual, mlp), msg)
        norms.extend((specs[0], specs[2]))
        mlps.append(specs[3])
    _fail_if(kernels[-1]['source'] != prefix + 'norm', msg)
    norms.append(kernels[-1])
    eps, width, intermediate = norms[0]['eps'], int(emb_weight.shape[1]), mlps[0]['intermediate']
    _fail_if(any(not _is_standard_rmsnorm(e, width, eps) for e in norms)
             or any(e.get('packed_mlp') or e.get('mlp_names') or e.get('biases') or e['hidden_act'] != 'silu'
                    or e['width'] != width or e['intermediate'] != intermediate for e in mlps), msg)
    head_tied, _ = _match_output_head(graph, calls[-1], emb_weight, refuse, strict_squeeze=True)
    result = dict(num_layers=count, hidden_size=width, intermediate_size=intermediate,
                  vocab_size=int(emb_weight.shape[0]), rms_norm_eps=eps, hidden_act='silu', prefix=prefix)
    if head_tied is not None: result['tie_word_embeddings'] = head_tied
    return result

def _check_attention_features(entry, template=None, *, strict_dense=True):
    _fail_if(validate_state_contract(entry['state_contract'])['representation'] != 'kv_prefix',
             'SGLang attention requires a certified K/V prefix contract')
    unknown = entry.keys() - _ATTN_MAPPED - _ATTN_NEUTRAL.keys()
    mismatched = {k for k in _ATTN_NEUTRAL if k in entry and entry[k] != _ATTN_NEUTRAL[k]}
    _fail_if(unknown or mismatched, 'SGLang emitter has no mapping for captured attention fields: '
             + ', '.join(sorted(unknown or mismatched)))
    if strict_dense:
        _fail_if(bool(entry.get('no_rope')) or bool(entry.get('packed_conv1d'))
                 or entry['width'] != template['hidden_size'] or entry['output_width'] != template['hidden_size']
                 or entry.get('rotary_dim', entry['head_dim']) != entry['head_dim']
                 or (entry['qk_norm'] and entry['eps'] != template['rms_norm_eps']),
                 'SGLang dense template has no mapping for the captured attention arithmetic')
    _fail_if(entry.get('value_head_dim', entry['head_dim']) != entry['head_dim']
             or entry.get('mask_kind') not in ('full_causal', 'sliding_causal')
             or type(entry.get('rope_fp16_steps', False)) is not bool or entry.get('sliding_window') == 1
             or (entry.get('qk_norm') and not all(entry.get('qk_affine', (True, True)))),
             'SGLang emitter has no mapping for the captured attention arithmetic')

def attention_features(source, example, *, max_length, rope_theta, max_position):
    from infergen.acceleration.lowering import lower
    kernels, graph = lower(source, example, max_length=max_length, rope_theta=rope_theta,
                           max_position=max_position, fuse_residual_norm=False, detect_rope_fp16=False)
    template = _certify_dense_template(kernels, graph)
    _fail_if(any(e['kind'] in ('retention', 'cross_attention') for e in kernels),
             'SGLang backend has no retention/shared-history state mapping; use the Transformers backend')
    features = [e for e in kernels if e['kind'] == 'attention']
    for entry in features:
        _check_attention_features(entry, template, strict_dense=True)
    return _CertifiedAttentionFeatures(features, template)

def _kernel_weight_bindings(kspec, stream_prefix='inner.'):
    idx, kind, prefix = kspec['index'], kspec['kind'], f"kernels_{kspec['index']}"
    sources = list(dict.fromkeys(_strip_prefix(s, stream_prefix)
                                 for s in (kspec.get('source'), *kspec.get('source_aliases', ())) if s))
    keys = lambda suffix: tuple(f'{s}.{suffix}' if s else suffix for s in sources)
    bindings = []
    if kind == 'attention':
        if kspec.get('packed_conv1d'):
            bindings += [(keys('c_attn.weight'), f'{prefix}.qkv_proj.weight', None, None, 'packed_qkv_t'),
                         (keys('c_attn.bias'), f'{prefix}.qkv_proj.bias', None, None, 'packed_qkv'),
                         (keys('c_proj.weight'), f'{prefix}.o_proj.weight', None, None, 'transpose'),
                         (keys('c_proj.bias'), f'{prefix}.o_proj.bias', None, None, None)]
        else:
            projs, biases, out_p = kspec.get('projection_paths') or {}, set(kspec.get('biases') or ()), kspec.get('output_projection', 'o_proj')
            for canon, sid in (('q_proj', 'q'), ('k_proj', 'k'), ('v_proj', 'v'), ('o_proj', None)):
                orig, tgt = projs.get(canon, out_p if canon == 'o_proj' else canon), ('o_proj' if sid is None else 'qkv_proj')
                bindings.append((keys(f'{orig}.weight'), f'{prefix}.{tgt}.weight', sid, None, None))
                if canon in biases: bindings.append((keys(f'{orig}.bias'), f'{prefix}.{tgt}.bias', sid, None, None))
            if kspec.get('qk_norm'):
                for dst_n, src_n in zip(('q_norm', 'k_norm'), kspec.get('norm_names') or ('q_norm', 'k_norm')):
                    bindings.append((keys(f'{src_n}.weight'), f'{prefix}.{dst_n}.weight', None, None, None))
    elif kind == 'norm':
        if kspec.get('affine', True):
            bindings.append((keys('weight'), f'{prefix}.norm.weight', None, None, 'unit_offset' if kspec.get('centered') else None))
        if kspec.get('bias'): bindings.append((keys('bias'), f'{prefix}.norm.bias', None, None, None))
    elif kind == 'mlp':
        biases = set(kspec.get('biases') or ())
        if packed := kspec.get('packed_mlp'):
            down = (kspec.get('mlp_names') or [None, None, 'down_proj'])[-1]
            bindings.append((keys(f'{packed}.weight'), f'{prefix}.gate_up_proj.weight', None, None, 'packed_mlp'))
            if packed in biases or 'gate_up_proj' in biases:
                bindings.append((keys(f'{packed}.bias'), f'{prefix}.gate_up_proj.bias', None, None, 'packed_mlp'))
            bindings.append((keys(f'{down}.weight'), f'{prefix}.down_proj.weight', None, None, None))
            if down in biases or 'down_proj' in biases: bindings.append((keys(f'{down}.bias'), f'{prefix}.down_proj.bias', None, None, None))
        else:
            g, u, d = kspec.get('mlp_names') or ('gate_proj', 'up_proj', 'down_proj')
            for src_n, tgt, sid in ((g, 'gate_up_proj', 0), (u, 'gate_up_proj', 1), (d, 'down_proj', None)):
                bindings.append((keys(f'{src_n}.weight'), f'{prefix}.{tgt}.weight', sid, None, None))
                if src_n in biases or (sid is None and 'down_proj' in biases):
                    bindings.append((keys(f'{src_n}.bias'), f'{prefix}.{tgt}.bias', sid, None, None))
    elif kind == 'dense_mlp':
        if lm := kspec.get('linear_mlp'):
            for src_n, tgt, has_b in ((lm['up'], 'up_proj', kspec.get('up_bias')), (lm['down'], 'down_proj', kspec.get('down_bias'))):
                bindings.append((keys(f'{src_n}.weight'), f'{prefix}.{tgt}.weight', None, None, None))
                if has_b: bindings.append((keys(f'{src_n}.bias'), f'{prefix}.{tgt}.bias', None, None, None))
        else:
            bindings += [(keys('c_fc.weight'), f'{prefix}.up_proj.weight', None, None, 'transpose'),
                         (keys('c_fc.bias'), f'{prefix}.up_proj.bias', None, None, None),
                         (keys('c_proj.weight'), f'{prefix}.down_proj.weight', None, None, 'transpose'),
                         (keys('c_proj.bias'), f'{prefix}.down_proj.bias', None, None, None)]
    elif kind == 'short_conv':
        bindings.append((tuple(kspec['conv_weight_keys']), f'{prefix}.conv_weight', None, kspec['conv_squeeze_dim'], None))
        if kspec.get('conv_bias_keys'): bindings.append((tuple(kspec['conv_bias_keys']), f'{prefix}.conv_bias', None, None, None))
    elif kind == 'gated_short_conv':
        for field, tgt, sq in (('in_weight_keys', 'in_proj.weight', None), ('in_bias_keys', 'in_proj.bias', None),
                               ('conv_weight_keys', 'conv_weight', kspec['conv_squeeze_dim']), ('conv_bias_keys', 'conv_bias', None),
                               ('out_weight_keys', 'out_proj.weight', None), ('out_bias_keys', 'out_proj.bias', None)):
            if kspec.get(field): bindings.append((tuple(kspec[field]), f'{prefix}.{tgt}', None, sq, None))
    return bindings

def _dce(g):
    g.eliminate_dead_code(is_impure_node=lambda n: n.op in ('placeholder', 'output'))

def _clone_fx_graph(graph):
    g, env = Graph(), {}
    for node in graph.graph.nodes: env[node] = g.node_copy(node, env.__getitem__)
    g.lint()
    return g

def _try_fuse_gated_conv(g, ref_graph, rec_node, conv_spec, conv_meta, fb_node, stream_prefix):
    """Local FX peephole fusion: in_proj(H->3C) -> B*x -> depthwise conv(C) -> C*y -> out_proj(C->H)."""
    m = match_gated_short_conv_core(rec_node, require_movedim_exact=True, allow_bx_init_user=False)
    if m is None or len(m['chunk_node'].args) != 3 or len(m['tr_out'].users) != 1:
        return None
    lin_out, lin_in = next(iter(m['tr_out'].users)), m['proj']
    if (str(lin_out.target) != 'aten.linear.default' or _strip_noop(lin_out.args[0]) is not m['tr_out']
            or not (isinstance(lin_in, Node) and str(lin_in.target) == 'aten.linear.default' and len(lin_in.users) == 1)):
        return None
    try:
        in_w_attr, in_w = _get_attr(ref_graph, lin_in.args[1], unwrap=True)
        in_b_attr = _get_attr(ref_graph, lin_in.args[2], unwrap=True)[0] if len(lin_in.args) > 2 and lin_in.args[2] is not None else None
        out_w_attr, out_w = _get_attr(ref_graph, lin_out.args[1], unwrap=True)
        out_b_attr = _get_attr(ref_graph, lin_out.args[2], unwrap=True)[0] if len(lin_out.args) > 2 and lin_out.args[2] is not None else None
    except ValueError:
        return None
    ch = int(conv_spec['channels'])
    if in_w.ndim != 2 or in_w.shape[0] != 3 * ch or out_w.ndim != 2 or out_w.shape[1] != ch:
        return None
    with g.inserting_before(lin_out):
        fused = g.call_module(rec_node.target, (lin_in.args[0], fb_node))
    lin_out.replace_all_uses_with(fused)
    return dict(
        kind='gated_short_conv', hidden_in=int(in_w.shape[1]), hidden_out=int(out_w.shape[0]),
        channels=ch, conv_width=int(conv_spec['width']),
        pre_indices=m['pre_indices'], post_index=m['post_index'],
        in_weight_keys=_all_aliases(ref_graph, in_w_attr, stream_prefix),
        in_bias_keys=_all_aliases(ref_graph, in_b_attr, stream_prefix) if in_b_attr else [], in_bias=bool(in_b_attr),
        out_weight_keys=_all_aliases(ref_graph, out_w_attr, stream_prefix),
        out_bias_keys=_all_aliases(ref_graph, out_b_attr, stream_prefix) if out_b_attr else [], out_bias=bool(out_b_attr),
        **conv_meta,
    )

def _rewrite_short_conv(g, ref_graph, rec_node, kspec, fb_node, stream_prefix):
    conv = kspec.get('convolution')
    _fail_if(not conv or conv['groups'] != conv['channels'] or conv['dilation'] != 1,
             f'SGLang graph emitter supports depthwise dilation=1 short-conv recurrences, got {conv!r}')
    _fail_if(len(rec_node.args) != 4 or len(rec_node.args[2]) != 1, 'short-conv recurrence requires one stream input')
    extra = rec_node.args[3]
    _fail_if(not isinstance(extra, (list, tuple)) or not (1 <= len(extra) <= 2),
             'short-conv recurrence requires [weight] or [weight, bias]')
    _fail_if(not rec_node.users or any(not (u.target is operator.getitem and len(u.args) == 2 and u.args[1] == 1) for u in rec_node.users),
             'short-conv recurrence must only expose its output stream')
    w_attr, w_val = _get_attr(ref_graph, extra[0], unwrap=True)
    b_attr = _get_attr(ref_graph, extra[1], unwrap=True)[0] if len(extra) == 2 and extra[1] is not None else None
    conv_meta = dict(
        conv_weight_keys=_all_aliases(ref_graph, w_attr, stream_prefix),
        conv_squeeze_dim=(1 if w_val.ndim == 3 and w_val.shape[1] == 1 else None),
        conv_bias_keys=_all_aliases(ref_graph, b_attr, stream_prefix) if b_attr else [], conv_bias=bool(b_attr),
    )
    rec_node.args = (rec_node.args[0], (), rec_node.args[2], rec_node.args[3])
    _dce(g)
    if (fused := _try_fuse_gated_conv(g, ref_graph, rec_node, conv, conv_meta, fb_node, stream_prefix)) is not None:
        return fused
    stream_in, users = rec_node.args[2][0], list(rec_node.users)
    if (len(users) == 1 and isinstance(stream_in, Node) and str(stream_in.target) == 'aten.movedim.int'
            and stream_in.args[1:] == (2, 0) and len(stream_in.users) == 1
            and isinstance(stream_in.args[0], Node) and str(stream_in.args[0].target) == 'aten.transpose.int'
            and tuple(stream_in.args[0].args[1:]) in _TRANSPOSE_PAIRS and len(stream_in.args[0].users) == 1
            and len(users[0].users) == 1):
        moved_out = next(iter(users[0].users))
        if str(moved_out.target) == 'aten.movedim.int' and moved_out.args[1:] == (0, 2) and len(moved_out.users) == 1:
            tr_out = next(iter(moved_out.users))
            if str(tr_out.target) == 'aten.transpose.int' and tuple(tr_out.args[1:]) in _TRANSPOSE_PAIRS:
                with g.inserting_before(tr_out):
                    call = g.call_module(rec_node.target, (stream_in.args[0].args[0], fb_node))
                tr_out.replace_all_uses_with(call)
                return dict(kind='short_conv', channels=int(conv['channels']), conv_width=int(conv['width']), **conv_meta)
    with g.inserting_before(rec_node):
        call = g.call_module(rec_node.target, (stream_in, fb_node))
    for u in users: u.replace_all_uses_with(call)
    return dict(kind='short_conv', channels=int(conv['channels']), conv_width=int(conv['width']), **conv_meta)

def _is_contiguous_producer(node, kernel_kinds):
    if not isinstance(node, Node): return False
    if node.op == 'call_module':
        target = str(node.target)
        if target.startswith(('residual_linears.', 'token_embeddings.')): return True
        idx = _call_index(node)
        return idx is not None and kernel_kinds.get(idx) != 'short_conv'
    if node.op == 'call_function':
        if node.target is operator.getitem and isinstance(node.args[0], Node):
            idx = _call_index(node.args[0])
            return idx is not None and kernel_kinds.get(idx) == 'norm'
        return str(node.target) in _CONTIGUOUS_OUTPUT_OPS
    return False

def _cleanup_graph(g, kernel_kinds):
    """Peephole cleanup of provably-redundant inference ops before rank/codegen lowering."""
    changed = True
    while changed:
        changed = False
        for node in list(g.nodes):
            if node.op != 'call_function' or node.kwargs: continue
            t, args = str(node.target), node.args
            rep = None
            if t == 'aten.alias.default' and len(args) == 1:
                rep = args[0]
            elif t == 'aten.dropout.default' and len(args) >= 3 and args[2] is False:
                rep = args[0]
            elif t == 'aten.contiguous.default' and len(args) == 1 and _is_contiguous_producer(args[0], kernel_kinds):
                rep = args[0]
            elif (t == 'aten.squeeze.dim' and len(args) == 2 and isinstance(args[0], Node)
                  and str(args[0].target) == 'aten.unsqueeze.default' and len(args[0].args) == 2
                  and not args[0].kwargs and args[1] == args[0].args[1]):
                rep = args[0].args[0]
            if rep is not None:
                node.replace_all_uses_with(rep)
                g.erase_node(node)
                changed = True
    _dce(g)

def _guard_fused_norm_aliasing(g, kernel_kinds):
    """Clone an operand of a fused 2-arg RMSNorm if that operand stays live after the in-place norm."""
    order = {n: i for i, n in enumerate(g.nodes)}
    for node in list(g.nodes):
        idx = _call_index(node)
        if idx is None or kernel_kinds.get(idx) != 'norm' or len(node.args) != 2: continue
        pos, args, changed = order[node], list(node.args), False
        for i, arg in enumerate(args):
            if isinstance(arg, Node) and (
                (i == 0 and args[0] is args[1])
                or any(u is not node and order.get(u, pos) >= pos for u in arg.users)
            ):
                with g.inserting_before(node):
                    args[i] = g.call_function(torch.ops.aten.clone.default, (arg,))
                changed = True
        if changed:
            node.args = tuple(args)

def _unwrap_1d_batch_view(ids, tok_ph):
    ids = _strip_noop(ids)
    if (isinstance(ids, Node) and str(ids.target) in ('aten.view.default', 'aten.reshape.default')
            and len(ids.args) == 2 and not ids.kwargs):
        shape = ids.args[1]
        if isinstance(shape, (list, tuple)) and len(shape) == 2 and shape[0] in (-1, 1):
            s1 = shape[1]
            if s1 == -1 or (isinstance(s1, Node) and str(s1.target) == 'aten.sym_size.int' and s1.args == (tok_ph, 0)):
                return _strip_noop(ids.args[0])
    return ids

def _can_strip_batch_dim(g, unsq_node, extra_params):
    if any(len(p['shape']) > 2 for p in extra_params): return False
    for node in g.nodes:
        if node.op != 'call_function' or node is unsq_node or node.target is operator.getitem: continue
        t = str(node.target)
        if t in _RANK_AGNOSTIC_OPS: continue
        if t in ('aten.chunk.default', 'aten.split.Tensor', 'aten.split_with_sizes.default', 'aten.cat.default'):
            dim = (node.args[2] if (t != 'aten.cat.default' and len(node.args) > 2)
                   else (node.args[1] if (t == 'aten.cat.default' and len(node.args) > 1) else node.kwargs.get('dim', 0)))
            if dim == -1: continue
        return False
    return True

def _emit_sglang_graph_package(out_dir, *, name, spec, graph_code, title):
    _fail_if(not name.isidentifier(), 'architecture name must be a Python identifier')
    indented = '\n'.join(('    ' + line if line else '') for line in graph_code.strip().splitlines())
    source = _GRAPH_TEMPLATE.format(
        title=title, name=name, spec=pprint.pformat(spec, width=100, sort_dicts=True), graph_code=indented)
    return _write_package(out_dir, name, source)

def _extract_sglang_io_and_head(g, lowered_graph, tok_ph, emb_ph, head_spec, stream_prefix):
    out_node = next(n for n in g.nodes if n.op == 'output')
    ret = _strip_noop(out_node.args[0][0] if isinstance(out_node.args[0], (tuple, list)) and len(out_node.args[0]) == 1 else out_node.args[0])
    if isinstance(ret, Node) and str(ret.target) in ('aten.squeeze.dim', 'aten.select.int'):
        ret = _strip_noop(ret.args[0])
    head_w_attr = head_w_val = head_b_attr = None
    if isinstance(ret, Node) and str(ret.target) == 'aten.linear.default' and isinstance(ret.args[1], Node):
        try:
            cand_attr, cand_val = _get_attr(lowered_graph, ret.args[1], unwrap=True)
            if cand_val.ndim == 2 and (head_spec is None or cand_val.shape[0] == head_spec.get('vocab_size', cand_val.shape[0])):
                head_w_attr, head_w_val = cand_attr, cand_val
                if len(ret.args) > 2 and ret.args[2] is not None:
                    head_b_attr = _get_attr(lowered_graph, ret.args[2], unwrap=True)[0]
                ret = _strip_noop(ret.args[0])
        except ValueError:
            pass
    out_node.args = (ret,)

    emb_node = unsq_node = None
    for node in g.nodes:
        if str(node.target) != 'aten.embedding.default' or len(node.args) < 2:
            continue
        ids = _unwrap_1d_batch_view(node.args[1], tok_ph)
        if ids is tok_ph:
            emb_node = node
            break
        if isinstance(ids, Node) and str(ids.target) == 'aten.unsqueeze.default' and ids.args == (tok_ph, 0):
            emb_node, unsq_node = node, ids
            break
    _fail_if(emb_node is None, 'lowered graph has no primary token embedding lookup')
    emb_w_attr, emb_w_val = _get_attr(lowered_graph, emb_node.args[0], unwrap=True)
    _fail_if(emb_w_val.ndim != 2, 'token embedding weight must be 2D')
    embedding_count, hidden_size = int(emb_w_val.shape[0]), int(emb_w_val.shape[1])

    if head_w_val is not None:
        vocab_size = int(head_w_val.shape[0])
        _fail_if(int(head_w_val.shape[1]) != hidden_size, 'output head input width differs from embedding width')
        tie_word_embeddings = head_w_val is emb_w_val
        head_weight_keys = _all_aliases(lowered_graph, head_w_attr, stream_prefix)
        head_bias_keys = _all_aliases(lowered_graph, head_b_attr, stream_prefix) if head_b_attr else []
    elif head_spec is not None:
        vocab_size = int(head_spec['vocab_size'])
        tie_word_embeddings = bool(head_spec.get('tie_word_embeddings', head_spec.get('tied_embeddings', False)))
        head_weight_keys = list(head_spec.get('head_names') or ([head_spec['head']] if head_spec.get('head') else []))
        head_bias_keys = list(head_spec.get('head_bias_names') or [])
    else:
        raise ValueError('SGLang graph emission requires a linear output head or explicit head_spec')
    emb_weight_keys = _all_aliases(lowered_graph, emb_w_attr, stream_prefix)
    with g.inserting_before(emb_node):
        emb_call = g.call_module('_embed', (tok_ph, emb_ph))
    emb_node.replace_all_uses_with(emb_call)
    g.erase_node(emb_node)
    _dce(g)
    return unsq_node, embedding_count, hidden_size, vocab_size, tie_word_embeddings, emb_weight_keys, head_weight_keys, head_bias_keys


def _lower_sglang_submodules(g, lowered_graph, specs, pos_ph, fb_ph, source, stream_prefix):
    rewritten_conv = {}
    for node in list(g.nodes):
        idx = _call_index(node)
        if idx is not None and specs[idx]['kind'] == 'recurrence':
            rewritten_conv[idx] = _rewrite_short_conv(g, lowered_graph, node, specs[idx], fb_ph, stream_prefix)
    _dce(g)

    emitted_kernels, next_layer_id, used_indices = [], 0, set()
    for node in list(g.nodes):
        idx = _call_index(node)
        if idx is None:
            continue
        base_spec = rewritten_conv.get(idx, specs[idx])
        kind = base_spec['kind']
        _fail_if(kind not in ('attention', 'norm', 'mlp', 'dense_mlp', 'short_conv', 'gated_short_conv'),
                 f'SGLang graph emitter has no native kernel mapping for {kind!r}')
        if idx in used_indices:
            new_idx = len(specs)
            specs.append(copy.deepcopy(base_spec))
            node.target, idx = f'kernels_{new_idx}', new_idx
        used_indices.add(idx)
        entry = dict(copy.deepcopy(base_spec), index=idx)
        if kind == 'attention':
            _check_attention_features(base_spec, strict_dense=False)
            entry['layer_id'], next_layer_id = next_layer_id, next_layer_id + 1
            _fail_if(len(node.args) not in (1, 2), f'unexpected attention arguments: {node.args}')
            node.args = (node.args[0], pos_ph if len(node.args) == 1 else node.args[1], fb_ph)
        elif kind in ('short_conv', 'gated_short_conv'):
            entry['layer_id'], next_layer_id = next_layer_id, next_layer_id + 1
        elif kind == 'norm':
            _fail_if(bool(entry.get('affine_width')), 'SGLang norm does not support split affine_width')
        emitted_kernels.append(entry)

    residual_linears, linear_by_key = [], {}
    for node in list(g.nodes):
        if str(node.target) != 'aten.linear.default' or not isinstance(node.args[1], Node):
            continue
        w_attr, w_val = _get_attr(lowered_graph, node.args[1], unwrap=True)
        _fail_if(w_val.ndim != 2, f'residual linear weight must be 2D: {w_attr}')
        b_attr = _get_attr(lowered_graph, node.args[2], unwrap=True)[0] if len(node.args) > 2 and node.args[2] is not None else None
        key = (w_attr, b_attr)
        if key not in linear_by_key:
            linear_by_key[key] = len(residual_linears)
            residual_linears.append(dict(
                in_features=int(w_val.shape[1]), out_features=int(w_val.shape[0]), bias=bool(b_attr),
                weight_keys=_all_aliases(lowered_graph, w_attr, stream_prefix),
                bias_keys=_all_aliases(lowered_graph, b_attr, stream_prefix) if b_attr else []))
        with g.inserting_before(node):
            rep = g.call_module(f'residual_linears.{linear_by_key[key]}', (node.args[0],))
        node.replace_all_uses_with(rep)
        g.erase_node(node)
    _dce(g)

    token_embeddings = []
    for node in list(g.nodes):
        if str(node.target) != 'aten.embedding.default' or len(node.args) < 2:
            continue
        w_attr, w_val = _get_attr(lowered_graph, node.args[0], unwrap=True)
        _fail_if(w_val.ndim != 2, f'secondary embedding must be 2D: {w_attr}')
        tidx = len(token_embeddings)
        token_embeddings.append(dict(
            count=int(w_val.shape[0]), width=int(w_val.shape[1]),
            padding_idx=(node.args[2] if len(node.args) > 2 else None),
            weight_keys=_all_aliases(lowered_graph, w_attr, stream_prefix)))
        with g.inserting_before(node):
            rep = g.call_module(f'token_embeddings.{tidx}', (node.args[1],))
        node.replace_all_uses_with(rep)
        g.erase_node(node)
    _dce(g)

    source_params = {n for n, _ in (source.named_parameters(remove_duplicate=False) if source is not None else lowered_graph.named_parameters(remove_duplicate=False))}
    extra_params, param_by_attr, constants, const_by_attr = [], {}, [], {}
    for node in list(g.nodes):
        if node.op != 'get_attr':
            continue
        target_str = str(node.target)
        val = _resolve_attr(lowered_graph, target_str)
        _fail_if(not isinstance(val, torch.Tensor), f'unsupported non-tensor graph attribute: {target_str}')
        if target_str in source_params or (source is None and isinstance(val, nn.Parameter)):
            if target_str not in param_by_attr:
                param_by_attr[target_str] = len(extra_params)
                extra_params.append(dict(shape=list(val.shape), dtype=str(val.dtype).removeprefix('torch.'),
                                         keys=_all_aliases(lowered_graph, target_str, stream_prefix)))
            node.target = f'extra_params.{param_by_attr[target_str]}'
        else:
            _fail_if(val.numel() > 65536, f'non-checkpoint graph buffer too large to inline: {target_str} ({tuple(val.shape)})')
            if target_str not in const_by_attr:
                const_by_attr[target_str] = len(constants)
                constants.append(dict(value=val.detach().cpu().tolist(), dtype=str(val.dtype).removeprefix('torch.')))
            node.target = f'const_{const_by_attr[target_str]}'
    return emitted_kernels, residual_linears, token_embeddings, extra_params, constants


def _embed_head_weight_bindings(tied, emb_keys, head_keys, head_bias_keys=()):
    bindings = (
        [(tuple(dict.fromkeys([*emb_keys, *head_keys])), 'embed_tokens.weight', None, None, None)] if tied
        else [(tuple(emb_keys), 'embed_tokens.weight', None, None, None),
              (tuple(head_keys), 'lm_head.weight', None, None, None)]
    )
    if head_bias_keys:
        bindings.append((tuple(head_bias_keys), 'lm_head.bias', None, None, None))
    return bindings


def emit_from_lowered(out_dir: str | Path, lowered_graph: Any, kernel_specs: list[dict[str, Any]], *, name: str, head_spec: dict[str, Any] | None = None, source: nn.Module | None = None,
                      config: Any = None, max_length: int | None = None, rope_theta: float | None = None, max_position: int | None = None, title: str | None = None) -> tuple[Path, Path]:
    """Emit a general SglangGraphModel package directly from `lowering.lower(...)` output."""
    _fail_if(not name.isidentifier(), 'architecture name must be a Python identifier')
    g, specs = _clone_fx_graph(lowered_graph), [copy.deepcopy(s) for s in kernel_specs]
    stream_prefix = f'{source._stream_attr}.' if isinstance(source, _OneStream) else 'inner.'

    checkpoint_aliases = {}
    if source is not None:
        from infergen.acceleration.emission import checkpoint_parameter_aliases
        checkpoint_aliases = checkpoint_parameter_aliases(source)
        by_sig, _ = collect_module_aliases(source)
        mod_aliases = {mname: names for names in by_sig.values() if len(names) > 1 for mname in names}
        for it in specs:
            if it.get('source') in mod_aliases:
                it['source_aliases'] = mod_aliases[it['source']]

    pos_ph, tok_ph = _graph_placeholders(type('_G', (), {'graph': g})(), msg='lowered graph requires tokens and positions placeholders')
    tok_ph.target = tok_ph.name = 'input_ids'
    with g.inserting_after(pos_ph):
        fb_ph = g.placeholder('forward_batch')
    with g.inserting_after(fb_ph):
        emb_ph = g.placeholder('input_embeds')

    unsq_node, embedding_count, hidden_size, vocab_size, tie_word_embeddings, emb_weight_keys, head_weight_keys, head_bias_keys = (
        _extract_sglang_io_and_head(g, lowered_graph, tok_ph, emb_ph, head_spec, stream_prefix)
    )
    emitted_kernels, residual_linears, token_embeddings, extra_params, constants = (
        _lower_sglang_submodules(g, lowered_graph, specs, pos_ph, fb_ph, source, stream_prefix)
    )
    normalize_fx_device_and_dtype(g, tok_ph)

    kernel_kinds = {k['index']: k['kind'] for k in emitted_kernels}
    _cleanup_graph(g, kernel_kinds)
    _guard_fused_norm_aliasing(g, kernel_kinds)
    keep_batch_dim = (unsq_node is not None) and not _can_strip_batch_dim(g, unsq_node, extra_params)
    g.lint()
    g.set_codegen(CodeGen())
    graph_code = g.python_code('self').src.replace('def forward(', 'def _run_graph(', 1)

    weight_bindings = _embed_head_weight_bindings(tie_word_embeddings, emb_weight_keys, head_weight_keys, head_bias_keys)
    for i, te in enumerate(token_embeddings):
        weight_bindings.append((tuple(te['weight_keys']), f'token_embeddings.{i}.weight', None, None, None))
    for i, lin in enumerate(residual_linears):
        weight_bindings.append((tuple(lin['weight_keys']), f'residual_linears.{i}.weight', None, None, None))
        if lin['bias_keys']:
            weight_bindings.append((tuple(lin['bias_keys']), f'residual_linears.{i}.bias', None, None, None))
    for i, ep in enumerate(extra_params):
        weight_bindings.append((tuple(ep['keys']), f'extra_params.{i}', None, None, None))
    for kspec in emitted_kernels:
        weight_bindings.extend(_kernel_weight_bindings(kspec, stream_prefix))

    attn_kernels = [k for k in emitted_kernels if k['kind'] == 'attention']
    conv_kernels = [k for k in emitted_kernels if k['kind'] in ('short_conv', 'gated_short_conv')]
    norm_kernels = [k for k in emitted_kernels if k['kind'] == 'norm']
    cfg_theta, cfg_scaling = _rope_config(config, default_theta=10000.0) if config is not None else (None, None)
    eff_theta = (rope_theta if rope_theta is not None
                 else (cfg_theta if cfg_theta is not None else (attn_kernels[0].get('rope_theta', 10000.0) if attn_kernels else 10000.0)))
    eff_max_pos = (max_position if max_position is not None
                   else (getattr(config, 'max_position_embeddings', None) if config is not None else None)
                   or (attn_kernels[0].get('max_position') if attn_kernels else None) or max_length or 16384)
    eff_eps = float(norm_kernels[0]['eps'] if norm_kernels else (getattr(config, 'rms_norm_eps', 1e-6) if config is not None else 1e-6))

    spec = dict(
        hidden_size=hidden_size, vocab_size=vocab_size, embedding_count=embedding_count,
        tie_word_embeddings=tie_word_embeddings, head_bias=bool(head_bias_keys),
        rms_norm_eps=eff_eps, rope_theta=float(eff_theta), rope_scaling=cfg_scaling,
        max_position_embeddings=int(eff_max_pos),
        num_layers=len(attn_kernels) + len(conv_kernels),
        num_attention_layers=len(attn_kernels), num_conv_layers=len(conv_kernels),
        keep_batch_dim=keep_batch_dim, kernels=emitted_kernels,
        token_embeddings=token_embeddings, residual_linears=residual_linears,
        extra_params=extra_params, constants=constants,
        weight_bindings=weight_bindings, checkpoint_parameter_aliases=checkpoint_aliases,
    )
    return _emit_sglang_graph_package(out_dir, name=name, spec=spec, graph_code=graph_code,
                                      title=(title or f'Derived lowered-FX SGLang module for {name}'))

def emit_graph(out_dir: str | Path, model: nn.Module, example: torch.Tensor, *, name: str, max_length: int = 256,
               rope_theta: float | None = None, max_position: int | None = None, title: str | None = None, fuse_residual_norm: bool = True) -> tuple[Path, Path]:
    """Lower an arbitrary PyTorch/HF causal LM via `lowering.lower` and emit a SglangGraphModel package."""
    from infergen.acceleration.lowering import lower
    _fail_if(not name.isidentifier(), 'architecture name must be a Python identifier')
    config = getattr(model, 'config', None)
    if config is not None:
        cfg_theta, _ = _rope_config(config, default_theta=10000.0)
        rope_theta = cfg_theta if rope_theta is None else rope_theta
        max_position = (getattr(config, 'max_position_embeddings', None) or max_length) if max_position is None else max_position
    else:
        rope_theta = 10000.0 if rope_theta is None else rope_theta
        max_position = max_length if max_position is None else max_position
    stream = _OneStream(model.eval()).eval() if (hasattr(model, 'config') and not isinstance(model, _OneStream)) else model.eval()
    specs, graph = lower(stream, example, max_length=max_length, rope_theta=rope_theta, max_position=max_position,
                         fuse_residual_norm=fuse_residual_norm, detect_rope_fp16=False)
    return emit_from_lowered(out_dir, graph, specs, name=name, source=stream, config=config,
                             max_length=max_length, rope_theta=rope_theta, max_position=max_position, title=title)

def emit_hybrid_short_conv(out_dir, model, example, *, name, max_length=256,
                           rope_theta=None, max_position=None, title=None, fuse_residual_norm=True):
    """Backward-compatible entry point routed through the general lowered-FX SGLang graph emitter."""
    return emit_graph(out_dir, model, example, name=name, max_length=max_length, rope_theta=rope_theta,
                      max_position=max_position, title=(title or f'Derived hybrid lowered-FX SGLang module for {name}'),
                      fuse_residual_norm=fuse_residual_norm)

def emit(out_dir: str | Path, *, name: str, spec: dict, title: str | None = None, fuse_residual_norm: bool = True) -> tuple[Path, Path]:
    """Emit a SglangGraphModel package from a certified dense spec dict."""
    template = spec.get('dense_template')
    _fail_if(not template, 'SGLang emission requires complete dense-template graph certification')
    _fail_if(any(spec.get(k) != v for k, v in template.items() if k != 'prefix'),
             'SGLang spec contradicts the certified dense-template graph')
    numbers_map = dict(spec)
    if 'attention_features' in numbers_map:
        features = numbers_map['attention_features']
        _fail_if(len(features) != numbers_map['num_layers'], 'attention_features must contain one entry per layer')
        for entry in features: _check_attention_features(entry, template, strict_dense=True)
    for key in _DENSE_REQUIRED_KEYS:
        _fail_if(key not in numbers_map, f'the spec has no {key!r}')

    num_layers, hidden, inter = int(numbers_map['num_layers']), int(numbers_map['hidden_size']), int(numbers_map['intermediate_size'])
    eps, vocab, tied = float(numbers_map['rms_norm_eps']), int(numbers_map['vocab_size']), bool(numbers_map['tie_word_embeddings'])
    attn_list = numbers_map.get('attention_features') or [{} for _ in range(num_layers)]
    default_biases = ['q_proj', 'k_proj', 'v_proj', 'o_proj'] if numbers_map['attention_bias'] else []
    prefix = template.get('prefix', 'model.').removeprefix('inner.')

    emitted_kernels = []
    lines = ['def _run_graph(self, input_ids, positions, forward_batch, input_embeds):',
             '    h = self._embed(input_ids, input_embeds)']
    if fuse_residual_norm: lines.append('    r = None')
    for i in range(num_layers):
        feat, base_idx = attn_list[i], 4 * i
        layer_prefix = f'{prefix}layers.{i}'
        attn_src = feat.get('source', f'{layer_prefix}.self_attn').removeprefix('inner.')
        if attn_src.startswith('model.model.'): attn_src = attn_src.removeprefix('model.')
        emitted_kernels += [
            dict(index=base_idx, kind='norm', source=f'{layer_prefix}.input_layernorm', width=hidden, eps=eps, affine=True),
            dict(index=base_idx + 1, kind='attention', layer_id=i, source=attn_src,
                 source_aliases=[f'{layer_prefix}.self_attn'], width=hidden, output_width=hidden,
                 heads=int(feat.get('heads', numbers_map['query_heads'])),
                 kv_heads=int(feat.get('kv_heads', numbers_map['kv_heads'])),
                 head_dim=int(feat.get('head_dim', numbers_map['head_width'])),
                 qk_norm=bool(numbers_map['qk_norm']), eps=float(feat['eps'] if feat.get('eps') is not None else eps),
                 biases=list(feat['biases'] if feat.get('biases') is not None else default_biases),
                 scale=float(feat.get('scale') or (numbers_map['head_width'] ** -0.5)),
                 rope_neox=bool(numbers_map['rope_neox']),
                 rope_theta=float(feat.get('rope_theta') or numbers_map['rope_theta']),
                 rope_parameters=feat.get('rope_parameters', {}),
                 max_position=int(feat.get('max_position') or numbers_map['max_position_embeddings']),
                 sliding_window=feat.get('sliding_window'), logits_soft_cap=feat.get('logits_soft_cap'),
                 projection_paths=feat.get('projection_paths', {}),
                 norm_names=tuple(feat.get('norm_names', ('q_norm', 'k_norm')))),
            dict(index=base_idx + 2, kind='norm', source=f'{layer_prefix}.post_attention_layernorm', width=hidden, eps=eps, affine=True),
            dict(index=base_idx + 3, kind='mlp', source=f'{layer_prefix}.mlp',
                 width=hidden, intermediate=inter, hidden_act=numbers_map['hidden_act'], biases=[]),
        ]
        if fuse_residual_norm:
            lines.append(f'    r, h = h, self.kernels_{base_idx}(h)' if i == 0 else f'    h, r = self.kernels_{base_idx}(h, r)')
            lines.append(f'    h = self.kernels_{base_idx + 1}(h, positions, forward_batch)')
            lines.append(f'    h, r = self.kernels_{base_idx + 2}(h, r)')
            lines.append(f'    h = self.kernels_{base_idx + 3}(h)')
        else:
            lines.append(f'    h = h + self.kernels_{base_idx + 1}(self.kernels_{base_idx}(h), positions, forward_batch)')
            lines.append(f'    h = h + self.kernels_{base_idx + 3}(self.kernels_{base_idx + 2}(h))')
    final_idx = 4 * num_layers
    emitted_kernels.append(dict(index=final_idx, kind='norm', source=f'{prefix}norm', width=hidden, eps=eps, affine=True))
    lines.append(f'    return self.kernels_{final_idx}(h, r)[0]' if fuse_residual_norm else f'    return self.kernels_{final_idx}(h)')

    weight_bindings = _embed_head_weight_bindings(tied, (f'{prefix}embed_tokens.weight',), ('lm_head.weight',))
    for kspec in emitted_kernels:
        weight_bindings.extend(_kernel_weight_bindings(kspec))

    graph_spec = dict(
        hidden_size=hidden, vocab_size=vocab, embedding_count=vocab, tie_word_embeddings=tied, head_bias=False,
        rms_norm_eps=eps, rope_theta=float(numbers_map['rope_theta']), rope_scaling=numbers_map.get('rope_scaling'),
        max_position_embeddings=int(numbers_map['max_position_embeddings']),
        num_layers=num_layers, num_attention_layers=num_layers, num_conv_layers=0,
        keep_batch_dim=False, kernels=emitted_kernels, token_embeddings=[], residual_linears=[],
        extra_params=[], constants=[], weight_bindings=weight_bindings, checkpoint_parameter_aliases={},
    )
    return _emit_sglang_graph_package(out_dir, name=name, spec=graph_spec, graph_code='\n'.join(lines),
                                      title=(title or f'Registration module for {name}'))

