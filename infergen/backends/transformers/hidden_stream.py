"""Hidden-stream recurrence, attention, causal windows, and stateful forward."""
from functools import wraps
from inspect import signature

import torch
from torch import nn
from torch.fx import Node
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache, StaticCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from infergen.backends._token_stream import (
    _check,
    _find_placeholder,
    _replace_with_module,
    _static_cache_max_len,
)

def _hidden_stream(result):
    while isinstance(result, (tuple, list)) and result and not hasattr(result, "last_hidden_state"):
        result = result[0]
    return getattr(result, "last_hidden_state", None)

class _HiddenStream(nn.Module):
    def __init__(self, model, *, explicit_mask=False):
        super().__init__()
        self.inner, self.explicit_mask = model, explicit_mask
        embedding = model.get_input_embeddings()

        def find_candidates(predicate):
            found = []
            for path, module in model.named_modules():
                if (path and not any(path.startswith(p + ".") for p in found)
                        and any(child is embedding for child in module.modules()) and predicate(module)):
                    found.append(path)
            return found

        def probe(module):
            try:
                with torch.no_grad():
                    return isinstance(_hidden_stream(
                        module(torch.zeros(8, dtype=torch.long), use_cache=False, return_dict=True)
                    ), torch.Tensor)
            except Exception:
                return False

        candidates = find_candidates(lambda m: "input_ids" in signature(m.forward).parameters) or find_candidates(probe)
        if len(candidates) != 1:
            raise ValueError(f"expected one token-input backbone, found {candidates}")
        self._trunk_path = candidates[0]
        self._emit_logits = self._head_token_stream = False
        self._can_emit_logits = (
            not explicit_mask and "use_cache" in signature(model.forward).parameters
        )

    def forward(self, tokens):
        if self._emit_logits:
            hidden_box = []
            trunk = self.inner.get_submodule(self._trunk_path)
            handle = trunk.register_forward_hook(lambda m, a, out: hidden_box.append(_hidden_stream(out)))
            try:
                output = self.inner(tokens.unsqueeze(0), use_cache=False)
            finally:
                handle.remove()
            _check(len(hidden_box) != 1 or hidden_box[0] is None, "output head requires one base-model output")
            return hidden_box[0].squeeze(0), hidden_box[0], output.logits
        options = {"use_cache": False, "return_dict": True}
        if self.explicit_mask:
            mask = torch.ones(1, 1, tokens.shape[0], tokens.shape[0], dtype=torch.bool).tril()
            if getattr(self.inner.config, "_attn_implementation", None) == "eager":
                dtype = self.inner.get_input_embeddings().weight.dtype
                mask = torch.where(mask, 0.0, torch.finfo(dtype).min).to(dtype)
            options["attention_mask"] = mask
        stream = _hidden_stream(self.inner.get_submodule(self._trunk_path)(tokens.unsqueeze(0), **options))
        _check(stream is None, "backbone return has no last_hidden_state")
        return stream.squeeze(0)

class _ScopedCache:
    def __init__(self, cache, slots, scope):
        self._cache, self._slots, self._scope = cache, slots, scope

    def _slot(self, layer_idx):
        return self._slots.setdefault((self._scope, layer_idx), len(self._slots))

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        return self._cache.update(key_states, value_states, self._slot(layer_idx), *args, **kwargs)

    def get_seq_length(self, layer_idx=0):
        return self._cache.get_seq_length(self._slot(layer_idx))

    def get_usable_length(self, new_seq_length, layer_idx=0):
        return self._cache.get_usable_length(new_seq_length, self._slot(layer_idx))

    def __getattr__(self, name):
        return getattr(self._cache, name)

class _StaticCacheView:
    def __init__(self, cache, positions):
        self._cache, self._positions = cache, positions

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **extra):
        merged = {**(extra.get("kwargs") or {}), **(cache_kwargs or {}), "cache_position": self._positions}
        return self._cache.update(key_states, value_states, layer_idx, merged)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_cache"), name)

class _Recurrence(nn.Module):
    """Stateful execution of a certified scan region with cached decode."""

    def __init__(self, body, count, convolution=None):
        super().__init__()
        self.body, self.count = body, count
        self.convolution = dict(convolution) if convolution is not None else None
        self._active_store = self._input_mask = None
        body_code = getattr(body, 'code', None)
        if isinstance(body_code, str):
            from infergen.acceleration.recurrence import _affine_reduction
            self._affine_mode = _affine_reduction(body_code)
        else:
            self._affine_mode = None

    @staticmethod
    def _batch_size(streams, initial):
        if streams[0].ndim == 3:
            return int(streams[0].shape[1])
        return int(initial[0].shape[0]) if initial and initial[0].ndim >= 3 else 1

    def _initial_state(self, initial, batch):
        return tuple(v.clone() if v.shape[0] == batch else v.expand(batch, *v.shape[1:]).clone() for v in initial)

    def _step(self, state, streams, extra):
        affine_mode = getattr(self, '_affine_mode', None)
        if affine_mode:
            from infergen.acceleration.recurrence import _check_finite_output
            from infergen.kernels.affine_scan import try_affine_scan
            if (fast := try_affine_scan(affine_mode, state, streams, extra)) is not None:
                out, new_state = fast
                _check_finite_output(out)
                return new_state, out
        rows = []
        for index in range(streams[0].shape[0]):
            result = self.body(*state, *(v[index] for v in streams), *extra)
            state = tuple(result[:self.count])
            rows.append(result[self.count])
        return state, torch.stack(rows)

    def _step_convolution(self, state, streams, extra):
        conv, stream = self.convolution, streams[0]
        unbatched = stream.ndim == 2
        x = stream.transpose(0, 1).unsqueeze(0) if unbatched else stream.movedim(0, -1)
        if self._input_mask is not None and not unbatched and self._input_mask.shape == (x.shape[0], x.shape[2]):
            x = x * self._input_mask.to(dtype=x.dtype).unsqueeze(1)
        carry, weight, bias = state[0], extra[0], (extra[1] if len(extra) > 1 else None)
        window = torch.cat((carry, x), dim=-1)
        new_carry = window[..., -carry.shape[-1]:].contiguous()
        if x.shape[-1] == 1 and conv["groups"] == conv["channels"] and conv["dilation"] == 1:
            out = (window * weight.squeeze(1)).sum(dim=-1)
            if bias is not None:
                out = out + bias
            out = out if unbatched else out.unsqueeze(0)
        else:
            out = F.conv1d(window, weight, bias, stride=1, padding=0, dilation=conv["dilation"], groups=conv["groups"])
            out = out.squeeze(0).transpose(0, 1) if unbatched else out.movedim(-1, 0)
        return (new_carry,), out

    def forward(self, positions, initial, streams, extra):
        store = self._active_store
        key = id(self)
        prev = store.get(key) if store is not None else None
        state = self._initial_state(initial, self._batch_size(streams, initial)) if prev is None else prev
        step = self._step_convolution if (self.convolution is not None and len(streams) == 1 and self.count == 1) else self._step
        state, output = step(state, streams, extra)
        if store is not None:
            store[key] = tuple(t.detach() for t in state)
        return (*state, output)

class _CausalWindow(nn.Module):
    def __init__(self, slot, left):
        super().__init__()
        self.slot, self.left = slot, left

    def forward(self, values, context):
        cache = context[2]
        if cache is None:
            return F.pad(values, (self.left, 0))
        count = values.shape[-1] + self.left
        history = cache.update_conv_state(values, self.slot, conv_kernel_size=self.left + 1)
        return F.pad(history, (count - history.shape[-1], 0)) if history.shape[-1] < count else history[..., -count:]

class _WindowConvolution(nn.Module):
    def __init__(self, convolution):
        super().__init__()
        self.weight, self.groups = convolution.weight, convolution.groups

    def forward(self, history):
        return F.conv1d(history, self.weight, groups=self.groups)

def _restore_window_convolution(graph, window, owner, source_path, index):
    convs = [(n, c) for n, c in owner.named_children() if type(c) is nn.Conv1d]
    if len(convs) != 1 or convs[0][1].bias is not None:
        return False
    conv_name, conv = convs[0]
    weight_path, terms = f"{source_path}.{conv_name}.weight", set()
    for sliced in window.users:
        if len(sliced.users) != 1:
            return False
        mul = next(iter(sliced.users))
        if str(mul.target) != "aten.mul.Tensor" or len(mul.args) != 2:
            return False
        weight = next(arg for arg in mul.args if arg is not sliced)
        if not isinstance(weight, Node) or str(weight.target) != "aten.view.default" or list(weight.args[1]) != [1, conv.in_channels, 1]:
            return False
        tap, offset = weight.args[0], sliced.args[2]
        unsq = tap.args[0] if str(tap.target) == "aten.slice.Tensor" and tuple(tap.args[1:]) in ((2, offset, offset + 1), (2, offset, offset + 1, 1)) else None
        sq = unsq.args[0] if unsq is not None and str(unsq.target) == "aten.unsqueeze.default" and unsq.args[1:] == (1,) else None
        if sq is None or str(sq.target) != "aten.squeeze.dim" or sq.args[1:] != (1,) or sq.args[0].op != "get_attr" or sq.args[0].target != weight_path:
            return False
        terms.add(mul)
    if len(terms) != conv.kernel_size[0]:
        return False
    sums = {term: {term} for term in terms}
    for node in graph.graph.nodes:
        if str(node.target) == "aten.add.Tensor" and len(node.args) == 2 and not node.kwargs:
            left, right = node.args
            if isinstance(left, Node) and isinstance(right, Node) and left in sums and right in sums and not sums[left] & sums[right]:
                sums[node] = sums[left] | sums[right]
    complete = [node for node, leaves in sums.items() if leaves == terms]
    if len(complete) != 1:
        return False
    _replace_with_module(graph, complete[0], f"_infergen_window_convolution_{index}", _WindowConvolution(conv), (window,))
    return True

def _bind_causal_windows(graph, source, model):
    time_sym = str(next(n for n in graph.graph.nodes if n.op == "placeholder").meta["val"].shape[0])
    pads = []
    for node in graph.graph.nodes:
        if str(node.target) != "aten.pad.default":
            continue
        values, padding, *options = node.args
        value = values.meta.get("val")
        if not isinstance(value, torch.Tensor) or value.ndim != 3 or str(value.shape[-1]) != time_sym:
            continue
        mode = options[0] if options else node.kwargs.get("mode", "constant")
        fill = options[1] if len(options) > 1 else node.kwargs.get("value", 0)
        _check(len(padding) != 2 or not isinstance(padding[0], int) or padding[0] <= 0 or padding[1] != 0
               or mode != "constant" or fill not in (0, None), "temporal padding requires fixed zero-left causal windows")
        left, offsets = padding[0], []
        for user in node.users:
            _check(str(user.target) != "aten.slice.Tensor" or len(user.args) < 4 or user.args[1] != 2
                   or not isinstance(user.args[2], int) or (len(user.args) > 4 and user.args[4] != 1)
                   or str(user.meta["val"].shape[-1]) != time_sym,
                   "temporal padding has a consumer outside fixed causal windows")
            offsets.append(user.args[2])
        _check(sorted(offsets) != list(range(left + 1)), "temporal padding does not expose exactly one complete causal window")
        owners = []
        for path, _ in node.meta.get("nn_module_stack", {}).values():
            mod = source.get_submodule(path)
            slot, convs = getattr(mod, "layer_idx", None), [c for c in mod.children() if type(c) is nn.Conv1d]
            if (isinstance(slot, int) and len(convs) == 1
                    and convs[0].in_channels == convs[0].out_channels == convs[0].groups == value.shape[1]
                    and convs[0].kernel_size == (left + 1,) and convs[0].stride == convs[0].dilation == (1,)):
                owners.append((path, slot))
        _check(len(owners) != 1, "causal window has no unique convolution cache owner")
        pads.append((node, left, *owners[0]))
    if not pads:
        return []
    slots = [slot for _, _, _, slot in pads]
    _check(len(set(slots)) != len(slots), "each causal window invocation needs its own convolution cache slot")
    cache = DynamicCache(config=model.config)
    _check(any(s < 0 or s >= len(cache.layers) or not callable(getattr(cache.layers[s], "update_conv_state", None))
               or getattr(cache.layers[s], "number_of_states", None) != 1 for s in slots),
           "model configuration does not provide the captured convolution cache slot")
    context = _find_placeholder(graph, "context") or _find_placeholder(graph, "positions")
    descriptions = []
    for index, (node, left, path, slot) in enumerate(pads):
        replacement = _replace_with_module(
            graph, node, f"_infergen_causal_window_{index}", _CausalWindow(slot, left), (node.args[0], context), erase=True)
        restored = _restore_window_convolution(graph, replacement, source.get_submodule(path), path, index)
        descriptions.append(dict(source=path, slot=slot, history_rows=left, source_convolution_restored=restored))
    graph.graph.eliminate_dead_code()
    return descriptions

class _Attention(nn.Module):
    def __init__(self, attention, *, cache_slots=None, scope=None,
                 alibi_slopes=None, mask_inverted=False, sliding_window=None, outputs=None):
        super().__init__()
        self.attention = attention
        params = signature(attention.forward).parameters
        self.cache_name = next((n for n in ("past_key_value", "past_key_values", "layer_past", "cache") if n in params), "past_key_values")
        self.position_ids = "position_ids" in params and "position_embeddings" not in params
        self.cache_slots, self.scope, self.mask_inverted = cache_slots, scope, mask_inverted
        self.position_bias = "position_bias" in params and alibi_slopes is not None
        self.shared_kv_states = "shared_kv_states" in params
        self.outputs = outputs
        self.mask_key = "sliding_attention" if sliding_window else "full_attention"
        self.rotary_type = getattr(attention, "rope_layer_type", getattr(attention, "layer_type", None))
        if self.position_bias:
            self.register_buffer("alibi_slopes", torch.tensor(alibi_slopes, dtype=torch.float32), persistent=False)

    def forward(self, hidden_states, context, *_shared_kv):
        embeddings, mask, cache = context[:3]
        if isinstance(mask, dict):
            mask = mask[self.mask_key]
        kwargs = dict(attention_mask=mask)
        if self.mask_inverted and mask is not None:
            kwargs["attention_mask"] = ~mask if mask.dtype == torch.bool else mask.to(torch.bool)
        if self.position_bias:
            previous = 0 if cache is None else cache.get_seq_length(self.attention.layer_idx)
            length = _static_cache_max_len(cache) if isinstance(cache, _StaticCacheView) else previous + hidden_states.shape[1]
            kwargs["position_bias"] = self.alibi_slopes[:, None, None] * torch.arange(1 - length, 1, device=hidden_states.device)
        elif self.position_ids:
            kwargs["position_ids"] = context[3]
        else:
            kwargs["position_embeddings"] = embeddings[self.rotary_type] if isinstance(embeddings, dict) else embeddings
        if cache is not None:
            kwargs[self.cache_name] = cache if self.cache_slots is None else _ScopedCache(cache, self.cache_slots, self.scope)
        if self.shared_kv_states:
            kwargs["shared_kv_states"] = context[4] if len(context) > 4 and context[4] is not None else {}
        out = self.attention(hidden_states=hidden_states, **kwargs)[0]
        if self.outputs is None:
            return out
        return tuple(out if name == "output" else None for name in self.outputs)

def _cache_capacity(cache):
    return next((len(s) for n in ("key_cache", "layers") if isinstance(s := getattr(cache, n, None), list) and s), None)

def split_skip_cross(cache_length, token_count, enabled):
    return bool(enabled) and int(cache_length) == 0 and int(token_count) > 1

def _adapt_mask_factory(factory, *, force=False):
    params = signature(factory).parameters
    embeds_kw = "inputs_embeds" if "inputs_embeds" in params else "input_embeds"
    cache_kw = "cache" if "cache" in params else "past_key_values"
    accepts_cp = "cache_position" in params
    if not force and embeds_kw == "input_embeds" and accepts_cp and cache_kw == "past_key_values":
        return factory, embeds_kw, accepts_cp
    def adapted(*, config, input_embeds, attention_mask, cache_position, past_key_values, position_ids):
        opts = {embeds_kw: input_embeds, "config": config, "attention_mask": attention_mask,
                cache_kw: past_key_values, "position_ids": position_ids}
        if accepts_cp:
            opts["cache_position"] = cache_position
        return factory(**opts)
    return adapted, embeds_kw, accepts_cp

def _pad_rows(tensor, padding):
    _check(tensor.ndim not in (2, 3), "token-axis padding needs a 2-D or 3-D mixer input")
    return F.pad(tensor, (0, 0, 0, padding) if tensor.ndim == 2 else (0, 0, 0, padding, 0, 0))

class _Retention(nn.Module):
    def __init__(self, mixer, *, slot, chunk_size=None):
        super().__init__()
        self.mixer, self.slot, self.chunk_size = mixer, slot, chunk_size

    def forward(self, hidden_states, context, cos, sin, index_mask=None):
        cache = context[2]
        state = cache.setdefault(self.slot) if callable(getattr(cache, "setdefault", None)) else None
        _check(not isinstance(state, dict), "retention needs the model cache's per-layer state dict (`setdefault`)")
        count = hidden_states.shape[1]
        prefill = count != 1 or cache.get_seq_length() == 0
        x, cosine, sine, padding = hidden_states, cos, sin, 0
        if prefill:
            padding = (-count) % self.chunk_size if self.chunk_size else 0
            if padding:
                x, cosine, sine = _pad_rows(x, padding), _pad_rows(cosine, padding), _pad_rows(sine, padding)
            state["index_mask"] = torch.arange(x.shape[1], device=x.device) >= count if index_mask is None else index_mask
        output = self.mixer(x, (cosine, sine), incremental_state=state, is_prefilling=prefill)
        return output[:, :count] if padding else output

class _SharedHistory(nn.Module):
    def forward(self, key, value, context):
        cache = context[2]
        _check(not (callable(getattr(cache, "append", None)) and callable(getattr(cache, "view", None))),
               "shared cross attention needs the model cache's one shared pair (`append`/`view`)")
        start = cache.get_seq_length()
        cache.append(key, value, start)
        return cache.view(start + key.shape[1])

class _CrossAttention(nn.Module):
    def __init__(self, mixer):
        super().__init__()
        self.mixer = mixer

    def forward(self, hidden_states, context, key, value, cos, sin):
        return self.mixer(hidden_states, key, value, (cos, sin))

def _prepare_recurrences(cache, recurrences, scopes, prefix, count, batch_size, attention_mask, use_cache):
    if not recurrences:
        return prefix, None
    rec_store = None
    if use_cache and cache is not None:
        rec_store = getattr(cache, "_infergen_rec_state", None)
        if rec_store is None:
            rec_store = {}
            cache._infergen_rec_state = rec_store
        rec_pos = getattr(cache, "_infergen_rec_seq_len", 0)
        if scopes > 0:
            if prefix == 0:
                rec_store.clear()
                cache._infergen_rec_seq_len = 0
            else:
                _check(rec_pos != prefix, "recurrence cache position diverged from attention cache")
        else:
            prefix = rec_pos
    has_padding = attention_mask is not None and bool(attention_mask.numel()) and not bool(attention_mask.bool().all())
    conv_mask = None
    if has_padding:
        _check(any(m.convolution is None for m in recurrences),
               "Transformers backend non-convolution recurrence requires unpadded attention_mask")
        _check(attention_mask.ndim != 2 or attention_mask.shape != (batch_size, prefix + count),
               "Transformers backend convolution recurrence requires 2-D attention_mask covering prefix + count")
        conv_mask = attention_mask[:, -count:]
    for module in recurrences:
        module._active_store = rec_store
        module._input_mask = conv_mask
    return prefix, rec_store


def _validate_forward_inputs(
    self, input_ids, attention_mask, use_cache, inputs_embeds, use_weighted_exit, exit_at_step, exit_threshold, kwargs,
):
    _check(inputs_embeds is not None or input_ids is None or input_ids.ndim != 2, "Transformers backend requires batched token IDs")
    _check(kwargs.get("labels") is not None or any(kwargs.get(k) for k in ("output_attentions", "output_hidden_states")),
           "Transformers backend supports inference logits and KV state only")
    _check(use_weighted_exit or exit_threshold is not None,
           "Transformers backend certifies the explicit final-round exit only; weighted or threshold exits need every round's logits")
    _check(getattr(self, "_infergen_explicit_exit", False) and exit_at_step is None,
           "a multi-round plan requires the explicitly certified final exit_at_step")
    if exit_at_step is not None and exit_at_step != self._infergen_final_exit:
        raise ValueError(f"Transformers backend certifies exit_at_step={self._infergen_final_exit} only, not {exit_at_step}")
    _check(kwargs.get("return_dict") is False, "Transformers backend requires return_dict=True")
    _check(any(kwargs.get(n) is not None for n in ("start_pos", "is_prefilling")),
           "Transformers backend derives the request position and the prefill form from the cache")
    prepared_mask = isinstance(attention_mask, dict)
    windows = getattr(self, "_infergen_causal_windows", ())
    _check(bool(windows) and (prepared_mask or (attention_mask is not None and not bool(attention_mask.bool().all()))),
           "causal convolution plans require an unpadded input batch")
    prepared_masks = attention_mask if prepared_mask else None
    if prepared_mask:
        required = set(getattr(self, "_infergen_mask_factories", None) or {"full_attention"})
        if not required <= set(attention_mask) or set(attention_mask) - {"full_attention", "sliding_attention"}:
            raise ValueError(f"the certified plan requires masks for {sorted(required)}")
        attention_mask = attention_mask.get("full_attention", next(iter(attention_mask.values())))
    stateful = getattr(self, "_infergen_stateful", False)
    if stateful:
        _check(not use_cache, "Transformers backend certifies stateful mixers through the model-owned cache only")
        _check(attention_mask is not None and bool(attention_mask.numel()) and not bool(attention_mask.bool().all()),
               "the certified retention/shared-history plan requires an all-visible input mask; supplied causal/padding masks are not supported")
        attention_mask = None
    return attention_mask, prepared_mask, prepared_masks, windows, stateful


def _resolve_forward_cache(self, input_ids, past_key_values, use_cache, stateful, windows):
    _check(past_key_values is not None and not isinstance(past_key_values, (DynamicCache, StaticCache))
           and not callable(getattr(past_key_values, "get_seq_length", None)),
           "Transformers backend requires DynamicCache, StaticCache or a model-owned cache")
    cache = past_key_values
    if stateful and isinstance(cache, (DynamicCache, StaticCache)):
        _check(bool(cache.get_seq_length()), "stateful mixers cannot adopt a populated foreign cache")
        cache = None
    scopes = len(getattr(self, "_infergen_attention_invocations", ()))
    if cache is not None and scopes:
        capacity = _cache_capacity(cache)
        if capacity is not None and capacity < scopes and getattr(cache, "layer_class_to_replicate", None) is None:
            _check(bool(cache.get_seq_length()), "cache holds history but cannot store one slot per certified attention invocation")
            _check(not isinstance(cache, DynamicCache), "cache capacity cannot store one slot per certified attention invocation")
            cache = DynamicCache()
    if use_cache and cache is None:
        if (factory := getattr(self, "_infergen_cache_factory", None)) is not None:
            params = signature(factory).parameters
            factory_kwargs = {
                k: v for k, v in (("device", input_ids.device), ("dtype", next(self.parameters()).dtype))
                if k in params
            }
            cache = factory(input_ids.shape[0], **factory_kwargs)
        else:
            cache = DynamicCache() if scopes > getattr(self.config, "num_hidden_layers", 0) else DynamicCache(config=self.config)
    _check(bool(windows) and cache is not None and (
        not callable(getattr(cache, "update_conv_state", None))
        or any(item["slot"] >= len(cache.layers) or not callable(getattr(cache.layers[item["slot"]], "update_conv_state", None)) for item in windows)
    ), "causal convolution plans require the model's convolution cache layers")
    return cache, scopes


def _maybe_run_skip_cross_prefill(self, input_ids, position_ids, cache, prefix, count, logits_to_keep, stateful, external_positions, kwargs):
    skip_req = kwargs.get("skip_cross_prefill", kwargs.get("skip_cross_decoder"))
    skip_enabled = getattr(self, "_infergen_skip_cross_prefill", False) if skip_req is None else bool(skip_req)
    if stateful and cache is not None and split_skip_cross(prefix, count, skip_enabled):
        if logits_to_keep != 1:
            if skip_req:
                raise ValueError("skip_cross_prefill requires logits_to_keep=1 so prefill logits are not truncated")
            skip_enabled = False
    if stateful and cache is not None and split_skip_cross(prefix, count, skip_enabled):
        graph = getattr(self, "_infergen_prefix_graph", None)
        _check(graph is None, "skip_cross prefill needs install(skip_cross_prefill=True) on a stateful plan")
        head = input_ids[:, :-1]
        if position_ids is not None:
            head_pos = torch.arange(0, head.shape[1], device=head.device).unsqueeze(0).expand(head.shape[0], -1)
            _check(not torch.equal(position_ids[:, :-1], head_pos),
                   "skip_cross_prefill requires contiguous zero-based position_ids")
            position_ids = position_ids[:, -1:]
        head_positions = torch.arange(0, head.shape[1], device=head.device) if external_positions else None
        graph(head, head_positions, (None, None, cache, None, {}))
        return input_ids[:, -1:], position_ids, cache.get_seq_length(), 1
    return input_ids, position_ids, prefix, count


def _build_forward_mask(
    self, input_ids, attention_mask, prepared_mask, prepared_masks, positions, position_ids,
    cache, static, prefix, count, key_length, external_positions,
):
    factory = getattr(self, "_infergen_mask_factory", None)
    factories = getattr(self, "_infergen_mask_factories", None)
    if factories or factory is not None:
        metadata = self.get_input_embeddings().weight[:1].unsqueeze(0).expand(input_ids.shape[0], count, -1)
        call_mask = lambda fn, am: fn(
            config=self.config, input_embeds=metadata, attention_mask=am,
            cache_position=positions, past_key_values=cache, position_ids=position_ids,
        )
        if factories:
            return {k: call_mask(fn, prepared_masks[k] if prepared_masks is not None else attention_mask) for k, fn in factories.items()}
        mask = call_mask(factory, attention_mask)
        if mask is None and self._infergen_dynamic_key_bias:
            mask = (torch.arange(key_length, device=input_ids.device)[None, :]
                    <= torch.arange(prefix, prefix + count, device=input_ids.device)[:, None])[None, None]
        return mask
    if external_positions and ((static and not prepared_mask) or (count > 1 and prefix) or attention_mask is not None):
        mask = (torch.arange(key_length, device=input_ids.device)[None, :] <= positions[:, None])[None, None]
        if attention_mask is not None:
            if attention_mask.ndim == 4:
                _check(attention_mask.shape != (input_ids.shape[0], 1, count, key_length),
                       "attention_mask must cover the complete batched KV prefix")
                return attention_mask
            _check(attention_mask.ndim != 2 or attention_mask.shape != (input_ids.shape[0], prefix + count),
                   "attention_mask must cover the complete batched KV prefix")
            mask = mask & F.pad(attention_mask.bool(), (0, key_length - (prefix + count)), value=False)[:, None, None, :]
        return mask
    return None


def _compute_forward_embeddings(self, position_ids):
    trunk_path = getattr(self, "_infergen_trunk_path", None)
    trunk = self.get_submodule(trunk_path) if trunk_path else getattr(self, "model", None)
    rotary = getattr(trunk, "rotary_emb", None)
    if not callable(rotary):
        return None
    rotary_types = getattr(self, "_infergen_rotary_layer_types", ())
    emb_weight = self.get_input_embeddings().weight
    if rotary_types:
        return {k: rotary(emb_weight, position_ids, layer_type=k) for k in rotary_types}
    return rotary(emb_weight, position_ids)


def _causal_lm_output(logits, cache):
    if "cache" in CausalLMOutputWithPast.__dataclass_fields__:
        return CausalLMOutputWithPast(logits=logits, cache=cache)
    return CausalLMOutputWithPast(logits=logits, past_key_values=cache)


def _forward(
    self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
    use_cache=True, logits_to_keep=0, inputs_embeds=None,
    use_weighted_exit=False, exit_at_step=None, exit_threshold=None, cache=None, **kwargs,
):
    if past_key_values is None and cache is not None:
        past_key_values = cache
    attention_mask, prepared_mask, prepared_masks, windows, stateful = _validate_forward_inputs(
        self, input_ids, attention_mask, use_cache, inputs_embeds, use_weighted_exit, exit_at_step, exit_threshold, kwargs,
    )
    cache, scopes = _resolve_forward_cache(self, input_ids, past_key_values, use_cache, stateful, windows)
    prefix = cache.get_seq_length() if cache is not None else 0
    count = input_ids.shape[1]
    recurrences = getattr(self, "_infergen_recurrences", ())
    prefix, rec_store = _prepare_recurrences(
        cache, recurrences, scopes, prefix, count, input_ids.shape[0], attention_mask, use_cache,
    )
    external_positions = getattr(self, "_infergen_external_positions", True)
    _check(prefix + count > self._infergen_max_length, "sequence exceeds the certified kernel plan")
    input_ids, position_ids, prefix, count = _maybe_run_skip_cross_prefill(
        self, input_ids, position_ids, cache, prefix, count, logits_to_keep, stateful, external_positions, kwargs,
    )
    static = isinstance(cache, StaticCache)
    key_length = _static_cache_max_len(cache) if static else prefix + count
    sliding_layers = getattr(cache, "is_sliding", ()) if static else ()
    _check(static and not (bool(sliding_layers) and all(sliding_layers)) and prefix + count > key_length,
           "sequence exceeds the StaticCache capacity")
    positions = torch.arange(prefix, prefix + count, device=input_ids.device) if external_positions else None
    if position_ids is None and positions is not None:
        position_ids = positions.unsqueeze(0)
    if position_ids is not None and position_ids.ndim == 2 and position_ids.shape[0] == 1:
        position_ids = position_ids.expand(input_ids.shape[0], -1)
    if getattr(self, "_infergen_uses_1d_positions", False) and positions is not None and position_ids is not None:
        _check(not torch.equal(position_ids, positions.unsqueeze(0).expand_as(position_ids)),
               "Transformers backend graph consumes 1-D positions that must equal position_ids")
    mask = _build_forward_mask(
        self, input_ids, attention_mask, prepared_mask, prepared_masks, positions, position_ids,
        cache, static, prefix, count, key_length, external_positions,
    )
    embeddings = _compute_forward_embeddings(self, position_ids)
    context = (embeddings, mask, _StaticCacheView(cache, positions) if static else cache, position_ids, {})
    try:
        hidden = (self._infergen_graph(input_ids, positions, context)
                  if getattr(self, "_infergen_context_input", False) else self._infergen_graph(input_ids, context))
    finally:
        for module in recurrences:
            module._active_store = None
            module._input_mask = None
    if rec_store is not None and cache is not None:
        cache._infergen_rec_seq_len = prefix + count
    if not (isinstance(logits_to_keep, int) and (logits_to_keep == 0 or logits_to_keep >= hidden.shape[1])):
        hidden = hidden[:, slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep, :]
    return _causal_lm_output(self._infergen_output_head(hidden), cache)

@wraps(_forward)
def _stateful_forward(self, *args, **kwargs):
    with torch.inference_mode(False), torch.no_grad():
        return _forward(self, *args, **kwargs)

