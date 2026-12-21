"""vLLM KernelModel runtime and hybrid state interfaces."""
import re
import torch
from torch import nn

from infergen.backends._fx_lower import build_head_transform_module
from infergen.backends.vllm.builders import build_kernel
from infergen.backends.vllm.emission_prep import _init_token_state_cache, _paged_prefix_forward
from infergen.backends.vllm.history_ops import _get_history_backends
from infergen.backends.vllm.pipeline import _pipeline_pack, _pipeline_unpack


class _HybridStateInterface:
    has_inner_state = True
    is_hybrid = True

    @classmethod
    def _homogeneous_spec(cls, attr, kind, fields, msg):
        items = [item for item in getattr(cls, attr)['kernels'] if item['kind'] == kind]
        first = items[0]
        if any(any(item[f] != first[f] for f in fields) for item in items):
            raise ValueError(msg)
        return first

    @classmethod
    def get_mamba_state_copy_funcs(cls, mamba_types):
        return {kind: cls.get_mamba_state_copy_func() for kind in mamba_types}


class _MixerStateInterface(_HybridStateInterface):
    @classmethod
    def _mixer_spec(cls):
        return cls._homogeneous_spec(
            'mixer_spec', 'mixer', ('version', 'state_shapes'),
            'engine hybrid state interface requires homogeneous mixer geometry',
        )

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
        calculate = (MambaStateDtypeCalculator.mamba2_state_dtype if cls._mixer_spec()['version'] == 2
                     else MambaStateDtypeCalculator.mamba1_state_dtype)
        cache = vllm_config.cache_config
        return calculate(vllm_config.model_config.dtype, cache.mamba_cache_dtype, cache.mamba_ssm_cache_dtype)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
        item = cls._mixer_spec()
        kwargs = dict(
            tp_world_size=vllm_config.parallel_config.tensor_parallel_size,
            intermediate_size=item['intermediate'],
            state_size=item['state_size'],
            conv_kernel=item['conv_kernel'],
        )
        if item['version'] == 2:
            kwargs.update(n_groups=item['n_groups'], num_heads=item['num_heads'], head_dim=item['head_dim'])
        calculate = (MambaStateShapeCalculator.mamba2_state_shape if item['version'] == 2
                     else MambaStateShapeCalculator.mamba1_state_shape)
        return calculate(**kwargs)

    @classmethod
    def get_mamba_state_copy_func(cls):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
        calculate = (MambaStateCopyFuncCalculator.mamba2_state_copy_func if cls._mixer_spec()['version'] == 2
                     else MambaStateCopyFuncCalculator.mamba1_state_copy_func)
        return calculate()


class _GatedShortConvStateInterface(_HybridStateInterface):
    @classmethod
    def _short_conv_spec(cls):
        return cls._homogeneous_spec(
            'short_conv_spec', 'gated_short_conv', ('width', 'conv_width'),
            'engine short-conv state interface requires homogeneous conv geometry',
        )

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype, vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
        item = cls._short_conv_spec()
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=vllm_config.parallel_config.tensor_parallel_size,
            intermediate_size=item['width'],
            conv_kernel=item['conv_width'],
            num_spec=getattr(vllm_config, 'num_speculative_tokens', 0) or 0,
        )

    @classmethod
    def get_mamba_state_copy_func(cls):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
        return MambaStateCopyFuncCalculator.short_conv_state_copy_func()

class _RecurrenceStateInterface:
    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config):
        from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
        from vllm.v1.kv_cache_interface import MambaSpec
        from infergen.acceleration.recurrence.scan_lowering import _convolution_state_dtypes

        return [MambaSpec(
            shapes=tuple(tuple(shape) for shape in item['state_shapes']) + ((1,),),
            dtypes=_convolution_state_dtypes(item, vllm_config) + (torch.int64,),
            block_size=-1, mamba_type=MambaAttentionBackendEnum.MAMBA1)
            for item in cls.recurrence_spec['kernels'] if item['kind'] == 'recurrence']


class _DtypeLinear(nn.Linear):
    def forward(self, input):
        if input.dtype != self.weight.dtype:
            input = input.to(self.weight.dtype)
        return super().forward(input)


_WHOLE_TARGET_SHARDS = frozenset((
    'packed_mlp', 'packed_3', 'packed_weight', 'packed_bias',
    'indexed_weight', 'indexed_bias', 'key_decay_conv', 'delta_fused_conv',
    'ungated_up', 'ungated_down', 'squeeze_dim1', 'unit_offset',
    'expert_transpose', 'expert_separate_down', 'expert_routed_prefix',
))


class KernelModel(nn.Module):
    supports_pp = True
    supports_mrope = True

    def get_mrope_input_positions(self, input_tokens, mm_features=None):
        if mm_features:
            raise ValueError('text-only lowered KernelModel does not support multimodal MRoPE inputs')
        num_dims = int(getattr(self, '_mrope_num_dims', 3))
        pos = torch.arange(len(input_tokens), dtype=torch.int64)
        return pos.unsqueeze(0).expand(num_dims, -1).clone(), 0

    def get_mamba_state_copy_funcs(self, mamba_types):
        from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec
        from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

        recurrences = [item for item in self.spec['kernels'] if item['kind'] == 'recurrence']
        counts = {len(item['state_shapes']) + 1 for item in recurrences}
        if (len(counts) != 1 or mamba_types != {MambaAttentionBackendEnum.MAMBA1}
                or any(item['kind'] in ('mixer', 'gated_delta') for item in self.spec['kernels'])):
            raise ValueError('recurrence prefix caching requires a uniform number of carried states and no mixed state protocol; pass enable_prefix_caching=False')
        return {MambaAttentionBackendEnum.MAMBA1: (get_temporal_copy_spec,) * counts.pop()}

    def __init__(self, *, vllm_config, spec, prefix=''):
        super().__init__()
        self._validate_init_config(vllm_config, spec)
        self.spec = spec
        self._mrope_num_dims = getattr(vllm_config.model_config, 'mrope_num_dims', 3) or 3
        if getattr(self, 'has_inner_state', False):
            if getattr(self, 'is_attention_free', False):
                from vllm.model_executor.models.config import MambaModelConfig
                MambaModelConfig.verify_and_update_config(vllm_config)
            else:
                from vllm.model_executor.models.config import HybridAttentionMambaModelConfig
                HybridAttentionMambaModelConfig.verify_and_update_config(vllm_config)
        if vllm_config.cache_config.enable_prefix_caching and any(
                item['kind'] == 'recurrence' for item in spec['kernels']):
            from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
            KernelModel.get_mamba_state_copy_funcs(self, {MambaAttentionBackendEnum.MAMBA1})
        roots = self._init_pipeline_stage(vllm_config, spec)
        self._init_auxiliary_state(spec)
        self._register_kernel_modules(vllm_config, spec, roots, prefix)
        self._init_embeddings_and_head(spec, roots)
        self._install_forward_wrappers(vllm_config, spec, roots, prefix)

    def _validate_init_config(self, vllm_config, spec):
        if vllm_config.quant_config is not None:
            raise ValueError('kernel lowering supports unquantized weights only: '
                             'quantized arithmetic and packed weight loading are not certified')
        if vllm_config.model_config.max_model_len > spec['max_length']:
            raise ValueError('engine context exceeds the certified kernel plan')
        if any(item.get('dynamic_key_bias') for item in spec['kernels']):
            if any(item['kind'] in ('attention', 'sparse_attention', 'dense_mla')
                   and not item.get('dynamic_key_bias') for item in spec['kernels']):
                raise ValueError('dynamic prefix realignment requires matching dynamic attention regions in every decoder layer')
            if vllm_config.parallel_config.data_parallel_size != 1:
                raise ValueError('dynamic prefix realignment requires data parallel size 1')
        from infergen.ir import validate_state_contract
        self.state_contracts = tuple(validate_state_contract(item['state_contract'])
                                     for item in spec['kernels'])
        tensor_carries = [contract for contract in self.state_contracts
                          if contract['representation'] in ('recurrent', 'history_prefix')]
        if tensor_carries and vllm_config.speculative_config is not None:
            raise ValueError('tensor state contracts require exact committed snapshots; '
                             'vLLM speculative rollback has no mapping')

    def _init_pipeline_stage(self, vllm_config, spec):
        self._pipeline_stage = None
        self._pipeline_skipped_sources = set()
        pp_size = vllm_config.parallel_config.pipeline_parallel_size
        if pp_size <= 1:
            return None
        from vllm.distributed import get_pp_group
        if spec.get('pipeline', {}).get('size') != pp_size:
            raise ValueError('pipeline size differs from the emitted graph partition')
        if spec['pipeline']['dtype'] != str(vllm_config.model_config.dtype).removeprefix('torch.'):
            raise ValueError('pipeline dtype differs from emission; regenerate for the serving dtype')
        if not vllm_config.model_config.enforce_eager:
            raise ValueError('graph pipeline stages currently require enforce_eager=True')
        if any(item['kind'] in ('gated_delta', 'mixer', 'recurrence', 'gated_short_conv')
               or item.get('requires_full_prefix') or item.get('full_prefix_refresh')
               or item.get('dynamic_key_bias') or item.get('named_kv')
               or item['kind'] == 'prefix_attention' for item in spec['kernels']):
            raise ValueError('pipeline stages require stage-local attention cache ownership')
        rank = get_pp_group().rank_in_group
        self._pipeline_stage = spec['pipeline']['stages'][rank]
        self._pipeline_rank = rank
        self.start_layer, self.end_layer = self._pipeline_stage['layers']
        return set(self._pipeline_stage['roots'])

    def _init_auxiliary_state(self, spec):
        for index, constant in enumerate(spec.get('scalar_constants', [])):
            self.register_buffer(f'scalar_constant_{index}',
                                 torch.tensor(constant['value'], dtype=getattr(torch, constant['dtype'])))
        self.bindings = {}
        self._required_shards = {}
        self._unused_consumer_keys = set()
        self.token_embeddings = nn.ModuleList()
        for index, table in enumerate(spec.get('token_embeddings', [])):
            self.token_embeddings.append(nn.Embedding(table['count'], table['width'], padding_idx=table['padding_idx']))
            self.bindings[table['source'].removeprefix('inner.')] = (f'token_embeddings.{index}.weight', None)
        self.residual_linears = nn.ModuleList()
        for index, linear in enumerate(spec.get('residual_linears', [])):
            self.residual_linears.append(_DtypeLinear(linear['in_features'], linear['out_features'], bias=linear['bias']))
            for suffix in ('weight', 'bias') if linear['bias'] else ('weight',):
                for alias in linear.get('source_aliases', [linear['source']]):
                    source_name = (linear.get('source_weight', alias + '.weight') if suffix == 'weight'
                                   else alias + '.bias')
                    self.bindings[source_name.removeprefix('inner.')] = (f'residual_linears.{index}.{suffix}', None)
        self.transposed_weights = set()
        self.packed_indices = {}
        self.mla_rotary_weights = {}
        self.mla_projection_scales = {}
        shapes = spec.get('channel_scale_shapes', [[spec['width']]] * len(spec.get('channel_scales', [])))
        constants = spec.get('channel_scale_constants', {})
        self.channel_scales = nn.ParameterList([
            nn.Parameter(torch.as_tensor(constants[str(i)], device=torch.get_default_device()).clone()
                         if str(i) in constants else torch.empty(shape),
                         requires_grad=False) for i, shape in enumerate(shapes)])
        for index, name in enumerate(spec.get('channel_scales', [])):
            if str(index) not in constants:
                self.bindings[name.removeprefix('inner.')] = (f'channel_scales.{index}', None)

    def _resolve_kernel_parts(self, item, parts):
        if item.get('linear_mlp'):
            layout = item['linear_mlp']
            parts = {layout['up'] + '.weight': ('up.weight', None), layout['down'] + '.weight': ('down.weight', None)}
            for source_name, target in ((layout['up'], 'up'), (layout['down'], 'down')):
                if item[target + '_bias']:
                    parts[source_name + '.bias'] = (target + '.bias', None)
        if item.get('packed_linear'):
            layout = item['packed_linear']
            parts = {
                layout['projection'] + '.weight': ('qkv.weight', 'indexed_weight'),
                layout['output'] + '.weight': ('out.weight', None),
            }
            if 'q_proj' in item['biases']:
                parts[layout['projection'] + '.bias'] = ('qkv.bias', 'indexed_bias')
            if 'o_proj' in item['biases']:
                parts[layout.get('output_bias') or layout['output'] + '.bias'] = ('out.bias', None)
            if item['qk_norm']:
                for qk in ('q', 'k'):
                    for param in ('weight', 'bias'):
                        parts[qk + '_layernorm.' + param] = (qk + '_norm.' + param, None)
            for suffix in ('weight', 'bias'):
                self.packed_indices[item['source'].removeprefix('inner.') + '.' + layout['projection'] + '.' + suffix] = layout['indices']
        if item.get('packed_conv1d'):
            parts = {
                'c_attn.weight': ('qkv.weight', 'packed_weight'), 'c_attn.bias': ('qkv.bias', 'packed_bias'),
                'c_proj.weight': ('out.weight', None), 'c_proj.bias': ('out.bias', None),
            }
        if not (item.get('packed_conv1d') or item.get('packed_linear') or item.get('packed_mlp')):
            for projection in item.get('biases', []):
                source_projection = item.get('output_projection', projection) if projection == 'o_proj' else projection
                target, shard = parts[source_projection + '.weight']
                parts[source_projection + '.bias'] = (target.removesuffix('.weight') + '.bias', shard)
        for qk, affine in zip(('q', 'k'), item.get('qk_affine', ())):
            if item.get('qk_norm') and not affine:
                parts = {key: target for key, target in parts.items() if target[0] != qk + '_norm.weight'}
        if item.get('projection_paths'):
            paths = item['projection_paths']
            parts = {
                (paths.get(key.rsplit('.', 1)[0], key.rsplit('.', 1)[0]) + '.' + key.rsplit('.', 1)[1]) if '.' in key else key: target
                for key, target in parts.items()
            }
        return parts

    def _bind_kernel_parts(self, name, module, item, parts):
        is_transposed_kind = bool(item.get('packed_conv1d') or (item['kind'] == 'dense_mlp' and not item.get('linear_mlp')))
        for source_name, (target, shard) in parts.items():
            key = '.'.join(filter(None, (item['source'], source_name))).removeprefix('inner.')
            if key in self.bindings:
                previous, previous_shard = self.bindings[key]
                if previous_shard != shard:
                    raise ValueError('repeated source weight has incompatible kernel shards')
                parameter = self.get_parameter(previous)
                owner, _, leaf = target.rpartition('.')
                setattr(module.get_submodule(owner) if owner else module, leaf, parameter)
                if isinstance(shard, tuple) and shard[0] == 'packed_query_gate':
                    gate = previous.replace('.qkv.', '.output_gate.')
                    setattr(module.output_gate, leaf, self.get_parameter(gate))
            else:
                full_target = name + '.' + target
                self.bindings[key] = (full_target, shard)
                if isinstance(shard, (int, str)) and shard not in _WHOLE_TARGET_SHARDS:
                    self._required_shards.setdefault(full_target, set()).add(shard)
                elif isinstance(shard, tuple) and shard[0] == 'packed_query_gate':
                    self._required_shards.setdefault(full_target, set()).add('q')
            if is_transposed_kind and source_name.endswith('.weight'):
                self.transposed_weights.add(key)
            for alias in item.get('source_aliases', ()):
                alias_key = '.'.join(filter(None, (alias, source_name))).removeprefix('inner.')
                self.bindings[alias_key] = self.bindings[key]
                if key in self.transposed_weights:
                    self.transposed_weights.add(alias_key)
                for mapping in (self.packed_indices, self.mla_rotary_weights, self.mla_projection_scales):
                    if key in mapping:
                        mapping[alias_key] = mapping[key]

    def _register_kernel_modules(self, vllm_config, spec, roots, prefix):
        for index, item in enumerate(spec['kernels']):
            name = f'kernels_{index}'
            if roots is not None and name not in roots:
                self._pipeline_skipped_sources.add(item['source'].removeprefix('inner.'))
                continue
            kernel_prefix = f'{prefix}model.layers.{index}'
            if item.get('named_kv') and item.get('shared_kv_from') is not None:
                for alias in item.get('source_aliases', [item['source']]):
                    base = alias.removeprefix('inner.')
                    for leaf in ('k_proj.weight', 'v_proj.weight', 'k_norm.weight', 'k_proj.bias', 'v_proj.bias'):
                        self._unused_consumer_keys.add(f'{base}.{leaf}')
            module, parts = build_kernel(self, item, vllm_config, kernel_prefix, prefix)
            parts = self._resolve_kernel_parts(item, parts)
            self.add_module(name, module)
            self._bind_kernel_parts(name, module, item, parts)

    def _init_embeddings_and_head(self, spec, roots):
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
        if spec.get('position_embedding'):
            self.position_embeddings = nn.Embedding(spec['position_count'], spec.get('position_width', spec['width']))
            if 'position_values' in spec:
                with torch.no_grad():
                    self.position_embeddings.weight.copy_(torch.tensor(spec['position_values']))
            self.bindings[spec['position_embedding'].removeprefix('inner.')] = ('position_embeddings.weight', None)
        if roots is None or 'lm_head' in roots:
            self.lm_head = ParallelLMHead(spec['vocab'], spec['width'], bias=bool(spec.get('head_bias_names')))
        if roots is None or 'embed_tokens' in roots:
            self.embed_tokens = VocabParallelEmbedding(spec.get('embedding_count', spec['vocab']), spec['width'])
        if spec.get('tied_embeddings', True) and hasattr(self, 'embed_tokens') and hasattr(self, 'lm_head'):
            self.embed_tokens.weight = self.lm_head.weight
        logit_transform = spec.get('logit_transform', [])
        kinds = [item['kind'] for item in logit_transform]
        pointwise = bool(kinds) and all(kind == 'pointwise' for kind in kinds)
        if not pointwise and kinds not in ([], ['softcap'], ['scale'], ['softcap', 'scale']):
            raise ValueError('unsupported certified logit transform')
        from infergen.acceleration.emission import LogitPointwise
        self.logit_pointwise = LogitPointwise(logit_transform if pointwise else [])
        logit_values = {item['kind']: item['value'] for item in logit_transform}
        self.logits_processor = LogitsProcessor(spec['vocab'],
            soft_cap=logit_values.get('softcap'), scale=logit_values.get('scale', 1.0))
        tied_target = 'lm_head.weight' if hasattr(self, 'lm_head') else 'embed_tokens.weight'
        self.bindings[spec['embedding'].removeprefix('inner.')] = (
            tied_target if spec.get('tied_embeddings', True) else 'embed_tokens.weight', None)
        self.bindings[spec['head'].removeprefix('inner.')] = (
            tied_target if spec.get('tied_embeddings', True) else 'lm_head.weight', None)
        for name in spec.get('embedding_names', []):
            self.bindings[name.removeprefix('inner.')] = self.bindings[spec['embedding'].removeprefix('inner.')]
        for name in spec.get('head_names', []):
            self.bindings[name.removeprefix('inner.')] = self.bindings[spec['head'].removeprefix('inner.')]
        for name in spec.get('head_bias_names', []):
            self.bindings[name.removeprefix('inner.')] = ('lm_head.bias', None)
        self.head_transform = nn.Sequential()
        for index, item in enumerate(spec.get('head_transform', [])):
            self.head_transform.add_module(str(index), build_head_transform_module(item))
            if item['kind'] in ('linear', 'layer_norm'):
                for suffix in ('weight', 'bias') if item['bias'] else ('weight',):
                    self.bindings[(item['source'] + '.' + suffix).removeprefix('inner.')] = (
                        f'head_transform.{index}.{suffix}', None)
        self.output_heads = nn.ModuleList()
        for index, item in enumerate(spec.get('output_heads', [])[1:]):
            self.output_heads.append(ParallelLMHead(spec['vocab'], spec['width']))
            for name in [item['source'], *item['names']]:
                self.bindings[name.removeprefix('inner.')] = (f'output_heads.{index}.weight', None)

    def _install_forward_wrappers(self, vllm_config, spec, roots, prefix):
        from functools import wraps
        if any(item.get('dynamic_key_bias') for item in spec['kernels']):
            from infergen.backends.vllm.regions import dynamic_prefix_forward
            captured = self.forward
            @wraps(captured)
            def forward(input_ids, positions, **kwargs):
                return dynamic_prefix_forward(self, captured, input_ids, positions, **kwargs)
            self.forward = forward
        if any(item.get('requires_full_prefix') or item.get('full_prefix_refresh')
               or item['kind'] == 'prefix_attention' for item in spec['kernels']):
            if (vllm_config.parallel_config.tensor_parallel_size != 1
                    or vllm_config.parallel_config.data_parallel_size != 1):
                raise ValueError('complete kernel prefixes require tensor and data parallel size 1')
            if not vllm_config.model_config.enforce_eager:
                raise ValueError('complete kernel prefixes require enforce_eager=True')
            cached_kinds = ('attention', 'sparse_attention', 'dense_mla', 'routed_attention',
                            'block_sparse_attention', 'gated_delta', 'mixer', 'recurrence', 'causal_short_conv')
            if any(item['kind'] in cached_kinds and not (
                    item.get('requires_full_prefix') or item.get('full_prefix_refresh'))
                   for item in spec['kernels']):
                raise ValueError('complete kernel prefixes require uncached arithmetic in every stateful region')
            _init_token_state_cache(self, vllm_config, f'{prefix}model.layers.0.token_state', checked=True)
            prefix_captured = self.forward
            @wraps(prefix_captured)
            def prefix_forward(input_ids, positions, **kwargs):
                if any(value is not None for value in kwargs.values()):
                    raise ValueError('complete kernel prefixes require token IDs and positions')
                def execute(history):
                    position = torch.arange(history.numel(), device=history.device)
                    return prefix_captured(history, position, **kwargs)
                return _paged_prefix_forward(self, input_ids, positions, execute,
                    self.spec['width'], self.embed_tokens.weight.dtype)
            self.forward = prefix_forward
        if self._pipeline_stage is not None:
            for name in list(self._modules):
                if name not in roots and name != 'logits_processor':
                    delattr(self, name)
            for name in list(self._buffers):
                if name not in roots:
                    delattr(self, name)
            stage_forward = getattr(self, f'_forward_stage_{self._pipeline_rank}')
            stage = self._pipeline_stage
            is_last = self._pipeline_rank == vllm_config.parallel_config.pipeline_parallel_size - 1
            def pp_forward(input_ids, positions, intermediate_tensors=None, **kwargs):
                from vllm.sequence import IntermediateTensors
                if any(value is not None for value in kwargs.values()):
                    raise ValueError('pipeline graph accepts token IDs, positions and intermediate tensors')
                if self._pipeline_rank == 0:
                    result = stage_forward(positions=positions, input_ids=input_ids)
                else:
                    if intermediate_tensors is None:
                        raise ValueError('pipeline stage is missing its incoming operands')
                    result = stage_forward(positions=positions,
                                           **_pipeline_unpack(intermediate_tensors, stage['inputs']))
                return result if is_last else IntermediateTensors(_pipeline_pack(result, stage['outputs']))
            self.forward = pp_forward

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        from vllm.sequence import IntermediateTensors
        if self._pipeline_stage is None:
            return IntermediateTensors({})
        tensors = {}
        def allocate(description, key):
            if 'items' in description:
                for i, item in enumerate(description['items']):
                    allocate(item, f'{key}.{i}')
            else:
                tensors[key] = torch.empty((batch_size, *description['tail']),
                                           dtype=getattr(torch, description['dtype']), device=device)
        for key, description in self._pipeline_stage['inputs'].items():
            allocate(description, key)
        return IntermediateTensors(tensors)

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)

    def compute_logits(self, hidden_states):
        if self._pipeline_stage is not None and 'lm_head' not in self._pipeline_stage['roots']:
            return None
        if self.head_transform:
            hidden_states = self.head_transform(hidden_states)
        logits = self.logits_processor(self.lm_head, hidden_states, self.lm_head.bias)
        if self.output_heads:
            logits = torch.cat([logits, *(self.logits_processor(head, hidden_states, head.bias)
                                         for head in self.output_heads)], dim=-1)
        return self.logit_pointwise(logits)

    def _load_structured_shard(self, target, shard, value, parameter, loader, params, loaded, expert_shards, gdn_shards, seen_shards):
        """Handle multi-destination / partially-assembled shard specs; return True if handled."""
        if isinstance(shard, tuple) and shard[0] == 'packed_query_gate':
            dim = shard[1]
            query, gate = value.reshape(-1, 2 * dim, *value.shape[1:]).chunk(2, dim=1)
            loader(parameter, query.reshape(-1, *value.shape[1:]).contiguous(), 'q')
            gate_target = target.replace('.qkv.', '.output_gate.')
            with torch.no_grad():
                params[gate_target].copy_(gate.reshape_as(params[gate_target]))
            loaded.add(gate_target)
            seen = seen_shards.setdefault(target, set())
            seen.add('q')
            if seen >= self._required_shards.get(target, {'q'}):
                loaded.add(target)
            return True
        if isinstance(shard, tuple) and shard[0] == 'individual_expert':
            _, expert, part = shard
            pieces = 2 if target.endswith('.gate_up') else 1
            destination = parameter[expert].chunk(pieces, dim=0)[part]
            if destination.shape != value.shape:
                raise ValueError('individual expert weight differs from captured bank geometry')
            with torch.no_grad():
                destination.copy_(value)
            expert_shards.setdefault(target, set()).add((expert, part))
            if len(expert_shards[target]) == parameter.shape[0] * pieces:
                loaded.add(target)
            return True
        if isinstance(shard, tuple) and shard[0] == 'engine_expert':
            from infergen.backends.vllm.regions import load_engine_experts as _load_engine_experts
            found = _load_engine_experts(parameter, value, target, shard)
            expert_shards.setdefault(target, set()).update(found)
            needed = parameter.shape[0] * (1 if target.endswith('w2_weight') else 2)
            if len(expert_shards[target]) == needed:
                loaded.add(target)
            return True
        if shard == 'key_decay_conv':
            for cname, chunk in zip(('q', 'k', 'v'), value.chunk(3, dim=0)):
                destination = target.replace('.q_conv1d.', '.' + cname + '_conv1d.')
                target_parameter = params[destination]
                target_parameter.weight_loader(target_parameter, chunk)
                loaded.add(destination)
            return True
        if shard == 'delta_fused_conv':
            with torch.no_grad():
                parameter.copy_(value)
            loaded.add(target)
            return True
        if isinstance(shard, tuple) and shard[0] == 'expert_glu':
            intermediate = parameter.shape[1] // 2
            with torch.no_grad():
                parameter[:, shard[1]*intermediate:(shard[1]+1)*intermediate].copy_(
                    value.reshape(parameter.shape[0], intermediate, parameter.shape[2]))
            expert_shards.setdefault(target, set()).add(shard[1])
            if expert_shards[target] == {0, 1}:
                loaded.add(target)
            return True
        if isinstance(shard, tuple) and shard[0] in ('gdn_shard', 'deinterleave_qkvz', 'deinterleave_ba'):
            if shard[0] == 'gdn_shard':
                shard_id = shard[1]
                loader(parameter, value, shard_id)
                ids = shard_id if isinstance(shard_id, tuple) else (shard_id,)
            elif shard[0] == 'deinterleave_qkvz':
                _, num_k, hk, vg = shard
                rows = value.reshape(num_k, 2 * hk + 2 * vg, value.shape[-1])
                for idx, chunk in enumerate(torch.split(rows, [hk, hk, vg, vg], dim=1)):
                    loader(parameter, chunk.reshape(-1, value.shape[-1]).contiguous(), idx)
                ids = (0, 1, 2, 3)
            else:
                _, num_k, ratio = shard
                rows = value.reshape(num_k, 2 * ratio, value.shape[-1])
                for offset, chunk in enumerate(torch.split(rows, [ratio, ratio], dim=1)):
                    loader(parameter, chunk.reshape(-1, value.shape[-1]).contiguous(), 4 + offset)
                ids = (4, 5)
            gdn_shards.setdefault(target, set()).update(ids)
            if gdn_shards[target] == {0, 1, 2, 3, 4, 5}:
                loaded.add(target)
            return True
        return False

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = {f'channel_scales.{i}' for i in self.spec.get('channel_scale_constants', {})}
        expert_shards, gdn_shards, seen_shards = {}, {}, {}
        if 'position_values' in self.spec:
            loaded.add('position_embeddings.weight')
        unused_keys = set(self.spec.get('unused_checkpoint_keys', ()))
        unused_patterns = [re.compile(pat) for pat in self.spec.get('unused_checkpoint_key_patterns', ())]
        ignore_extra = bool(self.spec.get('ignore_extra_checkpoint_keys', False))
        for name, value in weights:
            if name in unused_keys or any(pat.search(name) for pat in unused_patterns):
                continue
            name = self.spec.get('checkpoint_parameter_aliases', {}).get(name, name)
            if name not in self.bindings:
                if any(name == source or name.startswith(source + '.')
                       for source in self._pipeline_skipped_sources):
                    continue
                if (ignore_extra
                        or name in self.spec.get('unused_parameters', ())
                        or name in self.spec.get('unused_buffers', ())
                        or name in self._unused_consumer_keys):
                    continue
                raise ValueError(f'weight is not part of the lowered graph: {name}')
            target, shard = self.bindings[name]
            if self._pipeline_stage is not None and target.split('.')[0] not in self._pipeline_stage['roots']:
                continue
            parameter = params[target]
            loader = getattr(parameter, 'weight_loader', None)
            if shard == 'expert_separate_down':
                value = value.reshape(parameter.shape[0], parameter.shape[2], parameter.shape[1]).transpose(1, 2)
                shard = None
            elif shard == 'expert_routed_prefix':
                value = value[:parameter.shape[0]]
                shard = None
            if name in self.transposed_weights:
                value = value.t().contiguous()
            if shard == 'expert_transpose':
                value = value.transpose(-1, -2).contiguous()
                shard = None
            elif shard == 'unit_offset':
                value = value + 1.0
                shard = None
            if name in self.mla_rotary_weights:
                heads, nope, rope = self.mla_rotary_weights[name]
                rows = value.view(heads, nope + rope, -1)
                rotated = rows[:, nope:].reshape(heads, 2, rope // 2, -1).transpose(1, 2).reshape(heads, rope, -1)
                value = torch.cat((rows[:, :nope], rotated), dim=1).reshape_as(value)
            if name in self.mla_projection_scales:
                value = value * self.mla_projection_scales[name]
            if self._load_structured_shard(target, shard, value, parameter, loader, params, loaded, expert_shards, gdn_shards, seen_shards):
                continue
            if shard == 'squeeze_dim1':
                if value.ndim == 3 and value.shape[1] == 1:
                    value = value.squeeze(1)
                shard = None
            _chunked_shards = {'packed_mlp': (0, 1), 'packed_3': (0, 1, 2), 'packed_weight': ('q', 'k', 'v'), 'packed_bias': ('q', 'k', 'v')}
            if shard in ('indexed_weight', 'indexed_bias'):
                for label, indices in zip(('q', 'k', 'v'), self.packed_indices[name]):
                    loader(parameter, value[indices].contiguous(), label)
                loaded.add(target)
            elif shard in _chunked_shards:
                labels = _chunked_shards[shard]
                for label, chunk in zip(labels, value.chunk(len(labels), dim=0)):
                    loader(parameter, chunk, label)
                loaded.add(target)
            elif shard in ('ungated_up', 'ungated_down'):
                for expert_id, chunk in enumerate(value.unbind(0)):
                    loader(parameter, chunk, target, 'w1' if shard == 'ungated_up' else 'w2', expert_id)
                loaded.add(target)
            elif shard is not None:
                loader(parameter, value, shard)
                if target in self._required_shards:
                    seen = seen_shards.setdefault(target, set())
                    seen.add(shard)
                    if seen >= self._required_shards[target]:
                        loaded.add(target)
                else:
                    loaded.add(target)
            elif loader:
                loader(parameter, value)
                loaded.add(target)
            else:
                with torch.no_grad():
                    parameter.copy_(value)
                loaded.add(target)
        if set(params) - loaded:
            raise ValueError(f'unloaded kernel weights: {sorted(set(params) - loaded)}')
        return loaded


def __getattr__(name):
    if name in ('HistoryAttentionBackend', 'HistoryAttentionImpl', 'ShortConvHistoryBackend', 'ShortConvHistoryImpl'):
        return _get_history_backends()[name]
    if name in ('GemmaRMSNorm', 'RMSNorm'):
        from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
        globals()['GemmaRMSNorm'] = GemmaRMSNorm
        globals()['RMSNorm'] = RMSNorm
        return globals()[name]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
