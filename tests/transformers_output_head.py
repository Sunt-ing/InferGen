'Compare full-vocabulary logits from real Transformers generate() calls.'
import argparse
import copy
import json
from pathlib import Path
import sys

import torch
from transformers import CohereConfig, CohereForCausalLM, LlamaConfig, LlamaForCausalLM, GptOssConfig, GptOssForCausalLM, GPTNeoConfig, GPTNeoForCausalLM, XGLMConfig, XGLMForCausalLM
from transformers import MptConfig, MptForCausalLM, StaticCache
from transformers import MistralConfig, MistralForCausalLM, Qwen2Config, Qwen2ForCausalLM
from transformers import Gemma3TextConfig, Gemma3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infergen.backends.transformers import install

def run(config_class, model_class, *, mutate_experts=False, left_padding=False, static_cache=False,
        num_hidden_layers=1, **extra):
    torch.manual_seed(123)
    config = config_class(vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=num_hidden_layers, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=64, bos_token_id=1, eos_token_id=None, pad_token_id=0, **extra)
    config._attn_implementation = 'eager'
    model = model_class(config).float().eval()
    reference = copy.deepcopy(model)
    parameter_count = sum(p.numel() for p in model.parameters())
    install(model, max_length=32)
    assert sum(p.numel() for p in model.parameters()) == parameter_count
    tokens = torch.tensor([[7, 3, 7, 19, 2, 11, 3]])
    if left_padding:
        tokens = torch.cat((torch.tensor([[0, 0, 7, 3, 7, 19, 2]]), tokens))
    options = dict(max_new_tokens=6, do_sample=False,
                   return_dict_in_generate=True, output_logits=True)
    if left_padding:
        options['attention_mask'] = tokens.ne(0).long()
    with torch.no_grad():
        if static_cache:
            options.update(use_cache=True, past_key_values=StaticCache(config=config, max_cache_len=32))
        expected = reference.generate(tokens, **options)
        if static_cache:
            options['past_key_values'] = StaticCache(config=config, max_cache_len=32)
        actual = model.generate(tokens, **options)
    if static_cache:
        assert isinstance(actual.past_key_values, StaticCache)
    assert len(actual.logits) == len(expected.logits) == 6
    for got, want in zip(actual.logits, expected.logits):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
    assert torch.equal(actual.sequences, expected.sequences)
    mutation_error = None
    if mutate_experts:
        with torch.no_grad():
            model.model.layers[0].mlp.experts.down_proj.zero_()
            reference.model.layers[0].mlp.experts.down_proj.zero_()
            got, want = model(tokens).logits, reference(tokens).logits
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
        mutation_error = float((got - want).abs().max())
    return dict(model=config.model_type, passed=True, generated_tokens=6,
                batch_size=len(tokens), left_padding=left_padding,
                static_cache=static_cache,
                parameter_count=parameter_count, mutation_max_abs=mutation_error,
                vocabulary=64, logit_scale=getattr(config, 'logit_scale', None),
                max_abs=[float((got - want).abs().max())
                         for got, want in zip(actual.logits, expected.logits)])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'tests/transformers-output-head.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [run(config, model) for config, model in
            ((CohereConfig, CohereForCausalLM), (LlamaConfig, LlamaForCausalLM))]
    rows.append(run(GptOssConfig, GptOssForCausalLM, mutate_experts=True, num_local_experts=4, num_experts_per_tok=2, head_dim=8))
    rows.append(run(GPTNeoConfig, GPTNeoForCausalLM, left_padding=True, num_hidden_layers=2,
                    num_heads=2, attention_types=[[['global', 'local'], 1]], window_size=4))
    rows.append(run(XGLMConfig, XGLMForCausalLM, left_padding=True,
                    d_model=16, attention_heads=2, ffn_dim=32))
    rows.append(run(MptConfig, MptForCausalLM, left_padding=True, static_cache=True,
                    d_model=16, n_heads=2, n_layers=2, max_seq_len=64))
    rows.append(run(MistralConfig, MistralForCausalLM, left_padding=True, static_cache=True,
                    num_hidden_layers=2, sliding_window=4))
    rows.append(run(Qwen2Config, Qwen2ForCausalLM, left_padding=True,
                    num_hidden_layers=2, sliding_window=4, use_sliding_window=True,
                    max_window_layers=1))
    rows.append(run(Gemma3TextConfig, Gemma3ForCausalLM, left_padding=True,
                    num_hidden_layers=2, sliding_window=4, head_dim=8,
                    query_pre_attn_scalar=8, layer_types=['sliding_attention', 'full_attention']))
    result = dict(case_count=len(rows), passed=sum(row['passed'] for row in rows),
                  torch=str(torch.__version__), rows=rows)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))

if __name__ == '__main__':
    main()
