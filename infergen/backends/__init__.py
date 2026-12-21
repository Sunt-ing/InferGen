"""Serving-engine backend adapters (`vllm`, `sglang`, `transformers`)."""
import importlib

_EXPORTS = {
    'vllm': 'vllm',
    'sglang': 'sglang',
    'transformers': 'transformers',
}

__all__ = ['vllm', 'sglang', 'transformers']


def __getattr__(name: str):
    submod = _EXPORTS.get(name)
    if submod is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module = importlib.import_module(f'{__name__}.{submod}')
    globals()[name] = module
    return module
