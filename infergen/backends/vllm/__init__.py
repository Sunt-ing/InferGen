"""vLLM backend adapter."""
from __future__ import annotations

import ast
import importlib
import os
from pathlib import Path
import sys

_EXPORTS = {
    'ShortConvProjection': 'history_ops',
    'HistoryPageState': 'history_ops',
    'HistoryProjection': 'history_ops',
    'CausalShortConv': 'history_ops',
    'HistoryAttention': 'short_conv_ops',
    'attend': 'attention_ops',
    'BlockAttention': 'attention_ops',
    'BiasedClampedMoE': 'builders',
    'TokenRoutedMoE': 'builders',
    'ClampedMoE': 'builders',
    'KERNEL_BUILDERS': 'builders',
    'build_kernel': 'builders',
    'emit_engine_region': 'builders',
    'RegionEngineModel': 'emission_prep',
    'emit': 'emission',
    'KernelModel': 'model',
}

_INTERNAL_EXPORTS = {
    '_MixerStateInterface': 'model',
    '_GatedShortConvStateInterface': 'model',
    '_RecurrenceStateInterface': 'model',
}

__all__ = [
    'BiasedClampedMoE',
    'BlockAttention',
    'CausalShortConv',
    'ClampedMoE',
    'HistoryAttention',
    'HistoryPageState',
    'HistoryProjection',
    'KERNEL_BUILDERS',
    'KernelModel',
    'RegionEngineModel',
    'ShortConvProjection',
    'TokenRoutedMoE',
    'attend',
    'build_kernel',
    'emit',
    'emit_engine_region',
    'register',
]


def _emitted_architectures(model_file: Path) -> list[str]:
    tree = ast.parse(model_file.read_text(encoding='utf-8'), filename=str(model_file))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == 'ARCHITECTURES' for t in node.targets
        ):
            val = ast.literal_eval(node.value)
            if isinstance(val, (list, tuple)):
                return [str(x) for x in val if isinstance(x, str)]
    return []


def register() -> None:
    raw = os.environ.get('INFERGEN_VLLM_MODEL_DIR', '').strip()
    if not raw:
        return
    from vllm.model_executor.models import ModelRegistry

    for entry in raw.split(os.pathsep):
        if not entry:
            continue
        model_dir = Path(entry).resolve()
        model_file = model_dir / 'infergen_vllm_model.py'
        if not model_file.is_file():
            continue
        dir_str = str(model_dir)
        if dir_str not in sys.path:
            sys.path.insert(0, dir_str)
        for arch in _emitted_architectures(model_file):
            ModelRegistry.register_model(arch, f'infergen_vllm_model:{arch}')


def __getattr__(name: str):
    submod = _EXPORTS.get(name) or _INTERNAL_EXPORTS.get(name)
    if submod is not None:
        mod = importlib.import_module(f'{__name__}.{submod}')
        val = getattr(mod, name)
        globals()[name] = val
        return val
    mod = importlib.import_module(f'{__name__}.model')
    return mod.__getattr__(name)
