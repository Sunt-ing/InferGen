"""SGLang backend adapter."""
from __future__ import annotations

import importlib
import os
import sys
import types

_EXPORTS = {
    'ARCH': 'modules',
    'SglangGraphModel': 'modules',
    'logger': 'modules',
    'attention_features': 'emit_graph',
    'emit': 'emit_graph',
    'emit_from_lowered': 'emit_graph',
    'emit_graph': 'emit_graph',
    'emit_hybrid_short_conv': 'emit_graph',
    'SglangTokenModel': 'emit_token',
    'SpecRefused': 'emit_token',
    'capture': 'emit_token',
    'check_config': 'emit_token',
    'derive': 'emit_token',
    'emit_token_stream': 'emit_token',
    'from_graph': 'emit_token',
    'numbers': 'emit_token',
    'prepare': 'emit_token',
    'rotary_style': 'emit_token',
    'stored_row': 'emit_token',
}

__all__ = [
    'ARCH',
    'SglangGraphModel',
    'SglangTokenModel',
    'SpecRefused',
    'attention_features',
    'capture',
    'check_config',
    'derive',
    'emit',
    'emit_from_lowered',
    'emit_graph',
    'emit_hybrid_short_conv',
    'emit_token_stream',
    'from_graph',
    'logger',
    'numbers',
    'prepare',
    'register',
    'rotary_style',
    'stored_row',
]


class _SglangPackage(types.ModuleType):
    def __setattr__(self, name: str, value) -> None:
        if name == 'emit_graph' and isinstance(value, types.ModuleType):
            value = getattr(value, 'emit_graph', value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _SglangPackage


def _sync_loaded_exports() -> None:
    for export_name, owner in _EXPORTS.items():
        mod = sys.modules.get(f'{__name__}.{owner}')
        if mod is not None:
            globals()[export_name] = getattr(mod, export_name)


def register():
    if os.environ.get('INFERGEN_SGLANG_ENABLE') != '1':
        return
    from infergen.backends.sglang.emit_token import register as _register
    _sync_loaded_exports()
    _register()


def __getattr__(name: str):
    submod = _EXPORTS.get(name)
    if submod is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    importlib.import_module(f'{__name__}.{submod}')
    _sync_loaded_exports()
    return globals()[name]
