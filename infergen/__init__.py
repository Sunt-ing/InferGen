import importlib

_EXPORTS = {
    'compiler': 'compiler',
    'runtime': 'runtime',
    'acceleration': 'acceleration',
    'parallel': 'parallel',
    'backends': 'backends',
    'ir': 'ir',
    'kernels': 'kernels',
    'planning': 'planning',
    'state': 'state',
}

__all__ = ['compiler', 'runtime', 'acceleration', 'parallel', 'backends', 'ir', 'kernels', 'planning', 'state']


def __getattr__(name: str):
    submod = _EXPORTS.get(name)
    if submod is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module = importlib.import_module(f'{__name__}.{submod}')
    globals()[name] = module
    return module
