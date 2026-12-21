import os
from pathlib import Path

# EXEMPT-REASON: a helper, not a probe -- it normalises a quoted path variable before a

PATH_SUFFIXES = ('_HOME', '_CACHE', '_PATH')

def normalize_quoted_paths(env):
    changes = {}
    for name in sorted(env):
        value = env[name]
        if not name.endswith(PATH_SUFFIXES) or not value:
            continue
        stripped = value.strip()
        if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ('"', "'"):
            env[name] = stripped[1:-1]
            changes[name] = value
    return changes

def normalize_before_hub(label):
    changes = normalize_quoted_paths(os.environ)
    for name in changes:
        print(f'  env-normalized ({label}): stripped surrounding quotes from {name}',
              file=__import__('sys').stderr)
    return changes

def hub_cache():
    paths = {name: os.environ.get(name, '') for name in
             ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'HF_HOME', 'XDG_CACHE_HOME')}
    normalize_quoted_paths(paths)
    explicit = paths['HF_HUB_CACHE'] or paths['HUGGINGFACE_HUB_CACHE']
    if explicit:
        return Path(explicit)
    home = (Path(paths['HF_HOME']) if paths['HF_HOME'] else
            Path(paths['XDG_CACHE_HOME'] or Path.home() / '.cache') / 'huggingface')
    return home / 'hub'

def checkpoint_identity(value):
    if not isinstance(value, str):
        return value
    location = Path(value)
    parts = location.parts
    for part in parts:
        if part.startswith('models--'):
            return (part,)
    if location.is_absolute() or value.startswith(('.', '~')) or location.exists():
        return parts[-1:]
    if len(parts) == 2 and all(p and p not in ('.', '..') for p in parts):
        return parts
    return parts[-1:]


def checkpoint_label(value):
    ident = checkpoint_identity(value)
    return '/'.join(ident) if isinstance(ident, tuple) else str(ident)
