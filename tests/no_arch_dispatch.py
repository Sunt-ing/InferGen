import ast
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'infergen'
RUST_SRC = ROOT / 'rust' / 'infergen_rt' / 'src'
_RUST_STR_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')


_GENERIC_STEMS = frozenset((
    'text', 'model', 'linear', 'block', 'attn', 'attention', 'base', 'chat', 'next',
    'mini', 'plus', 'fast', 'open', 'tiny', 'nano', 'large', 'small', 'dense', 'sparse',
    'hybrid', 'gated', 'short', 'conv', 'norm', 'dual', 'multi', 'deep', 'auto', 'causal',
    'token', 'layer', 'state', 'cache', 'flash', 'chunk', 'recurrent', 'vision', 'audio',
    'video', 'coder', 'instruct', 'thinking', 'preview', 'moe', 'mla', 'ssm', 'core',
    'decoder', 'seed', 'neox', 'code',
))


def arch_names():
    matrix = json.loads((ROOT / 'tests/hf-matrix.json').read_text())
    names = set()
    for row in matrix['rows']:
        for raw in (row['arch'], (row.get('config') or {}).get('model_type')):
            if not isinstance(raw, str) or len(raw) <= 2:
                continue
            low = raw.lower()
            names.add(low)
            for token in re.split(r'[-_/.]+', low):
                stem = re.sub(r'[0-9]+$', '', token)
                if len(stem) >= 4 and stem not in _GENERIC_STEMS:
                    names.add(stem)
    return names


_IDENTITY = {'model_type', 'architectures', '_name_or_path', 'name_or_path', 'model_name', 'model_id'}
_LAYER = {'layer_idx', 'layer_id', 'layer_number'}
_GEOMETRY = {'num_hidden_layers', 'hidden_size', 'num_attention_heads', 'num_key_value_heads', 'vocab_size', 'intermediate_size'}


def _string(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _string(node.left), _string(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _field(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        key = node.slice
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('getattr', 'hasattr') and len(node.args) >= 2:
        key = node.args[1]
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get' and node.args:
        key = node.args[0]
    else:
        return None
    return _string(key)


def _type_object(node):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'type'
            or _field(node) == '__class__')


def _tags(expr, aliases):
    tags = set()
    for node in ast.walk(expr):
        if isinstance(node, ast.Name):
            tags.update(aliases.get(node.id, ()))
            if node.id in _IDENTITY | _LAYER:
                tags.add(node.id)
        key = _field(node)
        if key in _IDENTITY | _LAYER | _GEOMETRY:
            tags.add(key)
        if key in ('__name__', '__qualname__', '__module__'):
            owner = node.value if isinstance(node, (ast.Attribute, ast.Subscript)) else node.args[0]
            if (_type_object(owner) or isinstance(owner, ast.Name) and 'type object' in aliases.get(owner.id, ())):
                tags.add('module identity' if key == '__module__' else 'class identity')
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            left, right = node.left, node.comparators[0]
            for operand, literal in ((left, right), (right, left)):
                if isinstance(literal, ast.Constant) and type(literal.value) is int:
                    fields = aliases.get(operand.id, ()) if isinstance(operand, ast.Name) else (_field(operand),)
                    tags.update('fixed:' + field for field in fields if field in _GEOMETRY)
    return tags


def _alias_tags(value, aliases):
    if isinstance(value, ast.Call) and ast.unparse(value.func) in ('importlib.import_module', 'sys.modules.get'):
        return set()
    tags = _tags(value, aliases)
    if _type_object(value):
        tags.add('type object')
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and not _field(value):
        tags -= _LAYER
    return tags


def _identity_branch(expr, aliases):
    if isinstance(expr, ast.BoolOp):
        return any(_identity_branch(part, aliases) for part in expr.values)
    tags = _tags(expr, aliases)
    if tags & _IDENTITY:
        return True
    if 'class identity' in tags:
        return not (isinstance(expr, ast.Compare) and _string(expr.left) == '<locals>'
                    and isinstance(expr.ops[0], ast.In))
    if 'module identity' in tags:
        packages = {n.value for n in ast.walk(expr)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value != '.'}
        return not packages or not packages <= {'torch', 'builtins', 'torch.', 'torch.nn.', 'infergen.acceleration.'}
    return False


def dispatches(tree):
    scopes = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    def visit(node, aliases):
        if isinstance(node, scopes):
            aliases = aliases.copy()
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, (ast.Tuple, ast.List)) and isinstance(node.value, (ast.Tuple, ast.List)):
                    for dest, value in zip(target.elts, node.value.elts):
                        if isinstance(dest, ast.Name):
                            aliases[dest.id] = _alias_tags(value, aliases)
                if isinstance(target, ast.Name):
                    aliases[target.id] = _alias_tags(node.value, aliases)
        expr = None
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            expr = node.test
        elif isinstance(node, ast.Match):
            expr = node.subject
        elif isinstance(node, ast.Compare):
            expr = node
        elif isinstance(node, ast.comprehension):
            for condition in node.ifs:
                if _identity_branch(condition, aliases):
                    yield condition.lineno, ast.unparse(condition)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ('startswith', 'endswith'):
            expr = node
        elif isinstance(node, ast.Subscript):
            expr = node.slice
        if expr is not None:
            tags = _tags(expr, aliases)
            constants = [n.value for n in ast.walk(expr) if isinstance(n, ast.Constant)]
            if (_identity_branch(expr, aliases)
                    or tags & _LAYER and (isinstance(node, ast.Match)
                                          or isinstance(expr, ast.Compare) and any(type(c) is int for c in constants))
                    or sum(t.startswith('fixed:') for t in tags) >= 2
                    or len(tags & _GEOMETRY) >= 2 and sum(type(c) is int for c in constants) >= 2):
                yield expr.lineno, ast.unparse(expr)
                return
        for sub in ast.iter_child_nodes(node):
            yield from visit(sub, aliases)
    yield from visit(tree, {})


def literals(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value
        if isinstance(node, ast.BinOp) and (value := _string(node)) is not None:
            yield node.lineno, value


def rust_literals(path):
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        code = line.split('//', 1)[0]
        for match in _RUST_STR_RE.finditer(code):
            yield lineno, match.group(1)


def rust_dispatches(source):
    code = _RUST_STR_RE.sub('""', source)
    code = re.sub(r'//[^\n]*|/\*.*?\*/', lambda m: '\n' * m.group().count('\n'), code, flags=re.S)
    for statement in re.finditer(r'[^;{}]+', code):
        expr = statement.group()
        fixed = re.findall(r'\b(\w+)\s*(?:==|!=)\s*\d+', expr)
        if (re.search(r'\b(?:if|match|while)\b|==|!=', expr)
                and (set(re.findall(r'\b\w+\b', expr)) & (_IDENTITY | _LAYER)
                     or len(set(fixed) & _GEOMETRY) >= 2)):
            yield code.count('\n', 0, statement.start() + len(expr) - len(expr.lstrip())) + 1, expr.strip()


def _template_trees(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and '\n' in node.value:
            text = node.value
            if not (('def ' in text or 'class ' in text) and 'import ' in text):
                continue
            sanitized = text.replace('{{', '{').replace('}}', '}')
            sanitized = re.sub(r'\{[A-Za-z_][A-Za-z0-9_!.:\[\]]*\}', '__tpl__', sanitized)
            try:
                yield node.lineno, ast.parse(sanitized)
            except SyntaxError:
                continue


def main():
    names = arch_names()
    ordered = sorted(names, key=len, reverse=True)
    family = re.compile(r'(?:^|[-_/.])(?:' + '|'.join(map(re.escape, ordered)) + r')(?:$|[-_/.0-9]|forcausallm|model)')
    hits = []
    py_files = sorted(PACKAGE.rglob('*.py'))
    rs_files = sorted(RUST_SRC.rglob('*.rs')) if RUST_SRC.is_dir() else []
    for path in py_files:
        tree = ast.parse(path.read_text())
        for line, value in dispatches(tree):
            hits.append((str(path.relative_to(ROOT)), line, value))
        for line, value in literals(tree):
            text = value.strip().lower()
            if family.search(text):
                hits.append((str(path.relative_to(ROOT)), line, value))
        for base_line, sub_tree in _template_trees(tree):
            for line, value in dispatches(sub_tree):
                hits.append((str(path.relative_to(ROOT)), base_line + line - 1, f'template:{value}'))
            for line, value in literals(sub_tree):
                text = value.strip().lower()
                if family.search(text):
                    hits.append((str(path.relative_to(ROOT)), base_line + line - 1, f'template:{value}'))
    for path in rs_files:
        for line, code in rust_dispatches(path.read_text()):
            hits.append((str(path.relative_to(ROOT)), line, code))
        for line, value in rust_literals(path):
            text = value.strip().lower()
            if family.search(text):
                hits.append((str(path.relative_to(ROOT)), line, value))
    for path, line, value in hits:
        print('%s:%d %r' % (path, line, value))
    print(json.dumps(dict(files=len(py_files) + len(rs_files), names=len(names),
                          hits=len(hits), scope='family literals and identity or configuration dispatch heuristics',
                          template_equivalence_checked=False), ensure_ascii=False))
    return 1 if hits else 0

if __name__ == '__main__':
    sys.exit(main())
