#!/usr/bin/env python3
"""Fast AST check for undefined free globals across infergen/ submodules.

Designed to catch missing cross-module imports immediately after refactoring splits.
"""
from __future__ import annotations

import ast
import builtins
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "infergen"
BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__all__"}


def _collect_top_defs(stmts: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == "*":
                    names.add("*")
                else:
                    names.add(a.asname or a.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            names.add(sub.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            for sub in ast.walk(node.target):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    names.add(sub.id)
            names |= _collect_top_defs(node.body) | _collect_top_defs(node.orelse)
        elif isinstance(node, ast.While):
            names |= _collect_top_defs(node.body) | _collect_top_defs(node.orelse)
        elif isinstance(node, (ast.If, ast.With, ast.AsyncWith, ast.Try)):
            if isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        for sub in ast.walk(item.optional_vars):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                names.add(sub.id)
            names |= _collect_top_defs(node.body)
            names |= _collect_top_defs(getattr(node, "orelse", []))
            names |= _collect_top_defs(getattr(node, "finalbody", []))
            for h in getattr(node, "handlers", []):
                if h.name:
                    names.add(h.name)
                names |= _collect_top_defs(h.body)
    return names


def _collect_direct_locals(stmts: list[ast.stmt]) -> set[str]:
    locs: set[str] = set()
    def _walk_expr(expr: ast.AST | None) -> None:
        if expr is None or isinstance(expr, ast.Lambda):
            return
        if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
            locs.add(expr.target.id)
        for child in ast.iter_child_nodes(expr):
            _walk_expr(child)
    def _walk_stmts(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                locs.add(node.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    locs.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    locs.add(a.asname or a.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                            locs.add(sub.id)
                _walk_expr(node.value)
            elif isinstance(node, ast.Delete):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        locs.add(t.id)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                for sub in ast.walk(node.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        locs.add(sub.id)
                _walk_expr(node.iter)
                _walk_stmts(node.body)
                _walk_stmts(node.orelse)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    _walk_expr(item.context_expr)
                    if item.optional_vars is not None:
                        for sub in ast.walk(item.optional_vars):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                locs.add(sub.id)
                _walk_stmts(node.body)
            elif isinstance(node, (ast.If, ast.While)):
                _walk_expr(node.test)
                _walk_stmts(node.body)
                _walk_stmts(node.orelse)
            elif isinstance(node, ast.Try):
                _walk_stmts(node.body)
                _walk_stmts(node.orelse)
                _walk_stmts(node.finalbody)
                for h in node.handlers:
                    if h.name:
                        locs.add(h.name)
                    _walk_stmts(h.body)
            else:
                for child in ast.iter_child_nodes(node):
                    _walk_expr(child)
    _walk_stmts(stmts)
    return locs


def _fn_arg_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def check_file(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    top_defs = BUILTINS | _collect_top_defs(tree.body)
    issues: list[str] = []
    rel = path.resolve().relative_to(REPO_ROOT)
    if "*" in top_defs:
        issues.append(f"{rel}:1: wildcard import '*' is disallowed under infergen/")
        return issues

    def _check_expr(expr: ast.AST | None, scope_label: str, env: set[str], seen: set[str]) -> None:
        if expr is None:
            return
        if isinstance(expr, ast.Name) and isinstance(expr.ctx, ast.Load):
            if expr.id not in env and expr.id not in seen:
                seen.add(expr.id)
                issues.append(f"{rel}:{expr.lineno}: undefined name '{expr.id}' in {scope_label}")
            return
        if isinstance(expr, ast.Lambda):
            for d in (*expr.args.defaults, *expr.args.kw_defaults):
                _check_expr(d, scope_label, env, seen)
            lam_walrus = {sub.target.id for sub in ast.walk(expr.body)
                          if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name)}
            _check_expr(expr.body, f"{scope_label}.<lambda>", env | _fn_arg_names(expr.args) | lam_walrus, set())
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_env = set(env)
            comp_seen: set[str] = set()
            for sub in ast.walk(expr):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    comp_env.add(sub.target.id)
            for gen in expr.generators:
                _check_expr(gen.iter, scope_label, comp_env, comp_seen)
                for sub in ast.walk(gen.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        comp_env.add(sub.id)
                for cond in gen.ifs:
                    _check_expr(cond, scope_label, comp_env, comp_seen)
            if isinstance(expr, ast.DictComp):
                _check_expr(expr.key, scope_label, comp_env, comp_seen)
                _check_expr(expr.value, scope_label, comp_env, comp_seen)
            else:
                _check_expr(expr.elt, scope_label, comp_env, comp_seen)
            return
        if isinstance(expr, ast.NamedExpr):
            _check_expr(expr.value, scope_label, env, seen)
            return
        for child in ast.iter_child_nodes(expr):
            _check_expr(child, scope_label, env, seen)

    def _check_stmts(stmts: list[ast.stmt], scope_label: str, env: set[str], seen: set[str]) -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    _check_expr(dec, scope_label, env, seen)
                for d in (*node.args.defaults, *node.args.kw_defaults):
                    _check_expr(d, scope_label, env, seen)
                fn_env = env | _fn_arg_names(node.args) | _collect_direct_locals(node.body)
                _check_stmts(node.body, f"{scope_label}.{node.name}" if scope_label else node.name, fn_env, set())
            elif isinstance(node, ast.ClassDef):
                for dec in node.decorator_list:
                    _check_expr(dec, scope_label, env, seen)
                for base in node.bases:
                    _check_expr(base, scope_label, env, seen)
                for kw in node.keywords:
                    _check_expr(kw.value, scope_label, env, seen)
                cls_label = f"{scope_label}.{node.name}" if scope_label else node.name
                cls_body_env = env | _collect_top_defs(node.body)
                for member in node.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for dec in member.decorator_list:
                            _check_expr(dec, cls_label, cls_body_env, set())
                        for d in (*member.args.defaults, *member.args.kw_defaults):
                            _check_expr(d, cls_label, cls_body_env, set())
                        fn_env = env | _fn_arg_names(member.args) | _collect_direct_locals(member.body)
                        _check_stmts(member.body, f"{cls_label}.{member.name}", fn_env, set())
                    else:
                        _check_stmts([member], cls_label, cls_body_env, set())
            elif isinstance(node, (ast.If, ast.While)):
                _check_expr(node.test, scope_label, env, seen)
                _check_stmts(node.body, scope_label, env, seen)
                _check_stmts(node.orelse, scope_label, env, seen)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                _check_expr(node.iter, scope_label, env, seen)
                _check_stmts(node.body, scope_label, env, seen)
                _check_stmts(node.orelse, scope_label, env, seen)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    _check_expr(item.context_expr, scope_label, env, seen)
                _check_stmts(node.body, scope_label, env, seen)
            elif isinstance(node, ast.Try):
                _check_stmts(node.body, scope_label, env, seen)
                for h in node.handlers:
                    _check_expr(h.type, scope_label, env, seen)
                    _check_stmts(h.body, scope_label, env, seen)
                _check_stmts(node.orelse, scope_label, env, seen)
                _check_stmts(node.finalbody, scope_label, env, seen)
            elif isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Pass, ast.Break, ast.Continue)):
                continue
            elif isinstance(node, ast.AnnAssign):
                _check_expr(node.value, scope_label, env, seen)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if not isinstance(t, ast.Name):
                        _check_expr(t, scope_label, env, seen)
                _check_expr(node.value, scope_label, env, seen)
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Name):
                    if node.target.id not in env and node.target.id not in seen:
                        seen.add(node.target.id)
                        issues.append(f"{rel}:{node.target.lineno}: undefined name '{node.target.id}' in {scope_label}")
                else:
                    _check_expr(node.target, scope_label, env, seen)
                _check_expr(node.value, scope_label, env, seen)
            else:
                for child in ast.iter_child_nodes(node):
                    _check_expr(child, scope_label, env, seen)

    _check_stmts(tree.body, "<module>", top_defs, set())
    return issues


def main() -> int:
    raw = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else [PKG_ROOT]
    targets: list[Path] = []
    for p in raw:
        if p.is_dir():
            targets.extend(sorted(p.rglob("*.py")))
        else:
            targets.append(p)
    all_issues: list[str] = []
    checked = 0
    for path in targets:
        if "__pycache__" in path.parts:
            continue
        checked += 1
        all_issues.extend(check_file(path))
    if all_issues:
        print(f"[FAIL] undefined_names: {len(all_issues)} issue(s):", file=sys.stderr)
        for item in all_issues:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"[OK] undefined_names: {checked} files checked, 0 undefined globals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
