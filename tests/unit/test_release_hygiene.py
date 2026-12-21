from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import types
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = ROOT / 'tests'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import hubenv  # noqa: E402
import regression  # noqa: E402
from infergen.backends import sglang as sglang_pkg  # noqa: E402
from infergen.backends.sglang import emit_token as sglang_emit  # noqa: E402


def _dummy_server_args(**overrides):
    base = dict(
        pp_size=1,
        quantization=None,
        revision=None,
        model_impl='auto',
        json_model_override_args='',
        model_path='synthetic/model',
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_sglang_plugin_disabled_and_lazy_exports():
    env = {k: v for k, v in os.environ.items() if k not in ('INFERGEN_SGLANG_ENABLE', 'INFERGEN_SGLANG_STATUS')}
    code = (
        'import sys; '
        'import infergen.backends.sglang as sg; '
        'sg.register(); '
        'assert "torch" not in sys.modules; '
        'assert "infergen.backends.sglang.emit_token" not in sys.modules; '
        'assert len(sg.__all__) == 20; '
        'from infergen.backends.sglang import emit; '
        'from infergen.backends.sglang import emit_graph; '
        'assert callable(emit) and callable(emit_graph)'
    )
    for snippet in (
        code,
        'from infergen.backends.sglang import emit_token; from infergen.backends.sglang import emit_graph; assert callable(emit_graph)',
        'from infergen.backends.sglang import prepare; from infergen.backends.sglang import emit_graph; assert callable(prepare) and callable(emit_graph)',
        (
            'import os, sys, types; '
            'from types import SimpleNamespace; '
            'reg = types.ModuleType("sglang.srt.plugins.hook_registry"); '
            'reg.HookType = SimpleNamespace(AFTER="AFTER"); '
            'reg.HookRegistry = SimpleNamespace(register=lambda *a, **kw: None); '
            'sys.modules.update({"sglang": types.ModuleType("sglang"), "sglang.srt": types.ModuleType("sglang.srt"), '
            '"sglang.srt.plugins": types.ModuleType("sglang.srt.plugins"), "sglang.srt.plugins.hook_registry": reg}); '
            'os.environ["INFERGEN_SGLANG_ENABLE"] = "1"; '
            'import infergen.backends.sglang as sg; '
            'sg.register(); '
            'from infergen.backends.sglang import emit_graph; '
            'assert callable(emit_graph)'
        ),
    ):
        proc = subprocess.run([sys.executable, '-c', snippet], cwd=str(ROOT), env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f'{snippet}: {proc.stderr or proc.stdout}'

    calls = []
    fake_registry = types.ModuleType('sglang.srt.plugins.hook_registry')
    fake_registry.HookType = SimpleNamespace(AFTER='AFTER')
    fake_registry.HookRegistry = SimpleNamespace(register=lambda *a, **kw: calls.append((a, kw)))
    fake_mods = {
        'sglang': types.ModuleType('sglang'),
        'sglang.srt': types.ModuleType('sglang.srt'),
        'sglang.srt.plugins': types.ModuleType('sglang.srt.plugins'),
        'sglang.srt.plugins.hook_registry': fake_registry,
    }
    with mock.patch.dict(sys.modules, fake_mods), mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop('INFERGEN_SGLANG_ENABLE', None)
        os.environ.pop('INFERGEN_SGLANG_STATUS', None)
        sglang_pkg.register()
        assert calls == []
        args = _dummy_server_args(pp_size=2)
        assert sglang_emit.prepare(args) is args

        os.environ['INFERGEN_SGLANG_ENABLE'] = '1'
        sglang_pkg.register()
        assert len(calls) == 1
        assert calls[0][0][0] == 'sglang.srt.server_args.prepare_server_args'


def test_sglang_plugin_enabled_unsupported_fail_closed_fallback_and_log_redaction():
    args = _dummy_server_args(pp_size=2)
    with tempfile.TemporaryDirectory() as tmp:
        status_path = Path(tmp) / 'status.json'
        with mock.patch.dict(
            os.environ,
            {'INFERGEN_SGLANG_ENABLE': '1', 'INFERGEN_SGLANG_STATUS': str(status_path)},
            clear=False,
        ):
            os.environ.pop('INFERGEN_SGLANG_ALLOW_FALLBACK', None)
            try:
                sglang_emit.prepare(args)
            except ValueError:
                pass
            else:
                raise AssertionError('expected ValueError when enabled on unsupported config')
            assert json.loads(status_path.read_text()) == {'emitted': False, 'reason_code': 'ValueError'}

        unwritable_dir = Path(tmp) / 'secret_dir_name'
        unwritable_dir.mkdir()
        records = []

        class _Cap(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        cap = _Cap()
        sglang_emit.logger.addHandler(cap)
        try:
            with mock.patch.dict(
                os.environ,
                {
                    'INFERGEN_SGLANG_ENABLE': '1',
                    'INFERGEN_SGLANG_ALLOW_FALLBACK': '1',
                    'INFERGEN_SGLANG_STATUS': str(unwritable_dir),
                },
                clear=False,
            ):
                assert sglang_emit.prepare(args) is args
        finally:
            sglang_emit.logger.removeHandler(cap)
        joined = '\n'.join(records)
        assert 'IsADirectoryError' in joined
        assert 'secret_dir_name' not in joined


def test_hubenv_redacts_paths_in_stderr_and_checkpoint_identity():
    secret_path = '/private/internal/user/cache'
    buf = io.StringIO()
    with mock.patch.dict(os.environ, {'HF_HOME': f'"{secret_path}"'}, clear=False):
        with redirect_stderr(buf):
            changes = hubenv.normalize_before_hub('unit')
        assert os.environ['HF_HOME'] == secret_path
    assert 'HF_HOME' in changes
    assert 'HF_HOME' in buf.getvalue()
    assert secret_path not in buf.getvalue()
    assert hubenv.checkpoint_identity('/private/dir/model-ckpt') == ('model-ckpt',)
    assert hubenv.checkpoint_identity('./local/secret/ckpt') == ('ckpt',)
    assert hubenv.checkpoint_identity('../secret/ckpt') == ('ckpt',)
    assert hubenv.checkpoint_identity('nested/dir/secret/ckpt') == ('ckpt',)
    assert hubenv.checkpoint_identity('cache/models--org--demo/snapshots/rev123') == ('models--org--demo',)
    assert hubenv.checkpoint_identity('Qwen/Qwen2.5-0.5B') == ('Qwen', 'Qwen2.5-0.5B')
    with tempfile.TemporaryDirectory() as tmp:
        rel_dir = Path(tmp) / 'org' / 'local_ckpt'
        rel_dir.mkdir(parents=True)
        prev = os.getcwd()
        try:
            os.chdir(tmp)
            assert hubenv.checkpoint_identity('org/local_ckpt') == ('local_ckpt',)
        finally:
            os.chdir(prev)


def test_regression_receipt_omits_host_executable_and_abs_output_paths():
    env = regression.environment(jobs=2)
    assert 'host' not in env
    assert 'executable' not in env
    assert 'python' in env
    assert env['jobs'] == 2
    fake_proc = SimpleNamespace(returncode=0, stdout='ok\n', stderr='')
    with mock.patch.object(regression.subprocess, 'run', return_value=fake_proc):
        row = regression.run_one('fake.py', 'fake-out.json', ['--flag', '--output', '/private/abs/dir/fake-out.json'])
    assert row['argv'] == ['--flag', '--output', 'fake-out.json']
    assert 'stdout_tail' not in row and 'stderr_tail' not in row


def test_hf_matrix_snapshot_accounting_is_self_consistent():
    data = json.loads((TESTS_DIR / 'hf-matrix.json').read_text())
    rows = data['rows']
    assert len(rows) == data['denominator']
    assert all(r.get('model_class') != r.get('config_class') for r in rows)
    q = data['quantised_column']
    has_q = [r for r in rows if r.get('quantised')]
    assert len(has_q) == q['attempted']
    assert sum(1 for r in has_q if 'max_rel_error' in r['quantised']) == q['numerically_measured']
    assert sum(1 for r in has_q if r['quantised']['status'] == 'derived') == q['quantised_derived']
    assert sum(1 for r in has_q if r['quantised']['status'] == 'impl-gap') == q['quantised_impl_gap']
    assert sum(1 for r in has_q if r['status'] == r['quantised']['status']) == q['exact_status_match']
    assert sum(1 for r in has_q if r['status'] != r['quantised']['status']) == q['exact_status_differ']
