import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
PACKAGE = SOURCE / 'infergen'

def load_declared():
    namespace = {}
    exec(compile((PACKAGE / '__init__.py').read_text(), str(PACKAGE / '__init__.py'), 'exec'),
         namespace)
    return list(namespace['__all__'])

def _all_subpackages():
    pkgs = []
    for init in sorted(PACKAGE.rglob('__init__.py')):
        if '__pycache__' in init.parts:
            continue
        rel = init.parent.relative_to(SOURCE)
        pkgs.append('.'.join(rel.parts))
    return pkgs


def import_elsewhere(declared, subpackages):
    script = (
        'import importlib, sys\n'
        f'sys.path.insert(0, {str(SOURCE)!r})\n'
        'import infergen\n'
        f'for name in {declared!r}:\n'
        '    importlib.import_module("infergen." + name)\n'
        f'for pkg in {subpackages!r}:\n'
        '    importlib.import_module(pkg)\n'
        'print(len(infergen.__all__))\n'
    )
    completed = subprocess.run([sys.executable, '-I', '-c', script], cwd='/tmp',
                               capture_output=True, text=True, timeout=600)
    return completed.returncode, (completed.stdout.strip().splitlines() or [''])[-1], \
        completed.stderr.strip().splitlines()[-1:] or []

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    declared = load_declared()
    on_disk = sorted(
        [path.stem for path in PACKAGE.glob('*.py') if path.stem != '__init__']
        + [path.name for path in PACKAGE.iterdir()
           if path.is_dir() and (path / '__init__.py').is_file()])
    missing_init = sorted(
        str(d.relative_to(SOURCE))
        for d in PACKAGE.rglob('*')
        if d.is_dir() and '__pycache__' not in d.parts and not (d / '__init__.py').is_file()
    )
    subpackages = _all_subpackages()
    checks = []

    def check(name, ok, detail):
        checks.append({'check': name, 'passed': bool(ok), 'detail': detail})

    check('no_duplicate_names', len(declared) == len(set(declared)),
          sorted({n for n in declared if declared.count(n) > 1}))
    missing = sorted(set(declared) - set(on_disk))
    check('declared_modules_exist', not missing, missing)
    unlisted = sorted(set(on_disk) - set(declared))
    check('on_disk_modules_declared', not unlisted, unlisted)
    check('no_missing_init_py', not missing_init, missing_init)
    code, count, tail = import_elsewhere(declared, subpackages)
    count_ok = count.isdigit() and int(count) == len(declared)
    check('imports_outside_repository', code == 0 and count_ok,
          {'exit': code, 'declared': count, 'expected': len(declared), 'subpackages': len(subpackages), 'stderr_tail': tail})

    failures = [entry for entry in checks if not entry['passed']]
    record = {'passed': len(checks) - len(failures), 'case_count': len(checks),
              'declared': len(declared), 'on_disk': len(on_disk), 'checks': checks,
              'failures': [entry['check'] for entry in failures]}
    if args.output:
        Path(args.output).write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'passed': record['passed'], 'case_count': record['case_count'],
                      'failures': record['failures']}, indent=2))
    return 0 if not failures else 1

if __name__ == '__main__':
    sys.exit(main())
