from __future__ import annotations
import json
import os
import sys
RUNTIME_PYTHON = '/opt/sf/runtime/python'
FIX = 'run with /opt/sf/runtime/python/bin/python (Python 3.11, numpy 1.26.4); the desktop venvs /opt/sf/ai/.venv and /opt/sf/runtime/python-b (Python 3.14) are forbidden for project work'
FORBIDDEN_PYTHON = ((3, 14),)
FORBIDDEN_NUMPY = ('2.0.2',)
SELFTEST_SIZE = 100000

class RuntimeGuardError(RuntimeError):
    pass

def _under(path, root):
    path, root = (os.path.normpath(path), os.path.normpath(root))
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)

def _elision_case(np, dtype):
    a = np.linspace(-7.5, 7.5, SELFTEST_SIZE).astype(dtype)
    b = np.full(SELFTEST_SIZE, 3.0, dtype=dtype)
    keep = a.copy()
    ref = np.empty_like(a)
    np.subtract(keep, b, out=ref)
    ref_abs = np.empty_like(a)
    np.absolute(ref, out=ref_abs)
    ref_clip = np.empty_like(a)
    np.clip(ref, -10, 10, out=ref_clip)
    c = np.abs(a - b)
    after_abs = bool(np.array_equal(a, keep))
    d = np.clip(a - b, -10, 10)
    after_clip = bool(np.array_equal(a, keep))
    problems = []
    if not after_abs:
        problems.append(f'{np.dtype(dtype).name}: np.abs(a - b) overwrote a')
    if not after_clip:
        problems.append(f'{np.dtype(dtype).name}: np.clip(a - b, -10, 10) overwrote a')
    if not np.array_equal(c, ref_abs):
        problems.append(f'{np.dtype(dtype).name}: np.abs(a - b) is wrong')
    if not np.array_equal(d, ref_clip):
        problems.append(f'{np.dtype(dtype).name}: np.clip(a - b, -10, 10) is wrong')
    return problems

def _v6_case(np):
    a = np.ones(SELFTEST_SIZE)
    b = np.full(SELFTEST_SIZE, 3.0)
    c = np.abs(a - b)
    if a[0] != 1.0 or c[0] != 2.0:
        return ['float64: v6 self-test np.abs(ones - 3) failed (a[0]=%r, c[0]=%r)' % (float(a[0]), float(c[0]))]
    return []

def numpy_selftest(np):
    problems = _v6_case(np)
    for dtype in (np.float32, np.float64):
        problems += _elision_case(np, dtype)
    return problems

def _version_tuple(version_info):
    return tuple((int(x) for x in tuple(version_info)[:3]))

def check(*, executable=None, version_info=None, numpy_module=None, runtime_python=RUNTIME_PYTHON):
    executable = sys.executable if executable is None else executable
    version = _version_tuple(sys.version_info if version_info is None else version_info)
    problems = []
    if version[:2] in FORBIDDEN_PYTHON:
        problems.append(f"Python {'.'.join(map(str, version))} is forbidden (numpy temporary-elision corruption)")
    real = os.path.realpath(executable) if executable else ''
    if not real or not (_under(real, runtime_python) or _under(real, os.path.realpath(runtime_python))):
        problems.append(f'interpreter {executable!r} (realpath {real!r}) is not under {runtime_python}')
    if numpy_module is None:
        try:
            import numpy as numpy_module
        except ImportError as error:
            problems.append(f'numpy is not importable: {error}')
            numpy_module = None
    np_version = getattr(numpy_module, '__version__', None) if numpy_module is not None else None
    if np_version in FORBIDDEN_NUMPY:
        problems.append(f'numpy {np_version} is forbidden (temporary-elision corruption)')
    if numpy_module is not None:
        try:
            problems += numpy_selftest(numpy_module)
        except Exception as error:
            problems.append(f'numpy self-test raised {type(error).__name__}: {error}')
    if problems:
        raise RuntimeGuardError('v7 runtime guard refused this interpreter: ' + '; '.join(problems) + '. Fix: ' + FIX)
    return {'python': '.'.join(map(str, version)), 'executable': real, 'numpy': np_version}

def main(argv=None):
    try:
        report = check()
    except RuntimeGuardError as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps({'ok': True, **report}, sort_keys=True))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
