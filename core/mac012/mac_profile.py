from __future__ import annotations
import os
import shutil
import subprocess
import sys
from pathlib import Path
CLASHAI = Path(__file__).resolve().parents[1]
REPO = CLASHAI / 'ref-cr-native-sandbox'
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from native_core import mumu_live_protocol as protocol
VERSION_CODE = 160635001
LIBG_SHA256 = 'efe6f02c186a16b69b93cd9ae8daa230b823e41891c9a666db1732c4ddcb4fb9'
MANAGER_RVA = 28819984
ROOT_CONTEXT_OFFSET = 40
BUILDS = {160635001: {'sha256': 'efe6f02c186a16b69b93cd9ae8daa230b823e41891c9a666db1732c4ddcb4fb9', 'manager_rva': 28819984, 'shift': 0, 'player_chain': None}, 160635009: {'sha256': '11ead3917a9ce05ba62e5c913e845108e041219165ba30b1ac641dfdd41d2016', 'manager_rva': 28814800, 'shift': -5120, 'player_chain': None}, 160635010: {'sha256': 'c4e6f272429933784f42a7537ce44f8f58cd813d879679bc216ec226a05486cd', 'manager_rva': 28814704, 'shift': -5216, 'player_chain': None, 'x86_64': {'sha256': '03669ed7d50c81627262ed846f3d45e85a5a02c480219979a64d48c7fb3a2a77', 'manager_rva': 29624480, 'vtables': (28426672, 28427032, 28402336, 28246088, 28247240)}}, 160635013: {'sha256': '29520171817babf1d5394932c8d4248515c86afd5285b8b146924c8724550c6d', 'manager_rva': 28814944, 'shift': -4976, 'player_chain': None, 'x86_64': {'sha256': '1a664d54774b7c137a3ddd4c4e1ace4bc0213a254cfa85847f54d17201ac1f3a', 'manager_rva': 29624736, 'vtables': (28426928, 28427288, 28402592, 28246344, 28247496)}}, 172612006: {'sha256': 'ca7de24a4ccddd46565d6c6faa5e2273d4a133e083d96227e5266db9511db5c9', 'manager_rva': 30521888, 'shift': 0, 'player_chain': None, 'layout': '172612006', 'vtables': (29269088, 29269448, 29239984, 29062816, 29063968), 'x86_64': {'sha256': 'c5f2c9a30af6bf9b023d9c3dff9fdbc344c6864f47e0a951b17b7a3f3caacd0e', 'manager_rva': 31333496, 'vtables': (30093576, 30093936, 30064472, 29887304, 29888456)}}}
BUILDS_PENDING = {}
if os.environ.get('CLASHAI_PENDING_BUILDS') == '1':
    BUILDS = {**BUILDS, **BUILDS_PENDING}
ABI = 'arm64-v8a'
LIBG_LAYOUT = None
LIBG_VTABLES = None
PLAYER_CHAIN = None
GAME = os.environ.get('CR_GAME', 'official')
PACKAGE = 'altroyale.rel.free' if GAME == 'alt' else 'com.supercell.clashroyale'
LIBG_SHIFT = 4096 if GAME == 'alt' else 0
if GAME == 'alt':
    LIBG_SHA256 = '0b580222e5a3502cf153bb5e6297ec32d2b154b605b777c74873dd75722e4eaa'
    MANAGER_RVA += LIBG_SHIFT
WINDOWS = sys.platform == 'win32'
MUMU_ADB = ('C:\\Program Files\\Netease\\MuMuPlayer-12.0\\shell\\adb.exe', 'C:\\Program Files\\Netease\\MuMu Player 12\\shell\\adb.exe', 'C:\\Program Files\\Netease\\MuMuPlayer-12.0\\nx_main\\adb.exe')
MAC_MUMU_ADB = ('/Applications/MuMuPlayer Pro.app/Contents/MacOS/MuMu Android Device.app/Contents/MacOS/tools/adb', str(Path.home() / 'mumu/MuMuPlayer Pro.app/Contents/MacOS/MuMu Android Device.app/Contents/MacOS/tools/adb'), '/Applications/MuMuPlayer.app/Contents/MacOS/MuMuEmulator.app/Contents/MacOS/tools/adb')

def _default_adb() -> str:
    if not WINDOWS:
        for path in MAC_MUMU_ADB:
            if Path(path).is_file():
                return path
        return str(Path.home() / 'Library/Android/sdk/platform-tools/adb')
    for path in (*MUMU_ADB, shutil.which('adb') or ''):
        if path and Path(path).is_file():
            return path
    return 'adb'
SERIAL = os.environ.get('CR_MUMU_SERIAL', '127.0.0.1:16384' if WINDOWS else '127.0.0.1:5555')
ADB = Path(os.environ.get('CR_MUMU_ADB', _default_adb()))
READER = CLASHAI / 'build' / ('winport/x86_64/live_sampler_tbi' if WINDOWS else 'live_sampler_tbi')
if os.environ.get('CR_GAME') == 'alt':
    READER = CLASHAI / 'build' / 'live_sampler_tbi_alt'
LOG_ROOT = CLASHAI / 'artifacts'
if os.environ.get('CR_GAME') == 'alt':
    LOG_ROOT = CLASHAI / 'artifacts' / 'alt'
_root_mode = None

def root_mode(adb=None, serial=None) -> str:
    global _root_mode
    if _root_mode is None:

        def uid(*args):
            try:
                return subprocess.run([str(adb or ADB), '-s', serial or SERIAL, *args], capture_output=True, text=True, timeout=15).stdout
            except (OSError, subprocess.SubprocessError):
                return ''
        if 'uid=0' not in uid('shell', 'id'):
            uid('root')
            subprocess.run([str(adb or ADB), 'connect', serial or SERIAL], capture_output=True, timeout=15)
        _root_mode = 'adbd' if 'uid=0' in uid('shell', 'id') else 'su'
    return _root_mode

def _root_command(command: str) -> str:
    import shlex
    if LIBG_SHIFT:
        command = f'CLASHAI_LIBG_SHIFT={LIBG_SHIFT:#x} ' + command
    if LIBG_LAYOUT:
        command = f'CLASHAI_LAYOUT={LIBG_LAYOUT} ' + command
    if LIBG_VTABLES:
        command = 'CLASHAI_LIBG_VTABLES=' + ','.join((f'{v:x}' for v in LIBG_VTABLES)) + ' ' + command
    return command if root_mode() == 'adbd' else 'su -c ' + shlex.quote(command)
_su_works = None

def root_shell(command: str, adb=None, serial=None) -> str:
    global _su_works
    import shlex
    if root_mode(adb, serial) == 'adbd':
        return command
    if _su_works is None:
        try:
            _su_works = 'uid=0' in subprocess.run([str(adb or ADB), '-s', serial or SERIAL, 'shell', 'su -c id'], capture_output=True, text=True, timeout=15).stdout
        except (OSError, subprocess.SubprocessError):
            _su_works = False
    return 'su -c ' + shlex.quote(command) if _su_works else command

def _verify_runtime_package(adb, serial):
    import inspect
    import textwrap
    source = textwrap.dedent(inspect.getsource(_official_verify)).replace('com.supercell.clashroyale', PACKAGE)
    space = dict(vars(protocol))
    exec(compile(source, protocol.__file__, 'exec'), space)
    return space['verify_runtime'](adb, serial)
_official_verify = protocol.verify_runtime

def installed_abi(adb=None, serial=None) -> str:
    import re
    try:
        out = subprocess.run([str(adb or ADB), '-s', serial or SERIAL, 'shell', 'dumpsys', 'package', PACKAGE], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return 'arm64-v8a'
    found = re.search('primaryCpuAbi=(\\S+)', out)
    return found.group(1) if found else 'arm64-v8a'

def installed_version(adb=None, serial=None) -> int | None:
    import re
    try:
        out = subprocess.run([str(adb or ADB), '-s', serial or SERIAL, 'shell', 'dumpsys', 'package', PACKAGE], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search('versionCode=(\\d+)', out)
    return int(found.group(1)) if found else None

def select_build(version: int | None, abi: str | None=None) -> str:
    global VERSION_CODE, LIBG_SHA256, MANAGER_RVA, LIBG_SHIFT, ABI, LIBG_VTABLES, PLAYER_CHAIN, LIBG_LAYOUT
    abi = abi or ABI
    if GAME == 'alt' or version is None or (version == VERSION_CODE and abi == ABI):
        return ''
    build = BUILDS.get(int(version))
    if build is None:
        return f"build {version} is not one the reader knows ({', '.join(map(str, BUILDS))})"
    if abi == 'x86_64':
        code = build.get('x86_64')
        if not code:
            return f'build {version}: its x86_64 game code is not mapped yet (only arm64)'
        VERSION_CODE, LIBG_SHA256, MANAGER_RVA = (int(version), code['sha256'], code['manager_rva'])
        LIBG_SHIFT, LIBG_VTABLES, ABI, PLAYER_CHAIN = (0, tuple(code['vtables']), 'x86_64', None)
        LIBG_LAYOUT = build.get('layout')
        protocol.VERSION_CODE, protocol.LIBG_SHA256, protocol.MANAGER_RVA = (VERSION_CODE, LIBG_SHA256, MANAGER_RVA)
        return ''
    ABI, LIBG_VTABLES = ('arm64-v8a', tuple(build['vtables']) if build.get('vtables') else None)
    LIBG_LAYOUT = build.get('layout')
    if build['manager_rva'] is None:
        return f'build {version}: its manager address is not found yet (in a battle: find_manager PID on the device; mac_profile.BUILDS)'
    VERSION_CODE, LIBG_SHA256 = (int(version), build['sha256'])
    MANAGER_RVA, LIBG_SHIFT = (build['manager_rva'], build.get('shift') or 0)
    PLAYER_CHAIN = build.get('player_chain')
    protocol.VERSION_CODE, protocol.LIBG_SHA256, protocol.MANAGER_RVA = (VERSION_CODE, LIBG_SHA256, MANAGER_RVA)
    return ''

def _verify_selecting(verify):

    def verify_runtime(adb, serial):
        why = select_build(installed_version(adb, serial), installed_abi(adb, serial))
        if why:
            print(f'mac_profile: {why}', file=sys.stderr)
        return (_verify_x86_64 if ABI == 'x86_64' else verify)(adb, serial)
    return verify_runtime

def _verify_x86_64(adb, serial):
    import inspect
    import textwrap
    source = textwrap.dedent(inspect.getsource(_official_verify))
    for old, new in (('primaryCpuAbi=arm64-v8a', 'primaryCpuAbi=x86_64'), ("'/lib/arm64/libg.so'", "'/lib/x86_64/libg.so'"), ("'abi': 'arm64-v8a'", "'abi': 'x86_64'")):
        if old not in source:
            raise RuntimeError(f'x86_64 check: the device check changed ({old!r} not found): not reading')
        source = source.replace(old, new)
    space = dict(vars(protocol))
    exec(compile(source, protocol.__file__, 'exec'), space)
    return space['verify_runtime'](adb, serial)

def apply() -> dict:
    protocol.VERSION_CODE = VERSION_CODE
    protocol.LIBG_SHA256 = LIBG_SHA256
    protocol.MANAGER_RVA = MANAGER_RVA
    protocol.ROOT_CONTEXT_OFFSET = ROOT_CONTEXT_OFFSET
    protocol.DEFAULT_ADB = ADB
    protocol.DEFAULT_SERIAL = SERIAL
    protocol.DEFAULT_READER = READER
    protocol.DEFAULT_LOG_ROOT = LOG_ROOT
    protocol.root_command = _root_command
    if GAME == 'alt':
        protocol.verify_runtime = _verify_runtime_package
        protocol.REMOTE_READER = '/data/local/tmp/mumu-live-reader-alt'
    else:
        select_build(installed_version(), installed_abi())
        if not getattr(protocol.verify_runtime, '_selects_build', False):
            protocol.verify_runtime = _verify_selecting(protocol.verify_runtime)
            protocol.verify_runtime._selects_build = True
    return {'version_code': VERSION_CODE, 'libg_sha256': LIBG_SHA256, 'manager_rva': hex(MANAGER_RVA), 'serial': SERIAL, 'adb': str(ADB), 'reader': str(READER)}
