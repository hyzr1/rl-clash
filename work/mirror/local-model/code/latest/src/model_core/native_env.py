from __future__ import annotations
import base64
import binascii
import collections.abc as cabc
import hashlib
import json
import os
import queue
import re
import shlex
import subprocess
import threading
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence
from .headless import NATIVE_ACTIONS, NATIVE_ATTESTATION, NATIVE_ATTESTATION_SCHEMA, NATIVE_DRIVER, NATIVE_LIBG_IMAGE, NATIVE_LIBG_SHA256
DEFAULT_LIBCXX = 'work/native-runtime-followup/libc++_shared.so'
DEFAULT_ASSETS_ROOT = 'files/assets'
TRANSPORT_SSH = 'ssh-jsonl'
TRANSPORT_LOCAL = 'subprocess-jsonl'
GRID_X = 18
GRID_Y = 32
TOWERS = (('blue_king', 0, 'king'), ('blue_left', 0, 'princess'), ('blue_right', 0, 'princess'), ('red_king', 1, 'king'), ('red_left', 1, 'princess'), ('red_right', 1, 'princess'))
_FAULT_RE = re.compile('base\\+(0x[0-9a-fA-F]+)')
_SIGNAL_RE = re.compile('(?:z932fcb|sig=)\\s*(\\d+)')

class NativeEnvError(RuntimeError):
    code = 'native_env_error'

    def __init__(self, message: str, *, code: str | None=None, detail: str | None=None) -> None:
        super().__init__(message)
        if code:
            self.code = code
        self.detail = detail

    @property
    def token(self) -> str:
        if self.code == 'driver_crashed' and self.detail:
            return f'driver_crashed@{self.detail}'
        if self.code in {'protocol_error', 'timeout'} and self.detail:
            return f'{self.code}: {self.detail}'
        return self.code

    def to_dict(self) -> dict[str, Any]:
        return {'code': self.code, 'token': self.token, 'detail': self.detail, 'message': str(self)}

class NativeEngineNotReady(NativeEnvError):
    code = 'engine_not_ready'

class NativeDriverError(NativeEnvError):
    code = 'driver_error'

class NativeDriverCrash(NativeDriverError):
    code = 'driver_crashed'

class NativeProtocolError(NativeEnvError):
    code = 'protocol_error'

class NativeTimeoutError(NativeEnvError):
    code = 'timeout'

class NativeEpisodeDone(NativeEnvError):
    code = 'episode_done'

def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str) and re.fullmatch('-?\\d+', value.strip() or 'x'):
        return int(value)
    return None
_FLOAT_RE = re.compile('[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?')

def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and _FLOAT_RE.fullmatch(value.strip() or 'x'):
        return float(value)
    return None

def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in {'true', 'false'}:
        return value.strip().lower() == 'true'
    return None

def _first_int(source: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = _as_int(source.get(key))
        if value is not None:
            return value
    return None

def _first_float(source: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = _as_float(source.get(key))
        if value is not None:
            return value
    return None

def _first_bool(source: Mapping[str, Any], *keys: str) -> bool | None:
    for key in keys:
        value = _as_bool(source.get(key))
        if value is not None:
            return value
    return None

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def _relative(path: str | Path) -> str:
    text = str(path).strip()
    while text.startswith('./'):
        text = text[2:]
    return text

class _JsonlTransport:

    def __init__(self, argv: Sequence[str], *, cwd: str | None=None, timeout: float=120.0, label: str='native-libg', stderr_keep: int=200) -> None:
        self.argv = [str(item) for item in argv]
        self.timeout = float(timeout)
        self.label = label
        self.dead = False
        self._seq = 0
        try:
            self._proc = subprocess.Popen(self.argv, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, encoding='utf-8', errors='replace')
        except (OSError, ValueError) as exc:
            raise NativeEngineNotReady(f'z8d3852 {label} z4ebcec{exc}', code='driver_missing', detail=f'{type(exc).__name__}: {exc}') from exc
        self._lines: 'queue.Queue[str | None]' = queue.Queue()
        self._stderr: 'deque[str]' = deque(maxlen=stderr_keep)
        self._threads = [threading.Thread(target=self._pump, args=('stdout',), name=f'{label}-stdout', daemon=True), threading.Thread(target=self._pump, args=('stderr',), name=f'{label}-stderr', daemon=True)]
        for thread in self._threads:
            thread.start()

    def _pump(self, which: str) -> None:
        stream = self._proc.stdout if which == 'stdout' else self._proc.stderr
        if stream is None:
            if which == 'stdout':
                self._lines.put(None)
            return
        try:
            for line in stream:
                text = line.rstrip('\r\n')
                if which == 'stdout':
                    self._lines.put(text)
                elif text:
                    self._stderr.append(text)
        except (OSError, ValueError) as exc:
            self._stderr.append(f'[transport] {which} zded850{type(exc).__name__}: {exc}')
        finally:
            if which == 'stdout':
                self._lines.put(None)

    def stderr_tail(self, count: int=12) -> list[str]:
        return list(self._stderr)[-count:]

    @property
    def pid(self) -> int | None:
        return None if self._proc is None else self._proc.pid

    def request(self, op: str, payload: Mapping[str, Any] | None=None) -> dict[str, Any]:
        if self.dead:
            raise NativeDriverCrash(f'{self.label} z762eadop={op}zfa354c')
        self._seq += 1
        line = json.dumps({'op': op, 'seq': self._seq, 'payload': dict(payload or {})}, ensure_ascii=False, separators=(',', ':'))
        try:
            assert self._proc.stdin is not None
            self._proc.stdin.write(line + '\n')
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            self.dead = True
            raise self._crash(op, f'z175113{type(exc).__name__}: {exc}') from exc
        try:
            raw = self._lines.get(timeout=self.timeout)
        except queue.Empty:
            self.dead = True
            self._reap()
            raise NativeTimeoutError(f'{self.label} z686b70 {self.timeout:g}s z6711e4 op={op}z2afc6d', detail=f'op={op} timeout={self.timeout:g}s') from None
        if raw is None:
            self.dead = True
            raise self._crash(op, 'z1439d7')
        try:
            response = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise NativeProtocolError(f'{self.label} z02b83e op={op} z111b61 JSONz570462{raw[:200]!r}', detail=f'non_json: {raw[:80]!r}') from exc
        if not isinstance(response, Mapping):
            raise NativeProtocolError(f'{self.label} z02b83e op={op} z2f53a0{raw[:200]!r}', detail=f'non_object: {type(response).__name__}')
        ok = response.get('ok')
        if not isinstance(ok, bool):
            raise NativeProtocolError(f'{self.label} z02b83e op={op} zd410fc ok za9d5fc{raw[:200]!r}', detail='missing_ok')
        if not ok:
            raise self._failure(op, dict(response))
        result = response.get('result')
        if not isinstance(result, Mapping):
            raise NativeProtocolError(f'{self.label} z02b83e op={op} zbe3058 ok=true z2ef546 result z604c44{raw[:200]!r}', detail='missing_result')
        return dict(result)

    def _failure(self, op: str, response: Mapping[str, Any]) -> NativeEnvError:
        code = str(response.get('error') or 'driver_error')
        message = str(response.get('message') or '')
        fault_text = ' '.join([message, str(response.get('last_fault') or ''), json.dumps(response.get('state') or {}, ensure_ascii=False)])
        fault = _FAULT_RE.search(fault_text)
        signal = _SIGNAL_RE.search(fault_text)
        crashed = 'crash' in code.lower() or fault is not None or response.get('gregs') is not None
        if crashed:
            address = f'base+{fault.group(1)}' if fault else 'unknown'
            head = f'{self.label} z686b70 op={op} z389407{code}zfa354c'
            head += f'z570462signal {signal.group(1)} @ {address}' if signal else f'z570462{address}'
            if message:
                head += f'z8b22b9{message}'
            return NativeDriverCrash(head, code='driver_crashed', detail=address)
        return NativeDriverError(f'{self.label} z03e210 op={op}z570462{code}' + (f'z570462{message}' if message else ''), code=code, detail=f'{code}: {message}' if message else code)

    def _crash(self, op: str, why: str) -> NativeDriverCrash:
        message = f'{self.label} z686b70 op={op} z045ed3{why}'
        tail = ' | '.join(self.stderr_tail(6))
        if tail:
            message += f'z517067stderr: {tail}zfa354c'
        return NativeDriverCrash(message, code='driver_crashed', detail=f'stream_closed@{op}')

    def _reap(self) -> None:
        proc = self._proc
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    def close(self) -> dict[str, Any]:
        result: dict[str, Any] = {'closed': False}
        if not self.dead:
            try:
                result = dict(self.request('close', {}))
                result['closed'] = True
            except NativeEnvError as exc:
                result = {'closed': False, 'note': exc.token}
        self.dead = True
        self._reap()
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except (OSError, ValueError) as exc:
                result.setdefault('close_errors', []).append(f'{type(exc).__name__}: {exc}')
        return result

class NativeBattleEnv:
    backend = 'native-libg'
    offline_data_harness = False

    def __init__(self, *, host: str='fnos', remote_root: str='/opt/sf', local: bool=False, image: str | Path | None=None, timeout: float=120, driver: str | Path | None=None, attestation: str | Path | None=None, expected_sha256: str | None=NATIVE_LIBG_SHA256, libcxx: str | Path | None=DEFAULT_LIBCXX, assets_root: str | Path | None=DEFAULT_ASSETS_ROOT, max_ticks: int | None=None, require_admissible: bool=True, observe_team: int=0, ssh: str='ssh') -> None:
        self.host = host
        self.remote_root = str(remote_root).rstrip('/') or '/'
        self.local = bool(local)
        self.transport_mode = TRANSPORT_LOCAL if self.local else TRANSPORT_SSH
        self.timeout = float(timeout)
        self.image = _relative(image if image is not None else NATIVE_LIBG_IMAGE)
        self.driver = _relative(driver if driver is not None else NATIVE_DRIVER)
        self.attestation = _relative(attestation if attestation is not None else NATIVE_ATTESTATION)
        self.expected_sha256 = (expected_sha256 or '').strip().lower() or None
        self.libcxx = _relative(libcxx) if libcxx else None
        self.assets_root = _relative(assets_root) if assets_root else None
        if max_ticks is not None and (isinstance(max_ticks, bool) or not isinstance(max_ticks, int) or max_ticks <= 0):
            raise ValueError('max_ticks z757649 None')
        self.max_ticks = max_ticks
        self.require_admissible = bool(require_admissible)
        if isinstance(observe_team, bool) or observe_team not in (0, 1):
            raise ValueError('observe_team z12c791 0z517067BLUEze753dd 1z517067REDzfa354c')
        self.observe_team = int(observe_team)
        self.ssh = ssh
        self._transport: _JsonlTransport | None = None
        self._facts: dict[str, Any] | None = None
        self._closed = False
        self._admissible: bool | None = None
        self.reset_info: dict[str, Any] = {}
        self._reset_episode_state()

    def __enter__(self) -> 'NativeBattleEnv':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _reset_episode_state(self) -> None:
        self._seen_running = False
        self._done = False
        self._done_source: str | None = None
        self._tick: int | None = None
        self._tick0: int | None = None
        self._last_terminal: dict[str, Any] | None = None

    def _target_path(self, relative: str) -> str:
        if Path(relative).is_absolute():
            return relative
        return f'{self.remote_root}/{relative}'

    def _probe_script(self) -> str:
        return '\n'.join(['set -u', 'printf "root_path:%s\\n" "$1"', 'printf "driver_path:%s\\n" "$2"', 'printf "image_path:%s\\n" "$3"', 'printf "libcxx_path:%s\\n" "$4"', 'printf "assets_path:%s\\n" "$5"', 'printf "attestation_path:%s\\n" "$6"', 'cd "$1" 2>/dev/null || { printf "root:0\\n"; exit 0; }', 'printf "root:1\\n"', 'if [ -x "$2" ]; then printf "driver:1\\n"; else printf "driver:0\\n"; fi', 'if [ -f "$3" ]; then', '  printf "image:1\\n"', '  printf "image_sha:%s\\n" "$( (sha256sum "$3" 2>/dev/null || shasum -a 256 "$3") | cut -d" " -f1)"', 'else', '  printf "image:0\\n"', 'fi', 'if [ -e "$4" ]; then printf "libcxx:1\\n"; else printf "libcxx:0\\n"; fi', 'if [ -d "$5" ]; then printf "assets:1\\n"; else printf "assets:0\\n"; fi', 'if [ -f "$6" ]; then', '  printf "attestation:1\\n"', '  printf "attestation_b64:%s\\n" "$(base64 < "$6" | tr -d "\\n")"', 'else', '  printf "attestation:0\\n"', 'fi', ''])

    def _probe_argv(self) -> list[str]:
        return [self.remote_root, self._target_path(self.driver), self._target_path(self.image), self._target_path(self.libcxx) if self.libcxx else '-', self._target_path(self.assets_root) if self.assets_root else '-', self._target_path(self.attestation)]

    def _read_facts(self) -> dict[str, Any]:
        return self._read_facts_local() if self.local else self._read_facts_ssh()

    def _read_facts_local(self) -> dict[str, Any]:
        root = Path(self.remote_root)
        driver = Path(self._target_path(self.driver))
        image = Path(self._target_path(self.image))
        attestation_path = Path(self._target_path(self.attestation))
        libcxx = Path(self._target_path(self.libcxx)) if self.libcxx else None
        assets = Path(self._target_path(self.assets_root)) if self.assets_root else None
        facts: dict[str, Any] = {'root': str(root), 'root_present': root.is_dir(), 'driver': {'path': str(driver), 'present': driver.is_file() and os.access(str(driver), os.X_OK)}, 'image': {'path': str(image), 'present': image.is_file(), 'sha256': None}, 'libcxx': {'path': None if libcxx is None else str(libcxx), 'present': bool(libcxx is not None and libcxx.exists())}, 'assets_root': {'path': None if assets is None else str(assets), 'present': bool(assets is not None and assets.is_dir())}, 'attestation': {'path': str(attestation_path), 'present': False, 'raw': None, 'error': None}}
        if facts['image']['present']:
            facts['image']['sha256'] = _sha256_file(image)
        if attestation_path.is_file():
            facts['attestation']['present'] = True
            try:
                raw = json.loads(attestation_path.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError) as exc:
                facts['attestation']['error'] = f'{type(exc).__name__}: {exc}'
            else:
                if isinstance(raw, Mapping):
                    facts['attestation']['raw'] = raw
                else:
                    facts['attestation']['error'] = 'attestation manifest is not a JSON object'
        return facts

    def _read_facts_ssh(self) -> dict[str, Any]:
        argv = [self.ssh, '-o', 'BatchMode=yes', '-o', f'ConnectTimeout={max(1, int(min(self.timeout, 30)))}', '-T', self.host, 'sh', '-s', *self._probe_argv()]
        try:
            completed = subprocess.run(argv, input=self._probe_script(), text=True, capture_output=True, timeout=max(self.timeout, 30))
        except FileNotFoundError as exc:
            raise NativeEngineNotReady(f'zf7b3d9 ssh z89dee4{self.ssh}', code='ssh_unavailable', detail=str(exc)) from exc
        except subprocess.TimeoutExpired as exc:
            raise NativeTimeoutError(f'zb5ef40 {self.host}:{self.remote_root} zaf6718{self.timeout:g}szfa354c', detail='probe_timeout') from exc
        if completed.returncode != 0:
            raise NativeEngineNotReady(f"ssh {self.host} z461103exit={completed.returncode}z4b26cc{(completed.stderr or '').strip()[:300]}", code='ssh_unavailable', detail=f'exit={completed.returncode}') from None
        return _parse_probe_output(completed.stdout)

    def _facts_of(self) -> dict[str, Any]:
        if self._facts is None:
            self._facts = self._read_facts()
        return self._facts

    def refresh_backend(self) -> dict[str, Any]:
        if self._closed:
            raise NativeEnvError('zcd4a85 close', code='closed')
        self._facts = None
        return self.describe()

    def describe(self) -> dict[str, Any]:
        facts = self._facts_of()
        image = facts['image']
        libg_sha256 = image.get('sha256')
        attested = _attestation_report(facts.get('attestation') or {}, libg_sha256, actions=NATIVE_ACTIONS, schema=NATIVE_ATTESTATION_SCHEMA)
        driver_present = bool(facts['driver']['present'])
        attested['driver'] = {'path': facts['driver']['path'], 'present': driver_present, 'transport': self.transport_mode}
        sha_ok = self.expected_sha256 is None or libg_sha256 == self.expected_sha256
        admissible = bool(driver_present and image.get('present') and sha_ok and attested['schema_ok'] and attested['libg_sha256_match'] and all(attested['actions'].values()))
        if admissible:
            reason = ''
        elif not facts['root_present']:
            reason = f"z6b362d{facts['root']}"
        elif not driver_present:
            reason = f"native driver missing: {facts['driver']['path']}"
        elif not image.get('present'):
            reason = f"native libg image missing: {image.get('path')}"
        elif not sha_ok:
            reason = f'native libg image sha256 mismatch: z8669fc {libg_sha256}z2e3d3e {self.expected_sha256}'
        else:
            reason = attested['reason'] or 'attestation manifest missing'
        self._admissible = admissible
        return {'backend': self.backend, 'runtime': self.backend, 'manifest_schema': 'cr-native-battle-manifest.v1', 'transport': self.transport_mode, 'host': None if self.local else self.host, 'remote_root': self.remote_root, 'local': self.local, 'image': image.get('path'), 'libg_sha256': libg_sha256, 'expected_libg_sha256': self.expected_sha256, 'driver': {'path': facts['driver']['path'], 'present': driver_present, 'argv': self._driver_argv()}, 'runtime_files': {'libcxx': dict(facts.get('libcxx') or {}), 'assets_root': dict(facts.get('assets_root') or {})}, 'action': list(NATIVE_ACTIONS) + ['close', 'describe'], 'training_admissible': admissible, 'offline_data_harness': False, 'parity_status': 'native_attested' if admissible else 'native_unattested', 'attested': attested, 'reason': reason}

    @property
    def backend_facts(self) -> dict[str, Any]:
        return self.describe()

    def _ensure_startable(self) -> dict[str, Any]:
        described = self.describe()
        facts = self._facts_of()
        where = 'ze8666c' if self.local else f'ssh {self.host}'
        if not facts['root_present']:
            raise NativeEngineNotReady(f"z74b34b{where}z4b26cc{facts['root']}", code='root_missing', detail=facts['root'])
        if not facts['driver']['present']:
            raise NativeEngineNotReady(f"native driver z626ed1{where}z4b26cc{facts['driver']['path']}", code='driver_missing', detail=facts['driver']['path'])
        if not facts['image']['present']:
            raise NativeEngineNotReady(f"native libg z814043{where}z4b26cc{facts['image']['path']}", code='image_missing', detail=facts['image']['path'])
        if self.expected_sha256 and facts['image']['sha256'] != self.expected_sha256:
            raise NativeEngineNotReady(f"ze64cd6 sha256 z93d447 {facts['image']['sha256']}zb7fc52 {self.expected_sha256}", code='image_sha_mismatch', detail=facts['image']['sha256'])
        if self.require_admissible and (not described['training_admissible']):
            raise NativeEngineNotReady(f"native libg z7ee0c2 attestedz22ec89 Python z21d75d{described['reason']}", code='not_attested', detail=described['reason'])
        return described

    def _token(self, relative: str) -> str:
        return relative if Path(relative).is_absolute() else f'./{_relative(relative)}'

    def _driver_tokens(self) -> list[str]:
        facts = self._facts_of()
        tokens = [self._token(self.driver), '--image', self._token(self.image)]
        if self.libcxx and (facts.get('libcxx') or {}).get('present'):
            tokens += ['--libcxx', self._token(self.libcxx)]
        if self.assets_root and (facts.get('assets_root') or {}).get('present'):
            tokens += ['--assets-root', self._token(self.assets_root)]
        tokens.append('--serve')
        return tokens

    def _driver_argv(self) -> list[str]:
        if self.local:
            return self._driver_tokens()
        remote = 'cd ' + shlex.quote(self.remote_root) + ' && exec ' + ' '.join((shlex.quote(token) for token in self._driver_tokens()))
        return [self.ssh, '-o', 'BatchMode=yes', '-o', f'ConnectTimeout={max(1, int(min(self.timeout, 30)))}', '-T', self.host, remote]

    def start(self) -> dict[str, Any]:
        if self._closed:
            raise NativeEnvError('zcd4a85 close', code='closed')
        if self._transport is not None:
            return {'started': False, 'reason': 'already_started'}
        described = self._ensure_startable()
        argv = self._driver_argv()
        self._transport = _JsonlTransport(argv, cwd=self.remote_root if self.local else None, timeout=self.timeout, label=f"native-libg/{('local' if self.local else self.host)}")
        return {'started': True, 'argv': argv, 'training_admissible': described['training_admissible']}

    def _request(self, op: str, payload: Mapping[str, Any] | None=None) -> dict[str, Any]:
        if self._closed:
            raise NativeEnvError('zcd4a85 close', code='closed')
        if self._transport is None:
            self.start()
        assert self._transport is not None
        return self._transport.request(op, payload)

    def reset(self, *, deck_team: Sequence[Any], deck_opponent: Sequence[Any], seed: int | None=None) -> dict[str, Any]:
        if deck_team is None or deck_opponent is None:
            raise ValueError('reset z222438deck_team / deck_opponentzfa354c')
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError('seed z7914f4 None')
        self._facts = None
        described = self._ensure_startable()
        self._reset_episode_state()
        payload: dict[str, Any] = {'mode': 1, 'variant': 0, 'phase': 3, 'decks': {'team': list(deck_team), 'opponent': list(deck_opponent)}}
        if seed is not None:
            payload['seed'] = seed
        self._request('reset', payload)
        observation = self.observe()
        self._tick0 = observation['tick']
        self.reset_info = {'seed': seed, 'seed_applied': False, 'decks_applied': False, 'decks_forwarded': {'team': list(deck_team), 'opponent': list(deck_opponent)}, 'observe_team': self.observe_team, 'training_admissible': described['training_admissible'], 'tick': observation['tick']}
        return observation

    def step(self, actions: Any=None, *, ticks: int=1) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self._closed:
            raise NativeEnvError('zcd4a85 close', code='closed')
        if self._done:
            raise NativeEpisodeDone(f'z1e42b5 donez517067source={self._done_source}z0a7626 reset z95fd8b step')
        if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks <= 0:
            raise ValueError('ticks z9feca9')
        encoded = _encode_actions(actions, self.observe_team)
        payload: dict[str, Any] = {'ticks': ticks}
        if encoded:
            payload['actions'] = encoded
        previous_tick = self._tick
        step_result = self._request('step', payload)
        terminal_state = self.terminal()
        observation = self.observe()
        tick = observation['tick']
        advanced = None if previous_tick is None or tick is None else tick - previous_tick
        done, done_source = self._judge_done()
        observation['terminal']['done'] = done
        observation['terminal']['done_source'] = done_source
        info: dict[str, Any] = {'tick': tick, 'ticks_advanced': advanced, 'episode_ticks': None if self._tick0 is None or tick is None else tick - self._tick0, 'done': done, 'done_source': done_source, 'max_ticks': self.max_ticks, 'reward': 0.0, 'reward_source': 'unavailable', 'actions_forwarded': len(encoded), 'actions_applied': False, 'phase': observation['phase'], 'running': observation['running'], 'elixir_available': observation['availability']['elixir'], 'tower_hp_available': observation['tower_hp_available'], 'training_admissible': observation['training_admissible'], 'native_step': _step_summary(step_result), 'native_terminal': terminal_state, 'backend': self.backend}
        return (observation, 0.0, done, info)

    def observe(self) -> dict[str, Any]:
        result = self._request('observe', {})
        observation = self._normalise_observation(result)
        if observation['tick'] is not None:
            self._tick = observation['tick']
        return observation

    def terminal(self) -> dict[str, Any]:
        result = self._request('terminal', {})
        running = _first_bool(result, 'running')
        if running:
            self._seen_running = True
        if _first_bool(result, 'done') or (running is False and self._seen_running):
            self._done = True
            self._done_source = 'native_falling_edge'
        terminal_state = {'running': running, 'done': self._done, 'done_source': self._done_source, 'phase': _first_int(result, 'phase'), 'tick': _first_int(result, 'frames'), 'max_ticks': self.max_ticks, 'seen_running': self._seen_running or bool(_first_bool(result, 'seen_running')), 'drop_edge': _first_bool(result, 'drop_edge'), 'rule': result.get('rule')}
        self._last_terminal = terminal_state
        return terminal_state

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        transport, self._transport = (self._transport, None)
        if transport is not None:
            transport.close()

    def _judge_done(self) -> tuple[bool, str | None]:
        if self._done:
            return (True, self._done_source or 'native_falling_edge')
        if self.max_ticks is not None and self._tick is not None and (self._tick0 is not None):
            if self._tick - self._tick0 >= self.max_ticks:
                self._done = True
                self._done_source = 'max_ticks'
                return (True, 'max_ticks')
        return (False, None)

    def _normalise_observation(self, result: Mapping[str, Any]) -> dict[str, Any]:
        state = result.get('state')
        state = dict(state) if isinstance(state, Mapping) else {}
        tick = _first_int(state, 'frames')
        if tick is None:
            tick = _first_int(result, 'tick', 'frames')
        phase = _first_int(state, 'phase')
        if phase is None:
            phase = _first_int(result, 'phase')
        running = _first_bool(state, 'running')
        if running is None:
            running = _first_bool(result, 'running')
        raw_entities = result.get('entities')
        entities = [self._normalise_entity(entity, index) for index, entity in enumerate(raw_entities if isinstance(raw_entities, list) else []) if isinstance(entity, Mapping)]
        elixir = _elixir_block(result)
        towers = _tower_block(result, self.observe_team)
        availability = {'elixir': elixir['self'] is not None, 'opponent_elixir': elixir['opponent'] is not None, 'tower_hp': all((tower['hp'] is not None for tower in towers)), 'entity_team': bool(entities) and all((entity['team'] is not None for entity in entities)), 'entity_card_id': bool(entities) and all((entity['card_id'] is not None for entity in entities)), 'entity_position': bool(entities) and all((entity['x'] is not None for entity in entities)), 'entity_alive': bool(entities) and all((entity['alive'] is not None for entity in entities))}
        return {'backend': self.backend, 'tick': tick, 'phase': phase, 'running': running, 'elixir': elixir, 'entities': entities, 'towers': towers, 'tower_hp_available': availability['tower_hp'], 'availability': availability, 'terminal': {'running': running, 'done': self._done, 'done_source': self._done_source, 'phase': phase, 'tick': tick, 'max_ticks': self.max_ticks, 'seen_running': self._seen_running, 'drop_edge': None if self._last_terminal is None else self._last_terminal.get('drop_edge')}, 'native_state': state, 'observe_team': self.observe_team, 'training_admissible': bool(self._admissible), 'parity_status': 'native_attested' if self._admissible else 'native_unattested'}

    def _normalise_entity(self, raw: Mapping[str, Any], index: int) -> dict[str, Any]:
        team = _first_int(raw, 'team', 'side')
        card_id = raw.get('card_id', raw.get('card', raw.get('card_key')))
        if isinstance(card_id, Mapping):
            card_id = card_id.get('id')
        x = _first_float(raw, 'x', 'x_tile')
        y = _first_float(raw, 'y', 'y_tile')
        hp = _first_float(raw, 'hp', 'hitpoints', 'hit_points')
        alive = _first_bool(raw, 'alive', 'is_alive')
        if alive is None and hp is not None:
            alive = hp > 0
        slot = _first_int(raw, 'i')
        return {'index': index if slot is None else slot, 'type': _first_int(raw, 'type', 'type_id'), 'ptr': raw.get('ptr'), 'team': team, 'card_id': card_id if isinstance(card_id, (str, int)) and (not isinstance(card_id, bool)) else None, 'x': x, 'y': y, 'x_norm': None if x is None else x / GRID_X, 'y_norm': None if y is None else y / GRID_Y, 'is_self': None if team is None else bool(team == self.observe_team), 'alive': alive, 'hp': hp}

def _dash_to_none(value: str | None) -> str | None:
    if value is None or not value.strip() or value.strip() == '-':
        return None
    return value

def _parse_probe_output(text: str) -> dict[str, Any]:
    lines: dict[str, str] = {}
    for line in (text or '').splitlines():
        key, sep, value = line.partition(':')
        if sep:
            lines[key.strip()] = value.strip()
    facts: dict[str, Any] = {'root': lines.get('root_path', ''), 'root_present': lines.get('root') == '1', 'driver': {'path': lines.get('driver_path', ''), 'present': lines.get('driver') == '1'}, 'image': {'path': lines.get('image_path', ''), 'present': lines.get('image') == '1', 'sha256': lines.get('image_sha') or None}, 'libcxx': {'path': _dash_to_none(lines.get('libcxx_path')), 'present': lines.get('libcxx') == '1'}, 'assets_root': {'path': _dash_to_none(lines.get('assets_path')), 'present': lines.get('assets') == '1'}, 'attestation': {'path': lines.get('attestation_path', ''), 'present': lines.get('attestation') == '1', 'raw': None, 'error': None}}
    if facts['attestation']['present']:
        blob = lines.get('attestation_b64') or ''
        try:
            raw = json.loads(base64.b64decode(blob).decode('utf-8'))
        except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
            facts['attestation']['error'] = f'{type(exc).__name__}: {exc}'
        else:
            if isinstance(raw, Mapping):
                facts['attestation']['raw'] = raw
            else:
                facts['attestation']['error'] = 'attestation manifest is not a JSON object'
    return facts

def _attestation_report(attestation: Mapping[str, Any], libg_sha256: str | None, *, actions: Sequence[str], schema: str) -> dict[str, Any]:
    report: dict[str, Any] = {'present': bool(attestation.get('present')), 'schema_ok': False, 'libg_sha256': None, 'libg_sha256_match': False, 'actions': {name: False for name in actions}, 'reason': 'attestation manifest missing'}
    if not report['present']:
        return report
    raw = attestation.get('raw')
    if not isinstance(raw, Mapping):
        report['reason'] = f"attestation manifest unreadable: {attestation.get('error') or 'unknown'}"
        return report
    report['libg_sha256'] = raw.get('libg_sha256')
    if raw.get('schema') != schema:
        report['reason'] = f"attestation manifest schema mismatch: {raw.get('schema')!r} != {schema!r}"
        return report
    report['schema_ok'] = True
    report['libg_sha256_match'] = str(raw.get('libg_sha256') or '').strip().lower() == (libg_sha256 or '')
    raw_actions = raw.get('actions')
    if isinstance(raw_actions, Mapping):
        report['actions'] = {name: bool(raw_actions.get(name)) for name in actions}
    if not report['libg_sha256_match']:
        report['reason'] = f"attestation manifest libg_sha256 mismatch: manifest={raw.get('libg_sha256')!r} image={libg_sha256}"
        return report
    missing = [name for name in actions if not report['actions'][name]]
    if missing:
        report['reason'] = 'attestation manifest does not attest: ' + ', '.join(missing)
        return report
    report['reason'] = ''
    return report

def _elixir_block(result: Mapping[str, Any]) -> dict[str, float | None]:
    block: Mapping[str, Any] = {}
    for key in ('elixir', 'mana'):
        candidate = result.get(key)
        if isinstance(candidate, Mapping):
            block = candidate
            break
    if not block:
        state = result.get('state')
        if isinstance(state, Mapping) and isinstance(state.get('elixir'), Mapping):
            block = state['elixir']

    def pick(keys: Sequence[str]) -> float | None:
        for key in keys:
            value = _as_float(block.get(key))
            if value is not None:
                return value
        return None
    return {'self': pick(('self', 'team', 'player', 'own')), 'opponent': pick(('opponent', 'enemy', 'other'))}

def _tower_block(result: Mapping[str, Any], observe_team: int) -> list[dict[str, Any]]:
    raw = result.get('towers')
    by_id: dict[str, Mapping[str, Any]] = {}
    if isinstance(raw, Mapping):
        by_id = {str(key): value for key, value in raw.items() if isinstance(value, Mapping)}
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            tower_id = item.get('tower_id', item.get('id'))
            if isinstance(tower_id, str):
                by_id[tower_id] = item
    towers: list[dict[str, Any]] = []
    for tower_id, team, kind in TOWERS:
        entry = by_id.get(tower_id, {})
        hp = _first_float(entry, 'hp', 'hitpoints', 'hit_points')
        max_hp = _first_float(entry, 'max_hp', 'max_hitpoints', 'hitpoints_max')
        alive = _first_bool(entry, 'alive', 'is_alive')
        if alive is None and hp is not None:
            alive = hp > 0
        towers.append({'tower_id': tower_id, 'team': team, 'kind': kind, 'hp': hp, 'max_hp': max_hp, 'alive': alive, 'is_self': bool(team == observe_team)})
    return towers

def _step_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    state = result.get('state')
    state = dict(state) if isinstance(state, Mapping) else {}
    return {'ticks_requested': _first_int(result, 'ticks_requested'), 'ticks_advanced': _first_int(result, 'ticks_advanced'), 'calls': _first_int(result, 'calls'), 'frames_before': _first_int(result, 'frames_before'), 'frames_after': _first_int(result, 'frames_after'), 'stalled': _first_bool(result, 'stalled'), 'stalled_at_ticks': _first_int(result, 'stalled_at_ticks'), 'crashed': _first_bool(result, 'crashed'), 'tainted': _first_bool(state, 'tainted'), 'faults': _first_int(state, 'faults')}

def _encode_actions(actions: Any, observe_team: int) -> list[dict[str, Any]]:
    if actions is None:
        return []
    if isinstance(actions, bool):
        raise ValueError('action z490cb6')
    if isinstance(actions, int):
        return [{'team': observe_team, 'action_id': actions}]
    if isinstance(actions, Mapping):
        if any((key in actions for key in ('action_id', 'slot', 'card_key', 'kind', 'x'))):
            return [dict(actions)]
        encoded: list[dict[str, Any]] = []
        for team, action in actions.items():
            entry: dict[str, Any] = {'team': _as_int(team)}
            if isinstance(action, Mapping):
                entry.update(dict(action))
            elif isinstance(action, int) and (not isinstance(action, bool)):
                entry['action_id'] = action
            else:
                raise ValueError(f'team {team!r} z2f5534 int z198867{action!r}')
            encoded.append(entry)
        return encoded
    if isinstance(actions, (str, bytes)):
        raise ValueError('actions zcf808d')
    if isinstance(actions, cabc.Iterable):
        encoded = []
        for item in actions:
            if isinstance(item, Mapping):
                encoded.append(dict(item))
            elif isinstance(item, int) and (not isinstance(item, bool)):
                encoded.append({'team': observe_team, 'action_id': item})
            else:
                raise ValueError(f'zd0b9da int z198867{item!r}')
        return encoded
    raise ValueError(f'zf09939{type(actions).__name__}')
__all__ = ['DEFAULT_ASSETS_ROOT', 'DEFAULT_LIBCXX', 'GRID_X', 'GRID_Y', 'NativeBattleEnv', 'NativeDriverCrash', 'NativeDriverError', 'NativeEngineNotReady', 'NativeEnvError', 'NativeEpisodeDone', 'NativeProtocolError', 'NativeTimeoutError', 'TOWERS', 'TRANSPORT_LOCAL', 'TRANSPORT_SSH']
