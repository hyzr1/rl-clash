from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import json
import math
import numbers
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Iterable, Mapping, Protocol, Sequence
from .differential import canonical_state, state_hash
from .engine import BattleEngine
from .model import Action, Team
from .observation import encode_state
_REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_LIBG_IMAGE = 'files/native/lib.bin'
NATIVE_LIBG_SHA256 = 'b90df05fc46bf1965eccad8b153218ecbff596e8fcb88cacdf492e26f089f595'
NATIVE_DRIVER = 'native/ld_android'
NATIVE_ATTESTATION = 'files/run/battle-check.json'
NATIVE_ATTESTATION_SCHEMA = 'cr-native-battle-attestation.v1'
NATIVE_ACTIONS = ('reset', 'step', 'observe', 'terminal')

class BackendNotAdmissible(RuntimeError):
    pass

class NativeBackendError(RuntimeError):
    pass

class NativeImageError(NativeBackendError):
    pass

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

@dataclass(frozen=True)
class BuildIdentity:
    package: str
    version_code: int
    resource_version: str
    abi: str
    libg_sha256: str
    resource_sha256: str | None = None
    ruleset_id: str | None = None
    parse_errors: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> 'BuildIdentity':
        errors: list[str] = []
        raw_version = value.get('version_code', 0)
        if isinstance(raw_version, bool):
            errors.append('version_code_type_invalid')
            version = 0
        elif isinstance(raw_version, int):
            version = raw_version
        elif isinstance(raw_version, str) and raw_version.isdigit():
            version = int(raw_version)
        else:
            errors.append('version_code_type_invalid')
            version = 0

        def _text(key: str) -> str:
            raw = value.get(key, '')
            if raw is None:
                return ''
            if isinstance(raw, (Mapping, list, tuple, set)):
                errors.append(f'{key}_type_invalid')
                return ''
            return str(raw)
        return cls(package=_text('package'), version_code=version, resource_version=_text('resource_version'), abi=_text('abi'), libg_sha256=_text('libg_sha256'), resource_sha256=value.get('resource_sha256'), ruleset_id=value.get('ruleset_id'), parse_errors=tuple(errors))

    def to_dict(self) -> dict[str, Any]:
        return {'package': self.package, 'version_code': self.version_code, 'resource_version': self.resource_version, 'abi': self.abi, 'libg_sha256': self.libg_sha256, 'resource_sha256': self.resource_sha256, 'ruleset_id': self.ruleset_id}

    def validation_errors(self, *, expected: 'BuildIdentity | None'=None) -> list[str]:
        errors: list[str] = []
        errors.extend(self.parse_errors)
        if self.parse_errors:
            errors.append('build_identity_malformed')
        if not self.package:
            errors.append('package_missing')
        if self.version_code <= 0:
            errors.append('version_code_invalid')
        if not self.resource_version:
            errors.append('resource_version_missing')
        if self.abi not in {'arm64-v8a', 'x86_64', 'armeabi-v7a', 'x86'}:
            errors.append('abi_invalid')
        if not re.fullmatch('[0-9a-fA-F]{64}', self.libg_sha256 or ''):
            errors.append('libg_sha256_invalid')
        if expected is not None:
            for field_name in ('package', 'version_code', 'resource_version', 'abi', 'libg_sha256'):
                if getattr(self, field_name) != getattr(expected, field_name):
                    errors.append(f'{field_name}_mismatch')
        return errors

    def is_compatible_with(self, expected: 'BuildIdentity') -> bool:
        return not self.validation_errors(expected=expected)

@dataclass(frozen=True)
class HostError:
    code: str
    message: str
    phase: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {'code': self.code, 'message': self.message, 'phase': self.phase, 'details': dict(self.details)}

@dataclass(frozen=True)
class HostResponse:
    request_id: str | None
    ok: bool
    result: Mapping[str, Any] | None = None
    error: HostError | None = None

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {'request_id': self.request_id, 'ok': self.ok}
        if self.ok:
            value['result'] = dict(self.result or {})
        else:
            value['error'] = (self.error or HostError('unknown', 'unknown host error')).to_dict()
        return value

class HeadlessBackend(Protocol):

    def describe_build(self) -> Mapping[str, Any]:
        ...

    def reset(self, config: Mapping[str, Any]) -> Mapping[str, Any]:
        ...

    def step(self, actions: Iterable[Mapping[str, Any]]) -> Mapping[str, Any]:
        ...

    def advance_to_tick(self, tick: int) -> Mapping[str, Any]:
        ...

    def observe(self) -> Mapping[str, Any]:
        ...

    def shutdown(self) -> Mapping[str, Any]:
        ...

class UnavailableBackend:

    def _error(self, phase: str) -> HostError:
        return HostError('backend_unavailable', 'current Android official battle backend has not passed reset/step attestation', phase, {'training_admissible': False})

    def describe_build(self) -> Mapping[str, Any]:
        return {'backend': 'unavailable', 'training_admissible': False}

    @classmethod
    def describe_static(cls) -> Mapping[str, Any]:
        return {'backend': 'unavailable', 'runtime': 'unavailable', 'training_admissible': False, 'offline_data_harness': False, 'libg_sha256': None, 'action': [], 'reason': 'current Android official battle backend has not passed reset/step attestation'}

    def reset(self, config: Mapping[str, Any]) -> Mapping[str, Any]:
        raise RuntimeError(self._error('reset').message)

    def step(self, actions: Iterable[Mapping[str, Any]]) -> Mapping[str, Any]:
        raise RuntimeError(self._error('step').message)

    def advance_to_tick(self, tick: int) -> Mapping[str, Any]:
        raise RuntimeError(self._error('advance_to_tick').message)

    def observe(self) -> Mapping[str, Any]:
        raise RuntimeError(self._error('observe').message)

    def shutdown(self) -> Mapping[str, Any]:
        return {'shutdown': False, 'backend': 'unavailable'}

class LinuxReconstructionBackend:
    offline_data_harness = True
    training_admissible = False
    DEFAULT_BUILD_IDENTITY = BuildIdentity(package='com.supercell.clashroyale', version_code=160635007, resource_version='16.635.3', abi='arm64-v8a', libg_sha256='e31590aeffacf475147096bd11f30667d7f8a7218ae7bbf86926e0fd20274222', resource_sha256='dae6c6cc7e9126338da0c606e47e48a9ef80462c', ruleset_id='linux-reconstruction')

    def __init__(self, engine: BattleEngine | None=None, *, observe_team: Team=Team.BLUE, build_identity: BuildIdentity | None=None) -> None:
        self.engine = engine or BattleEngine()
        self.observe_team = observe_team
        self.build_identity = build_identity or self.DEFAULT_BUILD_IDENTITY
        self.closed = False

    @staticmethod
    def _event_rows(events: Iterable[Any]) -> list[dict[str, Any]]:
        return [{'tick': event.tick, 'type': event.type, 'data': dict(event.data)} for event in events]

    def _snapshot(self) -> dict[str, Any]:
        state = self.engine.state
        return {'tick': state.tick, 'runtime': 'linux-reconstruction', 'state': canonical_state(state), 'observation': encode_state(state, self.observe_team, registry=self.engine.registry), 'state_hash': state_hash(state), 'winner': None if state.winner is None else int(state.winner), 'terminal': state.terminal, 'terminal_reason': state.terminal_reason, 'training_admissible': False, 'parity_status': 'reconstruction_only'}

    def describe_build(self) -> Mapping[str, Any]:
        return {'backend': 'linux-reconstruction', 'runtime': 'linux-reconstruction', 'build_identity': self.build_identity.to_dict(), 'source_build_note': 'build_identity identifies the decoded source data, not the executing runtime', 'manifest_schema': 'cr-current-build-manifest.v1', 'training_admissible': False, 'offline_data_harness': True, 'parity_status': 'reconstruction_only', 'reason': 'current Android native reset/step/observe oracle is not attested', 'capabilities': {'reset': True, 'step': True, 'advance_to_tick': True, 'observe': True, 'ability_runtime': False}}

    @classmethod
    def describe_static(cls, build_identity: BuildIdentity | None=None) -> Mapping[str, Any]:
        identity = build_identity or cls.DEFAULT_BUILD_IDENTITY
        return {'backend': 'linux-reconstruction', 'runtime': 'linux-reconstruction', 'manifest_schema': 'cr-current-build-manifest.v1', 'build_identity': identity.to_dict(), 'training_admissible': cls.training_admissible, 'offline_data_harness': cls.offline_data_harness, 'libg_sha256': identity.libg_sha256, 'action': ['reset', 'step', 'advance_to_tick', 'observe', 'shutdown'], 'parity_status': 'reconstruction_only', 'reason': 'current Android native reset/step/observe oracle is not attested'}

    def reset(self, config: Mapping[str, Any]) -> Mapping[str, Any]:
        if self.closed:
            raise RuntimeError('backend is shut down')
        time_limit = config.get('time_limit')
        if time_limit is not None and (isinstance(time_limit, bool) or not isinstance(time_limit, int) or time_limit <= 0):
            raise ValueError('time_limit must be a positive integer')
        seed = config.get('seed')
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError('seed must be an integer')
        if seed is not None and seed != self.engine.seed:
            self.engine = BattleEngine(registry=self.engine.registry, seed=seed, time_limit=time_limit or self.engine.state.time_limit, decks=self.engine.decks, ticks_per_second=self.engine.ticks_per_second, timeline=self.engine.timeline, opening_hands=self.engine.opening_hands, draw_queues=self.engine.draw_queues, target_filters=self.engine.target_filters, action_specs=self.engine.action_specs, area_effect_specs=self.engine.area_effect_specs, buff_specs=self.engine.buff_specs)
        else:
            self.engine.reset(time_limit=time_limit)
        observe_team = config.get('observe_team')
        if observe_team is not None:
            self.observe_team = self._parse_team(observe_team, 'observe_team')
        result = dict(self._snapshot())
        result['reset'] = True
        return result

    def step(self, actions: Iterable[Mapping[str, Any]]) -> Mapping[str, Any]:
        if self.closed:
            raise RuntimeError('backend is shut down')
        parsed: list[Action] = []
        ability_rows: list[dict[str, Any]] = []
        for raw in actions:
            if not isinstance(raw, Mapping):
                raise ValueError('each step action must be an object')
            kind = raw.get('kind', 'card')
            if kind == 'card':
                parsed.append(self._parse_card_action(raw))
            elif kind == 'ability':
                required = ('tick', 'team', 'entity_id')
                if any((key not in raw for key in required)):
                    raise ValueError('ability action requires tick, team and entity_id')
                ability_rows.append({'tick': self._strict_int(raw['tick'], 'ability.tick'), 'team': int(self._parse_team(raw['team'], 'ability.team')), 'entity_id': self._strict_int(raw['entity_id'], 'ability.entity_id')})
            else:
                raise ValueError(f'unsupported action kind: {kind!r}')
        ability_events = []
        if ability_rows:
            from .model import AbilityAction
            for row in ability_rows:
                ability_events.extend(self.engine.apply_ability(AbilityAction(row['tick'], Team(row['team']), row['entity_id'])))
        result = self.engine.step(parsed)
        result.events = ability_events + result.events
        output = dict(self._snapshot())
        output['events'] = self._event_rows(result.events)
        return output

    def advance_to_tick(self, tick: int) -> Mapping[str, Any]:
        if self.closed:
            raise RuntimeError('backend is shut down')
        events = self.engine.advance_to_tick(tick)
        output = dict(self._snapshot())
        output['events'] = self._event_rows(events)
        return output

    def observe(self) -> Mapping[str, Any]:
        if self.closed:
            raise RuntimeError('backend is shut down')
        return self._snapshot()

    def shutdown(self) -> Mapping[str, Any]:
        self.closed = True
        return {'shutdown': True, 'backend': 'linux-reconstruction', 'training_admissible': False}

    @staticmethod
    def _strict_int(value: Any, field_name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(f'{field_name} must be an integer')
        return int(value)

    @staticmethod
    def _parse_team(value: Any, field_name: str) -> Team:
        if isinstance(value, Team):
            return value
        if isinstance(value, bool):
            raise ValueError(f'{field_name} must be team 0/1 or BLUE/RED')
        if isinstance(value, numbers.Integral):
            try:
                return Team(int(value))
            except ValueError as exc:
                raise ValueError(f'{field_name} must be team 0/1 or BLUE/RED') from exc
        if isinstance(value, str):
            normalized = value.strip().upper()
            if normalized in {'0', 'BLUE'}:
                return Team.BLUE
            if normalized in {'1', 'RED'}:
                return Team.RED
        raise ValueError(f'{field_name} must be team 0/1 or BLUE/RED')

    @classmethod
    def _parse_card_action(cls, raw: Mapping[str, Any]) -> Action:
        required = ('tick', 'team', 'x', 'y')
        if any((key not in raw for key in required)):
            raise ValueError('card action requires tick, team, x and y')
        tick = cls._strict_int(raw['tick'], 'action.tick')
        team = cls._parse_team(raw['team'], 'action.team')
        slot: int | None = None
        if raw.get('slot') is not None:
            slot = cls._strict_int(raw['slot'], 'action.slot')
            if slot < 0:
                raise ValueError('action.slot must be non-negative')
        card_key = raw.get('card_key')
        if card_key is not None:
            if not isinstance(card_key, str) or not card_key.strip():
                raise ValueError('action.card_key must be a non-empty string')
            card_key = card_key.strip()
        if slot is None and card_key is None:
            raise ValueError('card action requires a slot or a card_key')
        coords: list[float] = []
        for name in ('x', 'y'):
            value = raw[name]
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or (not math.isfinite(float(value))):
                raise ValueError(f'action.{name} must be a finite number')
            coords.append(float(value))
        return Action(tick=tick, team=team, slot=slot, x=coords[0], y=coords[1], card_key=card_key)

class NativeLibgBackend:
    backend = 'native-libg'
    offline_data_harness = False
    transport = 'subprocess-jsonl'

    def __init__(self, image: str | Path | None=None, *, driver: str | Path | None=None, attestation: str | Path | None=None, expected_sha256: str | None=NATIVE_LIBG_SHA256, repo_root: str | Path | None=None) -> None:
        root = Path(repo_root) if repo_root is not None else _REPO_ROOT
        self.repo_root = root
        self.image_path = Path(image) if image is not None else root / NATIVE_LIBG_IMAGE
        self.driver_path = Path(driver) if driver is not None else root / NATIVE_DRIVER
        self.attestation_path = Path(attestation) if attestation is not None else root / NATIVE_ATTESTATION
        self.expected_sha256 = (expected_sha256 or '').strip().lower() or None
        self.closed = False
        self._proc: subprocess.Popen[str] | None = None
        self._seq = 0
        self._sha256_cache: str | None = None

    def _image_sha256(self) -> str:
        if self._sha256_cache is not None:
            return self._sha256_cache
        if not self.image_path.is_file():
            raise NativeImageError(f'native libg image missing: {self.image_path}ze6a8fb {NATIVE_LIBG_IMAGE}z87525fSHA256 {NATIVE_LIBG_SHA256}zfa354c')
        self._sha256_cache = _sha256_file(self.image_path)
        return self._sha256_cache

    def _verify_image(self) -> str:
        sha256 = self._image_sha256()
        if self.expected_sha256 and sha256 != self.expected_sha256:
            raise NativeImageError(f'native libg image sha256 mismatch: {self.image_path} z8669fc {sha256}z2e3d3e {self.expected_sha256}')
        return sha256

    def _read_attestation(self, libg_sha256: str) -> dict[str, Any]:
        report: dict[str, Any] = {'source': str(self.attestation_path), 'present': False, 'schema_ok': False, 'libg_sha256': None, 'libg_sha256_match': False, 'actions': {name: False for name in NATIVE_ACTIONS}, 'reason': 'attestation manifest missing'}
        if not self.attestation_path.is_file():
            return report
        try:
            raw = json.loads(self.attestation_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            report['reason'] = f'attestation manifest unreadable: {type(exc).__name__}: {exc}'
            return report
        if not isinstance(raw, Mapping):
            report['reason'] = 'attestation manifest is not a JSON object'
            return report
        report['present'] = True
        report['libg_sha256'] = raw.get('libg_sha256')
        if raw.get('schema') != NATIVE_ATTESTATION_SCHEMA:
            report['reason'] = f"attestation manifest schema mismatch: {raw.get('schema')!r} != {NATIVE_ATTESTATION_SCHEMA!r}"
            return report
        report['schema_ok'] = True
        report['libg_sha256_match'] = str(raw.get('libg_sha256', '')).strip().lower() == libg_sha256
        raw_actions = raw.get('actions')
        if isinstance(raw_actions, Mapping):
            report['actions'] = {name: bool(raw_actions.get(name)) for name in NATIVE_ACTIONS}
        if not report['libg_sha256_match']:
            report['reason'] = f"attestation manifest libg_sha256 mismatch: manifest={raw.get('libg_sha256')!r} image={libg_sha256}"
            return report
        missing = [name for name in NATIVE_ACTIONS if not report['actions'][name]]
        if missing:
            report['reason'] = 'attestation manifest does not attest: ' + ', '.join(missing)
            return report
        report['reason'] = ''
        return report

    def describe(self) -> dict[str, Any]:
        libg_sha256 = self._verify_image()
        attested = self._read_attestation(libg_sha256)
        driver_present = self.driver_path.is_file()
        attested['driver'] = {'path': str(self.driver_path), 'present': driver_present, 'sha256': _sha256_file(self.driver_path) if driver_present else None, 'transport': self.transport}
        admissible = bool(driver_present and attested['schema_ok'] and attested['libg_sha256_match'] and all(attested['actions'].values()))
        reason = attested['reason']
        if admissible:
            reason = ''
        elif not driver_present:
            reason = reason or f'native driver missing: {self.driver_path}'
        return {'backend': self.backend, 'runtime': self.backend, 'manifest_schema': 'cr-native-battle-manifest.v1', 'image': str(self.image_path), 'libg_sha256': libg_sha256, 'expected_libg_sha256': self.expected_sha256, 'transport': self.transport, 'action': list(NATIVE_ACTIONS) + ['close', 'describe'], 'training_admissible': admissible, 'offline_data_harness': False, 'parity_status': 'native_attested' if admissible else 'native_unattested', 'attested': attested, 'reason': reason}

    def describe_build(self) -> Mapping[str, Any]:
        return self.describe()

    @classmethod
    def describe_static(cls, **kwargs: Any) -> Mapping[str, Any]:
        return cls(**kwargs).describe()

    def reset(self, config: Mapping[str, Any] | None=None) -> dict[str, Any]:
        return self._call('reset', dict(config or {}))

    def step(self, actions: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None=None) -> dict[str, Any]:
        if actions is None:
            payload: dict[str, Any] = {'actions': []}
        elif isinstance(actions, Mapping):
            payload = dict(actions)
        else:
            payload = {'actions': [dict(item) for item in actions]}
        return self._call('step', payload)

    def observe(self) -> dict[str, Any]:
        return self._call('observe', {})

    def terminal(self) -> dict[str, Any]:
        return self._call('terminal', {})

    def advance_to_tick(self, tick: int) -> dict[str, Any]:
        return self._unavailable('advance_to_tick', 'native libg zf4570d 20 Hz stepz207da6advance_to_tick z01c49d step zee4f00')

    def shutdown(self) -> dict[str, Any]:
        return self.close()

    def close(self) -> dict[str, Any]:
        self.closed = True
        proc, self._proc = (self._proc, None)
        if proc is None:
            return {'ok': True, 'closed': False, 'backend': self.backend, 'note': 'no driver process was started'}
        note = ''
        try:
            self._send(proc, 'close', {})
        except (BrokenPipeError, OSError, NativeBackendError) as exc:
            note = f'driver terminated after close error: {type(exc).__name__}: {exc}'
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()
        result: dict[str, Any] = {'ok': True, 'closed': True, 'backend': self.backend}
        if note:
            result['note'] = note
        return result

    def _unavailable(self, op: str, reason: str) -> dict[str, Any]:
        return {'ok': False, 'error': 'backend_unavailable', 'backend': self.backend, 'op': op, 'libg_sha256': self.expected_sha256, 'message': f'native libg backend has not been attested for {op}; Python reconstruction is not a fallback', 'training_admissible': False, 'reason': reason}

    def _call(self, op: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if self.closed:
            raise NativeBackendError('native libg backend is closed')
        described = self.describe()
        if not described['training_admissible']:
            return self._unavailable(op, described['reason'] or 'not attested')
        return self._rpc(op, payload)

    def _start_driver(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not self.driver_path.is_file():
            raise NativeBackendError(f'native driver missing: {self.driver_path}')
        self._proc = subprocess.Popen([str(self.driver_path), '--image', str(self.image_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        return self._proc

    def _send(self, proc: subprocess.Popen[str], op: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._seq += 1
        assert proc.stdin is not None and proc.stdout is not None
        request = {'op': op, 'seq': self._seq, 'payload': dict(payload)}
        proc.stdin.write(json.dumps(request, ensure_ascii=False, separators=(',', ':')) + '\n')
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            stderr = proc.stderr.read() if proc.stderr is not None else ''
            raise NativeBackendError(f'native driver closed the stream on op={op} (exit={proc.poll()}): {stderr.strip()[:400]}')
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise NativeBackendError(f'native driver returned non-JSON for op={op}: {line[:200]!r}') from exc
        if not isinstance(response, Mapping):
            raise NativeBackendError(f'native driver response for op={op} is not an object: {line[:200]!r}')
        return dict(response)

    def _rpc(self, op: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        response = self._send(self._start_driver(), op, payload)
        response.setdefault('backend', self.backend)
        response.setdefault('libg_sha256', self._verify_image())
        return response
BACKEND_CLASSES: dict[str, Any] = {'unavailable': UnavailableBackend, 'linux-reconstruction': LinuxReconstructionBackend, 'native-libg': NativeLibgBackend}

def backend_names() -> list[str]:
    return list(BACKEND_CLASSES)

def inadmissible_message(name: str, described: Mapping[str, Any]) -> str:
    if name == 'linux-reconstruction':
        return 'Python zc2997d native libgz517067files/native/lib.bin + native/z35b2f8offline_data_harness=True, training_admissible=Falsezb9dae1 training_admissible=True z800f92'
    if name == 'native-libg':
        return f"native libg z5c8cfb attestedze6c1a5 Python z22101f{described.get('reason') or 'attestation manifest missing'}z3a7ae7native-battle-attestation z01af8c + zf152dd SHA256={NATIVE_LIBG_SHA256}zf92669"
    return f"backend {name!r} z649de2{described.get('reason') or 'training_admissible=False'}z32442a native libgzf92669"

def describe_backends(**kwargs: Any) -> dict[str, dict[str, Any]]:
    descriptions: dict[str, dict[str, Any]] = {}
    for name, cls in BACKEND_CLASSES.items():
        try:
            if name == 'native-libg':
                descriptions[name] = dict(cls.describe_static(**kwargs))
            else:
                descriptions[name] = dict(cls.describe_static())
        except Exception as exc:
            descriptions[name] = {'backend': name, 'runtime': name, 'training_admissible': False, 'offline_data_harness': False, 'libg_sha256': None, 'action': [], 'reason': f'{type(exc).__name__}: {exc}'}
    return descriptions

def select_backend(name: str, *, require_admissible: bool=True, **kwargs: Any) -> Any:
    if name not in BACKEND_CLASSES:
        raise ValueError(f'unknown backend {name!r}; known: {sorted(BACKEND_CLASSES)}')
    if name == 'native-libg':
        backend = NativeLibgBackend(**kwargs)
        described = dict(backend.describe())
    else:
        backend = None
        described = dict(BACKEND_CLASSES[name].describe_static())
    if require_admissible and (not described.get('training_admissible')):
        raise BackendNotAdmissible(inadmissible_message(name, described))
    return backend if backend is not None else BACKEND_CLASSES[name](**kwargs)

def require_training_backend(name: str='native-libg', **kwargs: Any) -> Any:
    return select_backend(name, require_admissible=True, **kwargs)

def assert_offline_only_entry(entry: str) -> None:
    from . import rl_env
    constructed = rl_env.ENVIRONMENTS_CONSTRUCTED
    if constructed:
        raise RuntimeError(f"{entry} z5085d9 {constructed} zf7b2a6 CoreEnv z49a166Python z1b44fc headless.select_backend('native-libg', require_admissible=True)z32442a native libgzf92669")

class HostSession:
    _OPERATIONS = {'describe_build', 'reset', 'step', 'advance_to_tick', 'observe', 'shutdown'}

    def __init__(self, backend: HeadlessBackend | None=None) -> None:
        self.backend: HeadlessBackend = backend or UnavailableBackend()
        self.epoch = 0
        self.closed = False

    def handle(self, request: Mapping[str, Any]) -> HostResponse:
        request_id = request.get('request_id')
        if request.get('protocol') != 'cr-android-headless.v1':
            return self._failure(request_id, 'invalid_protocol', 'request protocol must be cr-android-headless.v1')
        operation = request.get('op')
        if operation not in self._OPERATIONS:
            return self._failure(request_id, 'invalid_operation', f'unsupported operation: {operation!r}')
        if self.closed and operation != 'describe_build':
            return self._failure(request_id, 'session_closed', 'host session has already shut down')
        try:
            if operation == 'describe_build':
                result = dict(self.backend.describe_build())
                result.setdefault('epoch', self.epoch)
            elif operation == 'reset':
                result = dict(self.backend.reset(self._object_payload(request)))
                self.epoch += 1
                result.setdefault('epoch', self.epoch)
            elif operation == 'step':
                payload = self._object_payload(request)
                actions = payload.get('actions', [])
                if not isinstance(actions, list):
                    return self._failure(request_id, 'invalid_payload', 'step.actions must be a list')
                result = dict(self.backend.step(actions))
                result.setdefault('epoch', self.epoch)
            elif operation == 'advance_to_tick':
                payload = self._object_payload(request)
                tick = payload.get('tick')
                if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
                    return self._failure(request_id, 'invalid_payload', 'advance_to_tick.tick must be a non-negative integer')
                result = dict(self.backend.advance_to_tick(tick))
                result.setdefault('epoch', self.epoch)
            elif operation == 'observe':
                result = dict(self.backend.observe())
                result.setdefault('epoch', self.epoch)
            else:
                result = dict(self.backend.shutdown())
                self.closed = True
                result.setdefault('epoch', self.epoch)
            if result.get('ok') is False:
                message = str(result.get('message') or result.get('reason') or '')
                return HostResponse(request_id, False, error=HostError(str(result.get('error') or 'backend_error'), message, str(operation), dict(result)))
            return HostResponse(request_id, True, result=result)
        except Exception as exc:
            phase = str(operation)
            if isinstance(self.backend, UnavailableBackend):
                error = self.backend._error(phase)
            else:
                error = HostError('backend_error', str(exc), phase)
            return HostResponse(request_id, False, error=error)

    @staticmethod
    def _object_payload(request: Mapping[str, Any]) -> Mapping[str, Any]:
        payload = request.get('payload', {})
        if not isinstance(payload, Mapping):
            raise ValueError('payload must be an object')
        return payload

    @staticmethod
    def _failure(request_id: Any, code: str, message: str) -> HostResponse:
        return HostResponse(request_id if isinstance(request_id, str) else None, False, error=HostError(code, message))

def serve_jsonl(lines: Iterable[str], session: HostSession | None=None, recorder: Any | None=None) -> list[str]:
    active = session or HostSession()
    output: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if not isinstance(request, Mapping):
                raise ValueError('request must be an object')
            response = active.handle(request)
            if recorder is not None:
                recorder.record(request, response)
        except (json.JSONDecodeError, ValueError) as exc:
            response = HostResponse(None, False, error=HostError('invalid_json', str(exc)))
            if recorder is not None:
                recorder.record(None, response)
        output.append(json.dumps(response.to_dict(), ensure_ascii=False, separators=(',', ':')))
    return output

def training_conclusion(descriptions: Mapping[str, Mapping[str, Any]]) -> str:
    admissible = [name for name, described in descriptions.items() if described.get('training_admissible')]
    if admissible:
        return 'zcb4b85' + 'z611e05'.join((f'{name}(z4232e8 attested)' for name in admissible))
    native = descriptions.get('native-libg', {})
    state = 'z4232e8 attested' if native.get('training_admissible') else 'z3a840d attested'
    return f'zcb4b85native-libg({state})zbe6d11 attestation z043073 RuntimeErrorz007ff3 Python z169106'

def describe_rows(descriptions: Mapping[str, Mapping[str, Any]]) -> list[str]:
    rows = [f"{'backend':<22}{'training_admissible':<21}{'offline_data_harness':<22}libg_sha256"]
    rows.append('-' * 118)
    for name, described in descriptions.items():
        rows.append(f"{name:<22}{str(described.get('training_admissible')):<21}{str(described.get('offline_data_harness')):<22}{described.get('libg_sha256') or '-'}")
    return rows

def main(argv: Sequence[str] | None=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog='python3 -m model_core.headless', description='zb20a61native-libg zdc1bc5')
    parser.add_argument('--describe', action='store_true', help='za68ada training_admissible')
    parser.add_argument('--json', action='store_true', help='z89efcf')
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not args.describe:
        parser.print_help(sys.stderr)
        return 2
    descriptions = describe_backends()
    if args.json:
        print(json.dumps({'backends': descriptions, 'training_conclusion': training_conclusion(descriptions)}, ensure_ascii=False, indent=1))
        return 0
    for row in describe_rows(descriptions):
        print(row)
    print(training_conclusion(descriptions))
    for name, described in descriptions.items():
        if described.get('reason'):
            print(f"[{name}] reason: {described['reason']}")
    return 0
if __name__ == '__main__':
    sys.exit(main())
__all__ = ['BACKEND_CLASSES', 'BackendNotAdmissible', 'BuildIdentity', 'HeadlessBackend', 'HostError', 'HostResponse', 'HostSession', 'LinuxReconstructionBackend', 'NATIVE_ACTIONS', 'NATIVE_ATTESTATION_SCHEMA', 'NATIVE_LIBG_IMAGE', 'NATIVE_LIBG_SHA256', 'NativeBackendError', 'NativeImageError', 'NativeLibgBackend', 'UnavailableBackend', 'assert_offline_only_entry', 'backend_names', 'describe_backends', 'describe_rows', 'inadmissible_message', 'main', 'require_training_backend', 'select_backend', 'serve_jsonl', 'training_conclusion']
