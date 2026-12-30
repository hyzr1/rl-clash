from __future__ import annotations
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
from typing import Any, Mapping
from .headless import BuildIdentity, HostResponse
TRACE_SCHEMA = 2
TRACE_PROTOCOL = 'cr-android-headless.v1'
TICK_DUMP_EVERY = 20

def _frame_from_result(result: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        return {}
    keys = ('tick', 'state', 'observation', 'state_hash', 'terminal', 'winner', 'terminal_reason', 'training_admissible', 'parity_status')
    return {key: result[key] for key in keys if key in result}

@dataclass(frozen=True)
class TraceExchange:
    sequence: int
    request: dict[str, Any] | None
    response: dict[str, Any]
    operation: str | None
    request_id: str | None
    ok: bool
    frame: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {'type': 'exchange', 'sequence': self.sequence, 'operation': self.operation, 'request_id': self.request_id, 'ok': self.ok, 'request': self.request, 'response': self.response, 'frame': self.frame}

class TraceRecorder:

    def __init__(self, *, build: Mapping[str, Any] | None=None, expected_identity: BuildIdentity | None=None, tick_dump_every: int | None=None, seed: int=0, seed_source: str='unknown') -> None:
        self.build: dict[str, Any] = dict(build or {})
        self.expected_identity = expected_identity
        self.exchanges: list[TraceExchange] = []
        if tick_dump_every is None:
            tick_dump_every = int(os.environ.get('TICK_DUMP_EVERY', str(TICK_DUMP_EVERY)))
        if isinstance(tick_dump_every, bool) or not isinstance(tick_dump_every, int) or tick_dump_every <= 0:
            raise ValueError('tick_dump_every must be a positive integer')
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError('trace seed must be an integer')
        if seed_source not in {'engine', 'unknown'}:
            raise ValueError('seed_source must be engine or unknown')
        if seed_source == 'unknown' and seed != 0:
            raise ValueError('unknown seed must use the zero placeholder; a seed needs explicit source provenance')
        self.tick_dump_every = tick_dump_every
        self.seed = seed
        self.seed_source = seed_source

    @property
    def training_admissible(self) -> bool:
        return bool(self.build.get('training_admissible', False))

    @property
    def parity_status(self) -> str:
        return str(self.build.get('parity_status', 'unknown'))

    @property
    def identity_errors(self) -> list[str]:
        if self.expected_identity is None:
            return []
        captured = self.build.get('build_identity', self.build)
        if not isinstance(captured, Mapping):
            return ['build_identity_missing']
        try:
            identity = BuildIdentity.from_mapping(captured)
        except (TypeError, ValueError, OverflowError) as exc:
            logging.warning('trace build identity cannot be parsed: %s', exc)
            return ['build_identity_malformed']
        errors = identity.validation_errors(expected=self.expected_identity)
        if identity.parse_errors:
            errors.insert(0, 'build_identity_malformed')
        return list(dict.fromkeys(errors))

    @property
    def identity_status(self) -> str:
        if self.expected_identity is None:
            return 'unverified'
        return 'matched' if not self.identity_errors else 'mismatch'

    def assert_identity(self) -> None:
        if self.expected_identity is not None and self.identity_errors:
            raise ValueError('trace build identity mismatch: ' + ','.join(self.identity_errors))

    def record(self, request: Mapping[str, Any] | None, response: HostResponse) -> TraceExchange:
        request_dict = dict(request) if isinstance(request, Mapping) else None
        response_dict = response.to_dict()
        result = response.result if response.ok else None
        if request_dict and request_dict.get('op') == 'describe_build' and isinstance(result, Mapping):
            self.build.update(dict(result))
        elif isinstance(result, Mapping):
            for key in ('training_admissible', 'parity_status', 'backend'):
                if key in result and key not in self.build:
                    self.build[key] = result[key]
        exchange = TraceExchange(sequence=len(self.exchanges), request=request_dict, response=response_dict, operation=request_dict.get('op') if request_dict else None, request_id=request_dict.get('request_id') if request_dict else response.request_id, ok=response.ok, frame=_frame_from_result(result))
        self.exchanges.append(exchange)
        return exchange

    def header(self) -> dict[str, Any]:
        tick_frames = [exchange.frame for exchange in self.exchanges if 'tick' in exchange.frame]
        hashed_ticks = {frame['tick'] for frame in tick_frames if type(frame['tick']) is int and frame['tick'] >= 0 and isinstance(frame.get('state_hash'), str) and frame['state_hash']}
        continuous = bool(hashed_ticks) and min(hashed_ticks) == 0 and (len(hashed_ticks) == max(hashed_ticks) + 1)
        continuous = continuous and all((type(frame['tick']) is int and frame['tick'] in hashed_ticks and isinstance(frame.get('state_hash'), str) and frame['state_hash'] for frame in tick_frames))
        return {'type': 'header', 'schema': TRACE_SCHEMA, 'protocol': TRACE_PROTOCOL, 'build': dict(self.build), 'training_admissible': self.training_admissible, 'parity_status': self.parity_status, 'identity_status': self.identity_status, 'identity_errors': list(self.identity_errors), 'seed': self.seed, 'seed_source': self.seed_source, 'tick_dump_every': self.tick_dump_every, 'recorded_tick_count': len(hashed_ticks), 'tick_hashes_continuous': continuous}

    def _sampled_rows(self) -> list[dict[str, Any]]:
        runs: list[dict[int, int]] = []
        ticks: dict[int, int] = {}
        previous_tick = None
        for index, exchange in enumerate(self.exchanges):
            tick = exchange.frame.get('tick')
            if type(tick) is not int or 'state' not in exchange.frame:
                continue
            if ticks and (exchange.operation == 'reset' or (previous_tick is not None and tick < previous_tick)):
                runs.append(ticks)
                ticks = {}
            ticks[tick] = index
            previous_tick = tick
        if ticks:
            runs.append(ticks)
        selected = {index for run in runs for tick, index in run.items() if tick == 0 or tick % self.tick_dump_every == 0}
        selected.update((next(reversed(run.values())) for run in runs))
        rows = []
        for index, exchange in enumerate(self.exchanges):
            row = exchange.to_dict()
            if index not in selected:
                row['frame'] = {key: value for key, value in exchange.frame.items() if key != 'state'}
                response = dict(exchange.response)
                if isinstance(response.get('result'), Mapping):
                    response['result'] = {key: value for key, value in response['result'].items() if key != 'state'}
                row['response'] = response
            rows.append(row)
        return rows

    def to_jsonl(self) -> list[str]:
        return [json.dumps(self.header(), ensure_ascii=False, separators=(',', ':')), *[json.dumps(row, ensure_ascii=False, separators=(',', ':')) for row in self._sampled_rows()]]

    def write(self, path: str | Path) -> int:
        self.assert_identity()
        lines = self.to_jsonl()
        Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return len(lines)

def read_trace(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f'invalid trace JSON at line {line_number}') from exc
        if not isinstance(row, dict):
            raise ValueError(f'trace row {line_number} must be an object')
        rows.append(row)
    if not rows or rows[0].get('type') != 'header' or rows[0].get('schema') not in {1, TRACE_SCHEMA}:
        raise ValueError('trace is missing a supported header')
    header = rows[0]
    if header.get('protocol') != TRACE_PROTOCOL:
        raise ValueError('trace protocol does not match cr-android-headless.v1')
    if 'build' in header and (not isinstance(header['build'], Mapping)):
        raise ValueError('trace header build must be an object')
    if 'training_admissible' in header and (not isinstance(header['training_admissible'], bool)):
        raise ValueError('trace header training_admissible must be boolean')
    if 'parity_status' in header and (not isinstance(header['parity_status'], str)):
        raise ValueError('trace header parity_status must be a string')
    if header['schema'] == 2:
        if type(header.get('seed')) is not int or header.get('seed_source') not in {'engine', 'unknown'}:
            raise ValueError('trace header seed and seed_source must be explicit')
        if header['seed_source'] == 'unknown' and header['seed'] != 0:
            raise ValueError('trace header unknown seed must use zero placeholder')
        if type(header.get('tick_dump_every')) is not int or header['tick_dump_every'] <= 0:
            raise ValueError('trace header tick_dump_every must be a positive integer')
        if type(header.get('recorded_tick_count')) is not int or header['recorded_tick_count'] < 0:
            raise ValueError('trace header recorded_tick_count must be a nonnegative integer')
        if type(header.get('tick_hashes_continuous')) is not bool:
            raise ValueError('trace header tick_hashes_continuous must be boolean')
    exchanges: list[dict[str, Any]] = []
    for index, row in enumerate(rows[1:], 1):
        if row.get('type') != 'exchange':
            raise ValueError(f'trace row {index + 1} is not an exchange')
        sequence = row.get('sequence')
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence != index - 1:
            raise ValueError(f'trace exchange {index} has invalid sequence')
        if not isinstance(row.get('response'), Mapping):
            raise ValueError(f'trace exchange {index} response must be an object')
        if 'frame' in row and (not isinstance(row['frame'], Mapping)):
            raise ValueError(f'trace exchange {index} frame must be an object')
        exchanges.append(row)
    return (header, exchanges)
__all__ = ['TRACE_PROTOCOL', 'TRACE_SCHEMA', 'TICK_DUMP_EVERY', 'TraceExchange', 'TraceRecorder', 'read_trace']
