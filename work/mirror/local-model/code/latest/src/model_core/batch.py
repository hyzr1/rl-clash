from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable
from .cards import CardRegistry
from .differential import state_hash
from .engine import BattleEngine
from .replay import Replay
from .sc_data import registry_from_logic_tables
from .timeline import BattleTimeline
from .headless import BuildIdentity, LinuxReconstructionBackend
from .admission import provenance_envelope
BATCH_MANIFEST_SCHEMA = 'cr-replay-batch-manifest.v1'

@dataclass(frozen=True)
class ReplayRunResult:
    path: str
    ok: bool
    tick: int | None = None
    winner: int | None = None
    terminal_reason: str | None = None
    event_count: int = 0
    state_hash: str | None = None
    training_admissible: bool = False
    parity_status: str = 'reconstruction_only'
    build_identity: dict[str, object] | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

def run_replay_file(path: str, *, cards_path: str | None=None, logic_dir: str | None=None, timeline_path: str | None=None) -> ReplayRunResult:
    try:
        replay = Replay.load(path)
        if cards_path and logic_dir:
            raise ValueError('cards_path and logic_dir are mutually exclusive')
        registry = CardRegistry.from_json(cards_path) if cards_path else registry_from_logic_tables(logic_dir) if logic_dir else None
        timeline = BattleTimeline.from_csv(timeline_path, ticks_per_second=replay.header.tick_rate) if timeline_path else None
        engine = BattleEngine(registry, seed=replay.header.seed, ticks_per_second=replay.header.tick_rate, timeline=timeline, time_limit=timeline.duration_ticks if timeline else 3600)
        events = replay.run(engine)
        return ReplayRunResult(path=str(path), ok=True, tick=engine.state.tick, winner=None if engine.state.winner is None else int(engine.state.winner), terminal_reason=engine.state.terminal_reason, event_count=len(events), state_hash=state_hash(engine.state), build_identity=LinuxReconstructionBackend.DEFAULT_BUILD_IDENTITY.to_dict())
    except Exception as exc:
        return ReplayRunResult(path=str(path), ok=False, build_identity=LinuxReconstructionBackend.DEFAULT_BUILD_IDENTITY.to_dict(), error=f'{type(exc).__name__}: {exc}')

def run_batch(paths: Iterable[str | Path], *, workers: int | None=None, cards_path: str | None=None, logic_dir: str | None=None, timeline_path: str | None=None) -> list[ReplayRunResult]:
    path_list = [str(path) for path in paths]
    if not path_list:
        return []
    kwargs = {'cards_path': cards_path, 'logic_dir': logic_dir, 'timeline_path': timeline_path}
    if workers == 1:
        return [run_replay_file(path, **kwargs) for path in path_list]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_replay_file, path, **kwargs) for path in path_list]
        results: list[ReplayRunResult] = []
        for path, future in zip(path_list, futures):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(ReplayRunResult(path=path, ok=False, build_identity=LinuxReconstructionBackend.DEFAULT_BUILD_IDENTITY.to_dict(), error=f'worker_error: {type(exc).__name__}: {exc}'))
        return results

def write_batch_jsonl(results: Iterable[ReplayRunResult], output: str | Path) -> int:
    count = 0
    with Path(output).open('w', encoding='utf-8') as handle:
        for result in results:
            handle.write(json.dumps(result.to_dict(), ensure_ascii=False, separators=(',', ':')) + '\n')
            count += 1
    return count

def batch_manifest(results: Iterable[ReplayRunResult], *, input_paths: Iterable[str | Path]=()) -> dict:
    rows = list(results)
    identities = {json.dumps(row.build_identity, sort_keys=True) for row in rows if row.build_identity}
    parity = sorted({row.parity_status for row in rows})
    identity_list = [json.loads(value) for value in sorted(identities)]
    common_identity = identity_list[0] if len(identity_list) == 1 else identity_list[0] if identity_list else {}
    return {'schema': BATCH_MANIFEST_SCHEMA, 'input_paths': [str(path) for path in input_paths], 'input_count': len(rows), 'ok_count': sum((1 for row in rows if row.ok)), 'failed_count': sum((1 for row in rows if not row.ok)), 'state_hash_count': sum((1 for row in rows if row.state_hash)), 'parity_statuses': parity, 'training_admissible': False, 'admission_status': 'reconstruction_only', 'build_identities': identity_list, 'provenance': provenance_envelope(identity=common_identity, training_admissible=False, parity_status='reconstruction_only'), 'errors': [{'path': row.path, 'error': row.error} for row in rows if not row.ok]}

def write_batch_manifest(results: Iterable[ReplayRunResult], output: str | Path, *, input_paths: Iterable[str | Path]=()) -> dict:
    manifest = batch_manifest(results, input_paths=input_paths)
    Path(output).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest
__all__ = ['BATCH_MANIFEST_SCHEMA', 'ReplayRunResult', 'batch_manifest', 'run_batch', 'run_replay_file', 'write_batch_jsonl', 'write_batch_manifest']
