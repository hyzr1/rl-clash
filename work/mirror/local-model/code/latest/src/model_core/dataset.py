from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from .cards import CardRegistry
from .engine import BattleEngine
from .differential import state_hash
from .headless import LinuxReconstructionBackend
from .admission import provenance_envelope
from .model import Action, Team
from .observation import encode_state
from .replay import Replay
DATASET_MANIFEST_SCHEMA = 'cr-transition-dataset-manifest.v1'

@dataclass(frozen=True)
class Transition:
    replay_tick: int
    observation_blue: dict
    observation_red: dict
    action: list[dict]
    terminal: bool
    state_hash: str = ''
    training_admissible: bool = False
    parity_status: str = 'reconstruction_only'

    def to_json(self) -> str:
        row = asdict(self)
        row['provenance'] = provenance_envelope(identity=LinuxReconstructionBackend.DEFAULT_BUILD_IDENTITY.to_dict(), training_admissible=self.training_admissible, parity_status=self.parity_status)
        return json.dumps(row, ensure_ascii=False, separators=(',', ':'))

def iter_transitions(replay: Replay, *, registry: CardRegistry | None=None, max_entities: int=64):
    decks = None
    if replay.header.decks:
        decks = {Team.BLUE: replay.header.decks['0'], Team.RED: replay.header.decks['1']}
    engine = replay.make_engine(BattleEngine(registry, seed=replay.header.seed, decks=decks, ticks_per_second=replay.header.tick_rate))
    by_tick: dict[int, list[Action]] = {}
    for action in replay.actions:
        by_tick.setdefault(action.tick, []).append(action)
    max_tick = max(by_tick, default=0)
    while engine.state.tick <= max_tick and (not engine.state.terminal):
        tick = engine.state.tick
        actions = sorted(by_tick.get(tick, ()), key=lambda item: (int(item.team), item.slot))
        yield Transition(replay_tick=tick, observation_blue=encode_state(engine.state, Team.BLUE, max_entities=max_entities, registry=registry), observation_red=encode_state(engine.state, Team.RED, max_entities=max_entities, registry=registry), action=[action.to_dict() for action in actions], terminal=False, state_hash=state_hash(engine.state))
        engine.step(actions)
    if engine.state.terminal:
        yield Transition(replay_tick=engine.state.tick, observation_blue=encode_state(engine.state, Team.BLUE, max_entities=max_entities, registry=registry), observation_red=encode_state(engine.state, Team.RED, max_entities=max_entities, registry=registry), action=[], terminal=True, state_hash=state_hash(engine.state))

def dataset_manifest(replay: Replay, *, row_count: int, output_path: str | Path) -> dict:
    identity = LinuxReconstructionBackend.DEFAULT_BUILD_IDENTITY.to_dict()
    return {'schema': DATASET_MANIFEST_SCHEMA, 'output_path': str(output_path), 'row_count': int(row_count), 'training_admissible': False, 'parity_status': 'reconstruction_only', 'build_identity': identity, 'provenance': provenance_envelope(identity=identity, training_admissible=False, parity_status='reconstruction_only'), 'replay': {'schema': replay.header.schema, 'engine_version': replay.header.engine_version, 'card_set_version': replay.header.card_set_version, 'tick_rate': replay.header.tick_rate, 'seed': replay.header.seed}}

def export_jsonl(replay_path: str | Path, output_path: str | Path, *, registry: CardRegistry | None=None, max_entities: int=64, manifest_path: str | Path | None=None) -> int:
    replay = Replay.load(replay_path)
    transitions = iter_transitions(replay, registry=registry, max_entities=max_entities)
    count = 0
    with Path(output_path).open('w', encoding='utf-8') as handle:
        for transition in transitions:
            handle.write(transition.to_json() + '\n')
            count += 1
    sidecar = Path(manifest_path) if manifest_path is not None else Path(str(output_path) + '.manifest.json')
    sidecar.write_text(json.dumps(dataset_manifest(replay, row_count=count, output_path=output_path), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return count
__all__ = ['DATASET_MANIFEST_SCHEMA', 'Transition', 'dataset_manifest', 'export_jsonl', 'iter_transitions']
