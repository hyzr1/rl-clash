from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from .engine import BattleEngine
from .model import Action, Event, Team
from .timeline import BattleTimeline

@dataclass(frozen=True)
class ReplayHeader:
    schema: int = 1
    engine_version: str = 'model-core/0.1'
    card_set_version: str = 'baseline'
    tick_rate: int = 20
    seed: int = 0
    decks: dict[str, list[str]] | None = None
    opening_hands: dict[str, list[str]] | None = None
    draw_queues: dict[str, list[str]] | None = None

    def to_dict(self) -> dict:
        return {'type': 'header', 'schema': self.schema, 'engine_version': self.engine_version, 'card_set_version': self.card_set_version, 'tick_rate': self.tick_rate, 'seed': self.seed, 'decks': self.decks, 'opening_hands': self.opening_hands, 'draw_queues': self.draw_queues}

@dataclass
class Replay:
    header: ReplayHeader
    actions: list[Action]

    @classmethod
    def load(cls, path: str | Path) -> 'Replay':
        header: ReplayHeader | None = None
        actions: list[Action] = []
        for line_number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'invalid JSON at line {line_number}') from exc
            if row.get('type') == 'header':
                header = ReplayHeader(schema=int(row.get('schema', 1)), engine_version=str(row.get('engine_version', 'unknown')), card_set_version=str(row.get('card_set_version', 'unknown')), tick_rate=int(row.get('tick_rate', 20)), seed=int(row.get('seed', 0)), decks=row.get('decks'), opening_hands=row.get('opening_hands'), draw_queues=row.get('draw_queues'))
            elif row.get('type', 'action') == 'action':
                actions.append(Action.from_dict(row))
            else:
                raise ValueError(f'unknown replay row type at line {line_number}')
        if header is None:
            raise ValueError('replay is missing a header row')
        actions.sort(key=lambda action: (action.tick, int(action.team), action.slot))
        return cls(header, actions)

    def save(self, path: str | Path) -> None:
        rows = [self.header.to_dict()] + [{'type': 'action', **action.to_dict()} for action in self.actions]
        Path(path).write_text('\n'.join((json.dumps(row, ensure_ascii=False, separators=(',', ':')) for row in rows)) + '\n', encoding='utf-8')

    def make_engine(self, engine: BattleEngine | None=None) -> BattleEngine:
        decks = None
        if self.header.decks:
            decks = {Team.BLUE: self.header.decks['0'], Team.RED: self.header.decks['1']}
        hidden = {Team(int(side)): list(cards) for side, cards in (self.header.opening_hands or {}).items()}
        queues = {Team(int(side)): list(cards) for side, cards in (self.header.draw_queues or {}).items()}
        sim = engine or BattleEngine(seed=self.header.seed, decks=decks, ticks_per_second=self.header.tick_rate, timeline=BattleTimeline(), opening_hands=hidden, draw_queues=queues)
        if engine is not None and (decks or hidden or queues):
            sim.decks = decks or sim.decks
            sim.opening_hands = hidden
            sim.draw_queues = queues
            sim.reset()
        return sim

    def run(self, engine: BattleEngine | None=None) -> list[Event]:
        sim = self.make_engine(engine)
        return sim.run(self.actions)

def write_replay(path: str | Path, actions: Iterable[Action], *, seed: int=0, card_set_version: str='baseline', decks: dict[str, list[str]] | None=None, opening_hands: dict[str, list[str]] | None=None, draw_queues: dict[str, list[str]] | None=None) -> None:
    Replay(ReplayHeader(seed=seed, card_set_version=card_set_version, decks=decks, opening_hands=opening_hands, draw_queues=draw_queues), list(actions)).save(path)
