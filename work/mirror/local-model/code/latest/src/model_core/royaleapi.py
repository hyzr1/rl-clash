from __future__ import annotations
from dataclasses import dataclass
import hashlib
import itertools
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping
from .cards import CardRegistry
from .model import Action, Team
from .replay import Replay, ReplayHeader
ARENA_WIDTH_UNITS = 18000
ARENA_HEIGHT_UNITS = 32000
_FORM_SUFFIX = re.compile('(?:[-_](?:ev\\d+|hero))$', re.IGNORECASE)
_DEAL_PERMUTATION_INDEXES = tuple(itertools.permutations(range(8)))
_ROYALEAPI_TO_LOGIC_KEY = {'elite-barbarians': 'AngryBarbarians', 'guards': 'SkeletonWarriors', 'executioner': 'AxeMan', 'bandit': 'Bandit', 'barbarian-barrel': 'BarbLog', 'royal-ghost': 'Ghost', 'ghost': 'Ghost', 'the-log': 'Log', 'ice-spirit': 'IceSpirit', 'fire-spirit': 'FireSpirit', 'electro-spirit': 'ElectroSpirit', 'heal-spirit': 'HealSpirit', 'rune-giant': 'RuneGiant', 'spirit-empress': 'SpiritEmpress', 'void': 'Void'}

def _decode_json(value: Any) -> dict[str, Any]:
    current = value
    for _ in range(4):
        if isinstance(current, dict):
            return current
        if not isinstance(current, str):
            break
        current = json.loads(current)
    raise ValueError('RoyaleAPI row does not contain a JSON object payload')

def _key(value: str | None) -> str:
    return re.sub('[^a-z0-9]', '', str(value or '').casefold())

def _card_entry_key(entry: Any) -> str:
    if isinstance(entry, Mapping):
        return str(entry.get('card_key') or entry.get('key') or entry.get('name') or '')
    return str(entry or '')

def base_card_key(value: str | None) -> str:
    normalized = str(value or '').casefold().replace('_', '-')
    return _FORM_SUFFIX.sub('', normalized)

def _deck_card_for_event(card_key: str, deck: tuple[str, ...]) -> str:
    exact = next((card for card in deck if _key(card) == _key(card_key)), None)
    if exact is not None:
        return exact
    base = base_card_key(card_key)
    variants = [card for card in deck if base_card_key(card) == base]
    return variants[0] if len(variants) == 1 else card_key

def _resolve_registry_key(card_key: str, registry: CardRegistry | None) -> str:
    if registry is None:
        return card_key
    if card_key in registry:
        return registry.get(card_key).card_id
    public_key = base_card_key(card_key)
    alias = _ROYALEAPI_TO_LOGIC_KEY.get(public_key)
    if alias and alias in registry:
        return registry.get(alias).card_id
    folded = _key(card_key)
    base = _key(base_card_key(card_key))
    for card in registry:
        if _key(card.card_id) in {folded, base} or _key(card.name) in {folded, base}:
            return card.card_id
    raise KeyError(f'RoyaleAPI card is absent from the loaded registry: {card_key}')

@dataclass(frozen=True)
class RoyaleAPIEvent:
    source_index: int
    kind: str
    side: Team
    source_tick: int
    execution_tick: int | None
    card_key: str | None
    x: float | None
    y: float | None
    raw_x: int | None
    raw_y: int | None
    data_i: int | None
    form_at_play: str | None = None
    deck_card_key_candidates: tuple[str, ...] = ()
    ability_candidates: tuple[str, ...] = ()

@dataclass(frozen=True)
class DealInference:
    deck: tuple[str, ...]
    opening_hand: tuple[str, ...]
    queue: tuple[str, ...]
    slots: tuple[int, ...]
    candidate_search_count: int
    selection_seed: int

@dataclass
class RoyaleAPIReplay:
    replay_tag: str
    payload: dict[str, Any]
    events: list[RoyaleAPIEvent]
    decks: dict[Team, tuple[str, ...]]
    warnings: list[str]

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> 'RoyaleAPIReplay':
        outer = dict(row)
        payload = _decode_json(outer.get('payload_json', outer))
        battle = payload.get('battle', {})
        decks: dict[Team, tuple[str, ...]] = {}
        for side, name in ((Team.BLUE, 'team'), (Team.RED, 'opponent')):
            players = battle.get(name, {}).get('players', []) if isinstance(battle.get(name), dict) else []
            if players:
                deck_rows = players[0].get('deck', [])
            else:
                deck_rows = payload.get('decks', {}).get(name, []) if isinstance(payload.get('decks'), dict) else []
            if not deck_rows:
                raise ValueError(f'RoyaleAPI payload has no {name} player/deck')
            deck = tuple((_card_entry_key(card) for card in deck_rows))
            if len(deck) != 8 or any((not card for card in deck)):
                raise ValueError(f'RoyaleAPI {name} deck is not a complete eight-card deck')
            decks[side] = deck
        warnings: list[str] = []
        events: list[RoyaleAPIEvent] = []
        raw_events = payload.get('events') or payload.get('replay_events')
        if not isinstance(raw_events, list) and isinstance(payload.get('replay'), dict):
            raw_events = payload['replay'].get('events') or payload['replay'].get('replay_events')
        if not isinstance(raw_events, list):
            raw_events = []
        for index, raw in enumerate(raw_events):
            if not isinstance(raw, dict):
                warnings.append(f'event {index}: event is not an object')
                continue
            kind = str(raw.get('kind') or raw.get('event_type') or ('play_card' if raw.get('card_key') or raw.get('data-c') or raw.get('data_c') else 'unknown'))
            side_value = str(raw.get('side', raw.get('data-s', raw.get('data_s', '')))).casefold()
            side = Team.BLUE if side_value in {'team', 't', 'blue', '0', 'player0'} else Team.RED if side_value in {'opponent', 'o', 'red', '1', 'player1'} else None
            if side is None:
                warnings.append(f'event {index}: unknown side')
                continue
            source_fields = raw.get('source_fields') or {}
            if not isinstance(source_fields, dict):
                source_fields = {}
            source_tick = raw.get('replay_tick_20hz', raw.get('data-t', raw.get('data_t', source_fields.get('data_t'))))
            if source_tick is None:
                warnings.append(f'event {index}: missing data-t')
                continue
            raw_x = raw.get('data-x', raw.get('data_x', raw.get('raw_x', source_fields.get('data_x'))))
            raw_y = raw.get('data-y', raw.get('data_y', raw.get('raw_y', source_fields.get('data_y'))))
            data_i = raw.get('data-i', raw.get('data_i', source_fields.get('data_i')))
            x = y = None
            if raw.get('native_x') is not None and raw.get('native_y') is not None:
                x, y = (int(raw['native_x']) / 1000.0, int(raw['native_y']) / 1000.0)
            elif raw_x is not None and raw_y is not None and (data_i in (0, 1, '0', '1')):
                if int(data_i) == 0:
                    native_x, native_y = (int(raw_x), ARENA_HEIGHT_UNITS - int(raw_y))
                else:
                    native_x, native_y = (ARENA_WIDTH_UNITS - int(raw_x), int(raw_y))
                x, y = (native_x / 1000.0, native_y / 1000.0)
            elif raw_x is not None and raw_y is not None:
                x, y = (int(raw_x) / 1000.0, int(raw_y) / 1000.0)
            elif kind == 'play_card':
                warnings.append(f'event {index}: play has no raw/data-i coordinates')
            card_key = raw.get('card_key') or raw.get('data-c') or raw.get('data_c')
            if not card_key:
                card_key = source_fields.get('timeline_card_key') or source_fields.get('data_c')
            if card_key in (None, '_invalid'):
                card_key = None
            abilities = tuple((str(item) for item in raw.get('ability_source_candidates') or () if item))
            if raw.get('data-ability') in (1, '1', True) or raw.get('data_ability') in (1, '1', True):
                abilities = abilities or ('data-ability',)
                if kind == 'play_card':
                    kind = 'activate_ability'
            execution_tick = int(source_tick) + 1 if kind in {'play_card', 'activate_ability'} else None
            events.append(RoyaleAPIEvent(source_index=int(raw.get('source_index', index)), kind=kind, side=side, source_tick=int(source_tick), execution_tick=execution_tick, card_key=str(card_key) if card_key is not None else None, x=x, y=y, raw_x=int(raw_x) if raw_x is not None else None, raw_y=int(raw_y) if raw_y is not None else None, data_i=int(data_i) if data_i is not None else None, form_at_play=str(raw.get('form_at_play')) if raw.get('form_at_play') is not None else None, deck_card_key_candidates=tuple((str(item) for item in raw.get('deck_card_key_candidates') or () if item)), ability_candidates=abilities))
        return cls(replay_tag=str(outer.get('replay_tag') or payload.get('source', {}).get('replay_tag') or 'unknown'), payload=payload, events=events, decks=decks, warnings=warnings)

    @classmethod
    def load_jsonl(cls, path: str | Path) -> list['RoyaleAPIReplay']:
        result: list[RoyaleAPIReplay] = []
        for line_number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            try:
                result.append(cls.from_row(json.loads(line)))
            except (ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f'invalid RoyaleAPI row at line {line_number}: {exc}') from exc
        return result

    def _play_events(self, side: Team) -> list[RoyaleAPIEvent]:
        return [event for event in self.events if event.side is side and event.kind == 'play_card' and event.card_key]

    def infer_deal(self, side: Team) -> DealInference:
        deck = self.decks[side]
        plays = [_deck_card_for_event(event.card_key or '', deck) for event in self._play_events(side)]
        if len(set(deck)) != len(deck):
            raise ValueError(f'{self.replay_tag}: duplicate card in {side.name} deck')
        seed = int.from_bytes(hashlib.sha256(f'{self.replay_tag}:{int(side)}'.encode()).digest()[:8], 'big')
        start = seed % len(_DEAL_PERMUTATION_INDEXES)
        for attempts in range(1, len(_DEAL_PERMUTATION_INDEXES) + 1):
            indexes = _DEAL_PERMUTATION_INDEXES[(start + attempts - 1) % len(_DEAL_PERMUTATION_INDEXES)]
            order = tuple((deck[index] for index in indexes))
            hand = list(order[:4])
            queue = list(order[4:])
            slots: list[int] = []
            valid = True
            for played in plays:
                matches = [slot for slot, card in enumerate(hand) if base_card_key(card) == base_card_key(played)]
                if len(matches) != 1:
                    valid = False
                    break
                slot = matches[0]
                slots.append(slot)
                drawn = queue.pop(0)
                queue.append(hand[slot])
                hand[slot] = drawn
            if valid:
                return DealInference(order, order[:4], order[4:], tuple(slots), attempts, seed)
        raise ValueError(f'{self.replay_tag}: no legal hidden deal fits {side.name} play sequence')

    def to_replay(self, *, registry: CardRegistry | None=None, tick_offset: int=1) -> tuple[Replay, dict[str, Any]]:
        if tick_offset < 0:
            raise ValueError('tick_offset must be non-negative')
        inferences = {side: self.infer_deal(side) for side in Team}
        resolved_decks = {str(int(side)): [_resolve_registry_key(card, registry) for card in self.decks[side]] for side in Team}
        actions: list[Action] = []
        play_counts = {side: 0 for side in Team}
        unsupported: list[dict[str, Any]] = []
        for event in sorted(self.events, key=lambda item: (item.source_tick, item.source_index)):
            if event.kind == 'play_card' and event.card_key:
                side = event.side
                inference = inferences[side]
                count = play_counts[side]
                if count >= len(inference.slots):
                    raise ValueError(f'{self.replay_tag}: internal deal slot underflow')
                slot = inference.slots[count]
                play_counts[side] += 1
                card = _resolve_registry_key(_deck_card_for_event(event.card_key, self.decks[side]), registry)
                if event.x is None or event.y is None:
                    unsupported.append({'source_index': event.source_index, 'kind': event.kind, 'reason': 'missing_coordinates'})
                    continue
                actions.append(Action(tick=int(event.source_tick) + tick_offset, team=side, slot=slot, x=event.x, y=event.y))
                continue
            if event.kind == 'activate_ability':
                unsupported.append({'source_index': event.source_index, 'kind': event.kind, 'reason': 'ability_runtime_not_modeled', 'candidates': list(event.ability_candidates), 'source_tick': event.source_tick})
        header = ReplayHeader(schema=2, engine_version='model-core/0.1', card_set_version='royaleapi-public-markers', tick_rate=20, seed=0, decks=resolved_decks, opening_hands={str(int(side)): [_resolve_registry_key(card, registry) for card in inferences[side].opening_hand] for side in Team}, draw_queues={str(int(side)): [_resolve_registry_key(card, registry) for card in inferences[side].queue] for side in Team})
        replay = Replay(header, actions)
        source_battle = self.payload.get('battle', {}) if isinstance(self.payload.get('battle'), dict) else self.payload
        source_decks: dict[str, list[dict[str, Any]]] = {}
        for side, name in ((Team.BLUE, 'team'), (Team.RED, 'opponent')):
            side_value = source_battle.get(name, {}) if isinstance(source_battle, dict) else {}
            players = side_value.get('players', []) if isinstance(side_value, dict) else []
            if players:
                deck_rows = players[0].get('deck', [])
            else:
                deck_rows = self.payload.get('decks', {}).get(name, []) if isinstance(self.payload.get('decks'), dict) else []
            source_decks[str(int(side))] = []
            for card in deck_rows:
                if isinstance(card, Mapping):
                    source_decks[str(int(side))].append({'card_key': _card_entry_key(card), 'name': card.get('name'), 'level': card.get('level')})
                else:
                    source_decks[str(int(side))].append({'card_key': _card_entry_key(card), 'name': None, 'level': None})
        result_raw = source_battle.get('result') if isinstance(source_battle, dict) else None
        result_value = result_raw.get('winner_side') or result_raw.get('winnerSide') if isinstance(result_raw, dict) else result_raw
        team_crowns = result_raw.get('team_crowns') if isinstance(result_raw, dict) else None
        opponent_crowns = result_raw.get('opponent_crowns') if isinstance(result_raw, dict) else None
        if team_crowns is None:
            team_crowns = source_battle.get('team_crowns')
        if opponent_crowns is None:
            opponent_crowns = source_battle.get('opponent_crowns')
        if isinstance(source_battle.get('team'), dict):
            team_crowns = team_crowns if team_crowns is not None else source_battle['team'].get('crowns')
        if isinstance(source_battle.get('opponent'), dict):
            opponent_crowns = opponent_crowns if opponent_crowns is not None else source_battle['opponent'].get('crowns')
        report = {'schema': 'royaleapi-adapter-report.v1', 'replay_tag': self.replay_tag, 'source_marker': 'replay_tick_20hz/data-t', 'execution_tick_offset': tick_offset, 'coordinate_transform': 'data_i=0: (x,32000-y); data_i=1: (18000-x,y), then /1000', 'deal_inference': {str(int(side)): {'candidate_search_count': inferences[side].candidate_search_count, 'candidate_count': None, 'candidate_count_note': 'not exhaustively enumerated; first compatible stable-hash candidate selected', 'selection_seed': inferences[side].selection_seed, 'opening_hand': list(inferences[side].opening_hand), 'queue': list(inferences[side].queue)} for side in Team}, 'play_events': sum((1 for event in self.events if event.kind == 'play_card')), 'source_decks': {str(int(side)): source_decks[str(int(side))] for side in Team}, 'source_battle_metadata': {'battle_type': source_battle.get('battle_type'), 'game_mode': source_battle.get('game_mode'), 'result': result_value, 'team_crowns': team_crowns, 'opponent_crowns': opponent_crowns, 'duration_seconds': self.payload.get('replay', {}).get('duration', {}).get('timeline_seconds')}, 'source_event_manifest': [{'source_index': event.source_index, 'kind': event.kind, 'side': int(event.side), 'source_tick': event.source_tick, 'execution_tick_candidate': event.execution_tick, 'card_key': event.card_key, 'form_at_play': event.form_at_play, 'deck_card_key_candidates': list(event.deck_card_key_candidates), 'raw_x': event.raw_x, 'raw_y': event.raw_y, 'data_i': event.data_i, 'native_x_tile': event.x, 'native_y_tile': event.y, 'ability_source_candidates': list(event.ability_candidates)} for event in self.events], 'ability_events': sum((1 for event in self.events if event.kind == 'activate_ability')), 'unsupported_events': unsupported, 'warnings': self.warnings, 'training_admissible': False, 'admission_reason': 'public markers lack native state, RNG/opening-hand proof, and verified ability semantics'}
        return (replay, report)

def load_replays(path: str | Path) -> list[RoyaleAPIReplay]:
    return RoyaleAPIReplay.load_jsonl(path)

def iter_replay_rows(path: str | Path, *, batch_size: int=512):
    source = Path(path)
    if source.is_dir() or source.suffix.casefold() == '.parquet':
        try:
            import pyarrow.dataset as ds
        except ImportError as exc:
            raise RuntimeError('Parquet input requires `pip install model-core[parquet]`') from exc
        dataset = ds.dataset(str(source), format='parquet')
        available = set(dataset.schema.names)
        columns = [name for name in ('replay_tag', 'payload_json', 'battle_type', 'game_mode', 'result', 'team_crowns', 'opponent_crowns', 'event_count', 'warning_count') if name in available]
        if 'payload_json' not in columns:
            raise ValueError('RoyaleAPI Parquet replay table is missing payload_json')
        for batch in dataset.scanner(columns=columns, batch_size=batch_size).to_batches():
            yield from batch.to_pylist()
        return
    with source.open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'invalid JSONL row at line {line_number}') from exc
__all__ = ['DealInference', 'RoyaleAPIEvent', 'RoyaleAPIReplay', 'base_card_key', 'iter_replay_rows', 'load_replays']
