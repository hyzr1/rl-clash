from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable
from .model import CardDefinition, TargetType, UnitKind

class CardRegistry:

    def __init__(self, cards: Iterable[CardDefinition]=(), *, source_version: str='') -> None:
        self._cards = {card.card_id: card for card in cards}
        self.source_version = source_version
        self._folded = {card.card_id.casefold(): card.card_id for card in cards}

    def add(self, card: CardDefinition) -> None:
        if card.card_id in self._cards:
            raise ValueError(f'duplicate card id: {card.card_id}')
        self._cards[card.card_id] = card
        folded = card.card_id.casefold()
        if folded in self._folded and self._folded[folded] != card.card_id:
            raise ValueError(f'case-insensitive duplicate card id: {card.card_id}')
        self._folded[folded] = card.card_id

    def get(self, card_id: str) -> CardDefinition:
        try:
            return self._cards[card_id]
        except KeyError as exc:
            canonical = self._folded.get(card_id.casefold())
            if canonical is not None:
                return self._cards[canonical]
            raise KeyError(f'unknown card id: {card_id}') from exc

    def __contains__(self, card_id: str) -> bool:
        return card_id in self._cards

    def __iter__(self):
        return iter(self._cards.values())

    @classmethod
    def from_json(cls, path: str | Path) -> 'CardRegistry':
        raw = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(raw, list):
            raise ValueError('card file must contain a JSON list')
        cards = []
        source_version = ''
        for item in raw:
            data = dict(item)
            source = data.pop('source', None) or {}
            if not source_version:
                source_version = str(source.get('card_set_version') or '')
            data.setdefault('playable', not bool(source.get('not_in_build')))
            if isinstance(data.get('buff_ids'), list):
                data['buff_ids'] = tuple(data['buff_ids'])
            if isinstance(data.get('action_graph'), list):
                data['action_graph'] = tuple(data['action_graph'])
            data['kind'] = UnitKind(data.get('kind', 'troop'))
            data['target'] = TargetType(data.get('target', 'both'))
            cards.append(CardDefinition(**data))
        return cls(cards, source_version=source_version)

def default_registry() -> CardRegistry:
    return CardRegistry([CardDefinition('knight', 'Knight', UnitKind.TROOP, 3, 1200, 160, 20, 0.08, 1.0, target=TargetType.GROUND), CardDefinition('archer', 'Archer', UnitKind.TROOP, 3, 420, 100, 24, 0.07, 5.0, target=TargetType.BOTH, projectile_speed=30, projectile_lifetime=120), CardDefinition('giant', 'Giant', UnitKind.TROOP, 5, 2600, 220, 28, 0.045, 1.0, target=TargetType.BUILDINGS), CardDefinition('goblins', 'Goblins', UnitKind.TROOP, 2, 260, 90, 18, 0.11, 0.8, target=TargetType.GROUND, count=3), CardDefinition('fireball', 'Fireball', UnitKind.SPELL, 4, damage=420, area_radius=2.2, target=TargetType.BOTH), CardDefinition('cannon', 'Cannon', UnitKind.BUILDING, 3, 800, 120, 20, 0.0, 5.5, target=TargetType.GROUND, lifetime=600), CardDefinition('minions', 'Minions', UnitKind.TROOP, 3, 300, 110, 18, 0.1, 0.9, target=TargetType.BOTH, flying=True, count=3), CardDefinition('ice_spirit', 'Ice Spirit', UnitKind.TROOP, 1, 180, 100, 22, 0.12, 1.0, target=TargetType.BOTH)])
