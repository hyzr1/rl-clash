from __future__ import annotations
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from .sc_data import parse_scalar, read_toml_sections

@dataclass(frozen=True)
class LogicRecord:
    name: str
    source: str
    values: dict[str, Any]

def _sections(path: Path) -> dict[str, dict[str, Any]]:
    return read_toml_sections(path)

def _index_toml(path: Path, prefixes: tuple[str, ...]=()) -> dict[str, LogicRecord]:
    records: dict[str, LogicRecord] = {}
    for section, values in _sections(path).items():
        if prefixes and (not section.startswith(prefixes)):
            continue
        name = section.split('.', 1)[1] if '.' in section else section
        records[name] = LogicRecord(name, str(path), values)
    return records

@dataclass
class LogicCatalog:
    root: Path
    characters: dict[str, LogicRecord]
    projectiles: dict[str, LogicRecord]
    area_effects: dict[str, LogicRecord]
    buffs: dict[str, LogicRecord]
    filters: dict[str, LogicRecord]
    actions: dict[str, LogicRecord]
    timelines: dict[str, list[dict[str, str]]]

    @classmethod
    def load(cls, root: str | Path) -> 'LogicCatalog':
        root = Path(root)
        characters: dict[str, LogicRecord] = {}
        for path in sorted((root / 'characters').glob('*.toml')):
            for section, values in _sections(path).items():
                if section.startswith('CHARACTER.'):
                    name = section.split('.', 1)[1]
                    characters[name] = LogicRecord(name, str(path), values)
        projectiles: dict[str, LogicRecord] = {}
        for path in (root / 'projectiles.toml', root / 'projectiles_evo.toml'):
            if path.exists():
                projectiles.update(_index_toml(path))
        for path in sorted((root / 'characters').glob('*.toml')):
            for section, values in _sections(path).items():
                if section.startswith('PROJECTILE.'):
                    name = section.split('.', 1)[1]
                    projectiles[name] = LogicRecord(name, str(path), values)
        area_effects = _index_toml(root / 'area_effect_objects.toml')
        buffs = _index_toml(root / 'character_buffs.toml')
        for path in sorted((root / 'characters').glob('*.toml')):
            for section, values in _sections(path).items():
                if section.startswith('AEO.'):
                    name = section.split('.', 1)[1]
                    area_effects[name] = LogicRecord(name, str(path), values)
                elif section.startswith('BUFF.'):
                    name = section.split('.', 1)[1]
                    buffs[name] = LogicRecord(name, str(path), values)
        filters = _index_toml(root / 'game_object_filters.toml')
        actions = _index_toml(root / 'actions.toml')
        timelines: dict[str, list[dict[str, str]]] = {}
        path = root / 'battle_timelines.csv'
        if path.exists():
            with path.open(encoding='utf-8', newline='') as handle:
                active: str | None = None
                for row in csv.DictReader(handle):
                    name = row.get('Name') or ''
                    if name == 'string':
                        continue
                    if name:
                        active = name
                        timelines[active] = []
                    if active:
                        timelines[active].append(row)
        return cls(root, characters, projectiles, area_effects, buffs, filters, actions, timelines)

    def character(self, name: str) -> LogicRecord:
        return self.characters[name]

    def projectile_for(self, character: LogicRecord) -> LogicRecord | None:
        name = character.values.get('Projectile')
        return self.projectiles.get(str(name)) if name else None

    def target_filter(self, name: str) -> LogicRecord | None:
        return self.filters.get(name)

    def timing(self, name: str, field: str, *, default: int=0) -> int:
        record = self.characters.get(name) or self.projectiles.get(name) or self.area_effects.get(name)
        if record is None:
            return default
        value = parse_scalar(str(record.values.get(field, '')))
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def coverage(self) -> dict[str, int]:
        return {'characters': len(self.characters), 'projectiles': len(self.projectiles), 'area_effects': len(self.area_effects), 'buffs': len(self.buffs), 'filters': len(self.filters), 'actions': len(self.actions), 'timelines': len(self.timelines)}

def referenced_mechanics(catalog: LogicCatalog) -> dict[str, set[str]]:
    projectiles: set[str] = set()
    buffs: set[str] = set()
    filters: set[str] = set()
    actions: set[str] = set()
    for record in catalog.characters.values():
        if record.values.get('Projectile'):
            projectiles.add(str(record.values['Projectile']))
        if record.values.get('BuffOnDamage'):
            buffs.add(str(record.values['BuffOnDamage']))
    for record in catalog.area_effects.values():
        for key in ('Projectile', 'SpawnsAEO', 'SpawnAreaEffectObject', 'DeathSpell'):
            if record.values.get(key):
                projectiles.add(str(record.values[key]))
        for key in ('Buff', 'OnHitAction'):
            if record.values.get(key):
                buffs.add(str(record.values[key]))
        if record.values.get('Filter'):
            filters.add(str(record.values['Filter']))
    for record in catalog.buffs.values():
        for key in ('OverrideProjectile', 'DeathSpawn', 'SpawnObject'):
            if record.values.get(key):
                projectiles.add(str(record.values[key]))
    for record in catalog.characters.values():
        for key in ('OnStartingAction', 'OnHitAction', 'AttackPushBackEndAction'):
            if record.values.get(key):
                actions.add(str(record.values[key]))
    return {'projectiles': projectiles, 'buffs': buffs, 'filters': filters, 'actions': actions}
