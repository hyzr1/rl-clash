from __future__ import annotations
import json
import warnings
from pathlib import Path
from typing import Any
from .model import TargetType, Team, Tower
DEFAULT_STATS_PATH = Path(__file__).resolve().parents[2] / 'data' / 'tower_stats.json'
SCHEMA = 2
TOWER_FIELDS = ('tower_id', 'team', 'kind', 'position', 'position_source', 'hitpoints', 'damage', 'hit_speed_ticks', 'attack_range', 'radius', 'projectile_speed_milli_per_tick', 'target', 'sources')
POSITION_SOURCES = ('logic', 'engine_existing')
SOURCED_FIELDS = ('position', 'hitpoints', 'damage', 'hit_speed_ms', 'hit_speed_ticks', 'attack_range', 'radius', 'projectile', 'projectile_speed_milli_per_tick', 'targets_air', 'targets_ground', 'target')
LEVELING_FIELDS = ('hitpoints_by_level', 'hitpoints_observed_counts', 'hitpoints_sources', 'damage_leveling', 'max_tower_level')
TOWER_KINDS = ('king', 'princess')
_TEAM_BY_NAME = {'Blue': Team.BLUE, 'Red': Team.RED}
_TARGET_BY_NAME = {'both': TargetType.BOTH, 'air': TargetType.AIR, 'ground': TargetType.GROUND, 'buildings': TargetType.BUILDINGS}

def load_tower_stats(path: str | Path | None=None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_STATS_PATH
    if not target.is_file():
        raise FileNotFoundError(f'z0438a9{target}zf43f26 python3 tools/generate_tower_stats.py zae4a0c')
    try:
        data = json.loads(target.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise ValueError(f'{target} z4bb8d2 JSONz570462{exc}') from exc
    if not isinstance(data, dict):
        raise ValueError(f'{target} zb0c907 {type(data).__name__}')
    if data.get('schema') != SCHEMA:
        raise ValueError(f"{target} z0746bd schema zb7ac35 {SCHEMA}z373caa {data.get('schema')!r}")
    leveling = data.get('leveling')
    if not isinstance(leveling, dict):
        raise ValueError(f'{target} z568323 leveling zc865b5')
    missing_leveling = [field for field in LEVELING_FIELDS if field not in leveling]
    if missing_leveling:
        raise ValueError(f"{target} z0746bd leveling z9956d1{', '.join(missing_leveling)}")
    if leveling['damage_leveling'] != 'unmeasured':
        raise ValueError(f"{target} z0746bd leveling.damage_leveling zb7ac35 'unmeasured'z0a86b6 {leveling['damage_leveling']!r}")
    by_level = leveling['hitpoints_by_level']
    counts = leveling['hitpoints_observed_counts']
    level_sources = leveling['hitpoints_sources']
    for kind in TOWER_KINDS:
        for name, book in (('hitpoints_by_level', by_level), ('hitpoints_observed_counts', counts), ('hitpoints_sources', level_sources)):
            if not isinstance(book, dict) or not isinstance(book.get(kind), dict) or (not book[kind]):
                raise ValueError(f'{target} z0746bd leveling.{name} z568323 {kind} z3dbbfa')
        if set(by_level[kind]) != set(counts[kind]) or set(by_level[kind]) != set(level_sources[kind]):
            raise ValueError(f'{target} z0746bd leveling zc5a8f4 {kind} zc55e06 by_level/observed_counts/sources z4f88fb')
        for level_key, value in by_level[kind].items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{target} z0746bd leveling.hitpoints_by_level.{kind}[{level_key}] = {value!r} z9feca9')
            samples = counts[kind][level_key]
            if isinstance(samples, bool) or not isinstance(samples, int) or samples < 0:
                raise ValueError(f'{target} z0746bd leveling.hitpoints_observed_counts.{kind}[{level_key}] = {samples!r} z7b5bed')
            if not str(level_sources[kind][level_key]).strip():
                raise ValueError(f'{target} z0746bd leveling.hitpoints_sources.{kind}[{level_key}] zc7478b')
        levels = sorted((int(key) for key in by_level[kind]))
        values = [by_level[kind][str(level)] for level in levels]
        if levels != sorted(levels) or any((left >= right for left, right in zip(values, values[1:]))):
            raise ValueError(f'{target} z0746bd leveling.hitpoints_by_level.{kind} z6ddd3c{dict(zip(levels, values))}')
    maximum = leveling['max_tower_level']
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
        raise ValueError(f'{target} z0746bd leveling.max_tower_level z189fd2 >= 1 zf64cbf {maximum!r}')
    towers = data.get('towers')
    if not isinstance(towers, dict) or not towers:
        raise ValueError(f'{target} z0746bd towers z2ccb07')
    for tower_id, tower in towers.items():
        if not isinstance(tower, dict):
            raise ValueError(f'{target} z0746bd towers.{tower_id} z390e8d')
        missing = [field for field in TOWER_FIELDS if field not in tower]
        if missing:
            raise ValueError(f"{target} z0746bd towers.{tower_id} z9956d1{', '.join(missing)}")
        if tower['tower_id'] != tower_id:
            raise ValueError(f"{target} z0746bd towers.{tower_id}.tower_id = {tower['tower_id']!r}z617e2e")
        if tower['team'] not in _TEAM_BY_NAME:
            raise ValueError(f"{target} z0746bd towers.{tower_id}.team = {tower['team']!r}z700495 {sorted(_TEAM_BY_NAME)}")
        if tower['target'] not in _TARGET_BY_NAME:
            raise ValueError(f"{target} z0746bd towers.{tower_id}.target = {tower['target']!r}z700495 {sorted(_TARGET_BY_NAME)}")
        if tower['kind'] not in TOWER_KINDS:
            raise ValueError(f"{target} z0746bd towers.{tower_id}.kind = {tower['kind']!r}z700495 {list(TOWER_KINDS)}")
        position = tower['position']
        if not isinstance(position, dict) or not {'x', 'y', 'source'} <= set(position):
            raise ValueError(f'{target} z0746bd towers.{tower_id}.position z5e5683 x / y / source')
        if tower['position_source'] not in POSITION_SOURCES:
            raise ValueError(f"{target} z0746bd towers.{tower_id}.position_source = {tower['position_source']!r}z700495 {list(POSITION_SOURCES)}")
        sources = tower['sources']
        if not isinstance(sources, dict):
            raise ValueError(f'{target} z0746bd towers.{tower_id}.sources z390e8d')
        unsourced = [field for field in SOURCED_FIELDS if field not in sources]
        if unsourced:
            raise ValueError(f"{target} z0746bd towers.{tower_id}.sources z2632ec{', '.join(unsourced)}")
    return data

def _require_level(stats: dict[str, Any], level: int) -> int:
    if isinstance(level, bool) or not isinstance(level, int):
        raise ValueError(f'tower level z02a664 {level!r}')
    maximum = stats['leveling']['max_tower_level']
    if level < 1 or level > maximum:
        raise ValueError(f'tower level zb903e7 1..{maximum}zfaec08 {level}z64cd56 exp_levels.csv zc7e5dd')
    return level

def _level_table(stats: dict[str, Any], tower: dict[str, Any]) -> dict[str, int]:
    kind = tower['kind']
    table = stats['leveling']['hitpoints_by_level'].get(kind)
    if not isinstance(table, dict) or not table:
        raise ValueError(f"leveling.hitpoints_by_level z089f6c {kind!r} z96d076 {tower['tower_id']}zfa354c")
    return table

def hp_at_level(stats: dict[str, Any], tower: dict[str, Any], level: int, *, allow_nearest: bool=False) -> int:
    _require_level(stats, level)
    table = _level_table(stats, tower)
    available = sorted((int(key) for key in table))
    if str(level) in table:
        return int(table[str(level)])
    if not allow_nearest:
        raise ValueError(f"ze8cf91 {tower['tower_id']}z517067{tower['kind']}z5c73a8 {level} zbefc4b {available}zc408bf python3 tools/generate_tower_stats.pyz1363c3 data/il_replay*/replays/*.parquet zdeb235")
    nearest = min(available, key=lambda item: (abs(item - level), item))
    warnings.warn(f"ze8cf91 {tower['tower_id']} z614106 allow_nearestz570462{level} z6755e0 {nearest} zf60f0b{table[str(nearest)]} HPzfa354c", RuntimeWarning, stacklevel=2)
    return int(table[str(nearest)])

def damage_at_level(stats: dict[str, Any], tower: dict[str, Any], level: int) -> int:
    _require_level(stats, level)
    return int(tower['damage'])

def build_towers(stats: dict[str, Any], level: int=1, *, allow_nearest: bool=False) -> dict[str, Tower]:
    _require_level(stats, level)
    towers: dict[str, Tower] = {}
    for tower_id, tower in stats['towers'].items():
        hp = hp_at_level(stats, tower, level, allow_nearest=allow_nearest)
        damage = damage_at_level(stats, tower, level)
        position = tower['position']
        towers[tower_id] = Tower(tower_id, _TEAM_BY_NAME[tower['team']], float(position['x']), float(position['y']), hp, hp, damage, int(tower['hit_speed_ticks']), attack_range=float(tower['attack_range']), target=_TARGET_BY_NAME[tower['target']])
    return towers
