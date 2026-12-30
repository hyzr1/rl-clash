from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Any, Mapping
from .logic_catalog import LogicCatalog, LogicRecord
TICKS_PER_SECOND = 20

def _number(value: Any, default: float=0.0) -> float:
    if isinstance(value, Mapping):
        value = value.get('BaseDamage', value.get('Damage', default))
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

def _text(value: Any) -> str | None:
    return None if value in (None, '') else str(value)

def _bool(value: Any) -> bool:
    return bool(value is True or (isinstance(value, str) and value.casefold() == 'true'))

def _list(value: Any) -> tuple[str, ...]:
    if isinstance(value, (tuple, list)):
        return tuple((str(item) for item in value))
    if value in (None, ''):
        return ()
    return (str(value),)

@dataclass(frozen=True)
class ProjectileSpec:
    name: str
    source: str
    speed_source: float | None
    speed_tiles_per_tick: float | None
    damage: float | None
    radius_tiles: float | None
    gravity_source: float | None
    homing: bool
    only_enemies: bool
    aoe_to_air: bool
    aoe_to_ground: bool
    target_buff: str | None
    chained_hit_radius_tiles: float | None
    chained_hit_count: int | None
    spawn_character: str | None
    spawn_character_count: int | None
    spawn_delay_ticks: int | None
    pushback_tiles: float | None
    unresolved_fields: tuple[str, ...] = ()

    @classmethod
    def from_record(cls, record: LogicRecord) -> 'ProjectileSpec':
        v = record.values
        speed = _number(v.get('Speed'), None)
        radius = _number(v.get('Radius'), None)
        gravity = _number(v.get('Gravity'), None)
        chained_radius = _number(v.get('ChainedHitRadius'), None)
        pushback = _number(v.get('Pushback'), None)
        damage = _number(v.get('Damage'), None)
        spawn_delay = _number(v.get('SpawnCharacterDeployTime'), None)
        count = _number(v.get('SpawnCharacterCount'), None)
        chain_count = _number(v.get('ChainedHitCount'), None)
        unresolved = tuple((key for key in ('DeflectBehaviour', 'use360Frames', 'ProjectileRange') if key in v))
        return cls(name=record.name, source=record.source, speed_source=speed, speed_tiles_per_tick=None if speed is None else speed / 1000.0 / TICKS_PER_SECOND, damage=damage, radius_tiles=None if radius is None else radius / 1000.0, gravity_source=gravity, homing=_bool(v.get('Homing')), only_enemies=_bool(v.get('OnlyEnemies')), aoe_to_air=_bool(v.get('AoeToAir')), aoe_to_ground=_bool(v.get('AoeToGround')), target_buff=_text(v.get('TargetBuff')), chained_hit_radius_tiles=None if chained_radius is None else chained_radius / 1000.0, chained_hit_count=None if chain_count is None else int(chain_count), spawn_character=_text(v.get('SpawnCharacter')), spawn_character_count=None if count is None else int(count), spawn_delay_ticks=None if spawn_delay is None else max(0, round(spawn_delay / 1000.0 * TICKS_PER_SECOND)), pushback_tiles=None if pushback is None else pushback / 1000.0, unresolved_fields=unresolved)

@dataclass(frozen=True)
class AreaEffectSpec:
    name: str
    source: str
    life_duration_ticks: int | None
    radius_tiles: float | None
    hit_interval_ticks: int | None
    hit_interval_offset_ticks: int | None
    damage: float | None
    buff: str | None
    buff_duration_ticks: int | None
    filter_name: str | None
    spawn_character: str | None
    spawn_interval_ticks: int | None
    spawn_initial_delay_ticks: int | None
    spawn_time_ticks: int | None
    on_starting_action: str | None
    cap_buff_time_to_life: bool
    unresolved_fields: tuple[str, ...] = ()
    spawn_randomize_sequence: bool = False

    @classmethod
    def from_record(cls, record: LogicRecord) -> 'AreaEffectSpec':
        v = record.values

        def ticks(key: str) -> int | None:
            value = _number(v.get(key), None)
            return None if value is None else max(0, round(value / 1000.0 * TICKS_PER_SECOND))
        unresolved = tuple((key for key in ('FollowBehaviour', 'SpawnRandomizeSequence', 'ParentGOAsSource') if key in v))
        return cls(name=record.name, source=record.source, life_duration_ticks=ticks('LifeDuration'), radius_tiles=None if 'Radius' not in v else _number(v.get('Radius')) / 1000.0, hit_interval_ticks=ticks('HitSpeed'), hit_interval_offset_ticks=ticks('HitSpeedOffset'), damage=_number(v.get('Damage'), None), buff=_text(v.get('Buff')), buff_duration_ticks=ticks('BuffTime'), filter_name=_text(v.get('Filter')), spawn_character=_text(v.get('SpawnCharacter')), spawn_interval_ticks=ticks('SpawnInterval'), spawn_initial_delay_ticks=ticks('SpawnInitialDelay'), spawn_time_ticks=ticks('SpawnTime'), on_starting_action=_text(v.get('OnStartingAction')), cap_buff_time_to_life=_bool(v.get('CapBuffTimeToAreaEffectTime')), unresolved_fields=unresolved, spawn_randomize_sequence=_bool(v.get('SpawnRandomizeSequence')))

@dataclass(frozen=True)
class BuffSpec:
    name: str
    source: str
    duration_ticks: int | None
    hit_speed_multiplier: float | None
    movement_speed_multiplier: float | None
    spawn_speed_multiplier: float | None
    damage_multiplier: float | None
    hitpoint_multiplier: float | None
    shield: int | None
    remove_on_attack: bool
    stacking: bool
    filter_name: str | None
    damage_per_second: float | None
    hit_frequency_ticks: int | None
    unresolved_fields: tuple[str, ...] = ()

    @classmethod
    def from_record(cls, record: LogicRecord) -> 'BuffSpec':
        v = record.values
        duration = _number(v.get('BuffTime', v.get('Duration')), None)
        frequency = _number(v.get('HitFrequency'), None)

        def percent(key: str) -> float | None:
            value = _number(v.get(key), None)
            return None if value is None else 1.0 + value / 100.0
        unresolved = tuple((key for key in ('EnableStacking', 'ContinuousEffect', 'RemoveOnAttack') if key in v))
        return cls(name=record.name, source=record.source, duration_ticks=None if duration is None else max(0, round(duration / 1000.0 * TICKS_PER_SECOND)), hit_speed_multiplier=percent('HitSpeedMultiplier'), movement_speed_multiplier=percent('SpeedMultiplier'), spawn_speed_multiplier=percent('SpawnSpeedMultiplier'), damage_multiplier=percent('DamageMultiplier') if 'DamageMultiplier' in v else None, hitpoint_multiplier=percent('HitpointMultiplier'), shield=None if 'Shield' not in v else int(_number(v.get('Shield'))), remove_on_attack=_bool(v.get('RemoveOnAttack')), stacking=_bool(v.get('EnableStacking')), filter_name=_text(v.get('Filter')) or _text(v.get('FilterName')), damage_per_second=_number(v.get('DamagePerSecond'), None), hit_frequency_ticks=None if frequency is None else max(0, round(frequency / 1000.0 * TICKS_PER_SECOND)), unresolved_fields=unresolved)

@dataclass(frozen=True)
class ActionSpec:
    name: str
    source: str
    class_type: str | None
    delay_ticks: int | None
    spawn_type: str | None
    spawn_data: str | None
    parent_as_source: bool
    sub_actions: tuple[str, ...]
    condition: str | None
    unresolved_fields: tuple[str, ...] = ()

    @classmethod
    def from_record(cls, record: LogicRecord) -> 'ActionSpec':
        v = record.values
        delay = _number(v.get('ActionDelay'), None)
        unresolved = tuple((key for key in ('Condition', 'SubActions') if key in v))
        return cls(name=record.name, source=record.source, class_type=_text(v.get('ClassType')), delay_ticks=None if delay is None else max(0, round(delay / 1000.0 * TICKS_PER_SECOND)), spawn_type=_text(v.get('SpawnType')), spawn_data=_text(v.get('SpawnData')), parent_as_source=_bool(v.get('ParentGOAsSource')), sub_actions=_list(v.get('SubActions')), condition=_text(v.get('Condition')), unresolved_fields=unresolved)

@dataclass(frozen=True)
class TargetFilterSpec:
    name: str
    source: str
    match_enemy: bool
    match_own: bool
    match_characters: bool
    excluded_filters: tuple[str, ...]
    filter_tags: tuple[str, ...]
    unresolved_fields: tuple[str, ...] = ()

    @classmethod
    def from_record(cls, record: LogicRecord) -> 'TargetFilterSpec':
        v = record.values
        tags = tuple((tag for tag in re_split_tags(v.get('FilterTags')) if tag))
        unresolved = tuple((key for key in ('FilterDescriptionTID',) if key in v))
        return cls(record.name, record.source, _bool(v.get('MatchTeamEnemy')), _bool(v.get('MatchTeamOwn')), _bool(v.get('MatchTypeCharacters')), _list(v.get('Filters')), tags, unresolved)

    def accepts(self, *, same_team: bool, is_character: bool, tags: set[str] | frozenset[str]=frozenset(), flying: bool=False, building: bool=False) -> bool:
        if self.match_enemy and same_team:
            return False
        if self.match_own and (not same_team):
            return False
        if self.match_characters and (not is_character):
            return False
        active = set(tags)
        if flying:
            active.add('Flying')
        if building:
            active.add('Buildings')
        if set(self.excluded_filters).intersection(active):
            return False
        return True

def re_split_tags(value: Any) -> tuple[str, ...]:
    if value in (None, ''):
        return ()
    return tuple((item.strip() for item in str(value).replace(',', ' ').split() if item.strip()))

def mechanic_specs(catalog: LogicCatalog) -> dict[str, dict[str, Any]]:
    return {'projectiles': {name: ProjectileSpec.from_record(record) for name, record in catalog.projectiles.items()}, 'area_effects': {name: AreaEffectSpec.from_record(record) for name, record in catalog.area_effects.items()}, 'buffs': {name: BuffSpec.from_record(record) for name, record in catalog.buffs.items()}, 'actions': {name: ActionSpec.from_record(record) for name, record in catalog.actions.items()}, 'filters': {name: TargetFilterSpec.from_record(record) for name, record in catalog.filters.items()}}
__all__ = ['ActionSpec', 'AreaEffectSpec', 'BuffSpec', 'ProjectileSpec', 'TargetFilterSpec', 'mechanic_specs']
