from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, IntEnum
import re
from typing import Any
MILLITILE_SCALE = 1000
_FORM_SUFFIX = re.compile('(?:[-_](?:ev\\d+|hero))$', re.IGNORECASE)

def base_card_key(value: str | None) -> str:
    normalized = str(value or '').casefold().replace('_', '-')
    return _FORM_SUFFIX.sub('', normalized)

def to_millitile(value: float) -> int:
    return int(round(float(value) * MILLITILE_SCALE))

def from_millitile(value: int) -> float:
    return int(value) / MILLITILE_SCALE

class Team(IntEnum):
    BLUE = 0
    RED = 1

    @property
    def opponent(self) -> 'Team':
        return Team.RED if self is Team.BLUE else Team.BLUE

class _StringEnum(str, Enum):

    def __str__(self) -> str:
        return self.value

class TargetType(_StringEnum):
    GROUND = 'ground'
    AIR = 'air'
    BOTH = 'both'
    BUILDINGS = 'buildings'

class UnitKind(_StringEnum):
    TROOP = 'troop'
    BUILDING = 'building'
    SPELL = 'spell'

@dataclass(frozen=True)
class CardDefinition:
    card_id: str
    name: str
    kind: UnitKind
    elixir: int
    hitpoints: int = 0
    damage: int = 0
    attack_interval: int = 20
    move_speed: float = 0.0
    attack_range: float = 1.0
    radius: float = 0.35
    target: TargetType = TargetType.BOTH
    flying: bool = False
    lifetime: int | None = None
    count: int = 1
    area_radius: float = 0.0
    tower_damage_multiplier: float = 1.0
    damage_over_time: int = 0
    projectile_speed: int = 0
    projectile_lifetime: int | None = None
    projectile_radius: float = 0.0
    area_lifetime: int | None = None
    area_tick_interval: int = 1
    deploy_ticks: int = 0
    projectile_id: str | None = None
    area_effect_id: str | None = None
    area_spawn_character: str | None = None
    area_spawn_interval: int | None = None
    area_spawn_initial_delay: int | None = None
    area_spawn_count: int = 1
    buff_ids: tuple[str, ...] = ()
    action_graph: tuple[str, ...] = ()
    target_filter_name: str | None = None
    projectile_chain_radius: float = 0.0
    projectile_chain_count: int = 0
    projectile_pushback: float = 0.0
    projectile_aoe_air: bool = False
    projectile_aoe_ground: bool = False
    projectile_target_buff: str | None = None
    playable: bool = True

    def __post_init__(self) -> None:
        if self.elixir < 0 or self.elixir > 10:
            raise ValueError(f'invalid elixir for {self.card_id}: {self.elixir}')
        if self.kind is UnitKind.SPELL and self.lifetime is None:
            object.__setattr__(self, 'lifetime', 1)

@dataclass(init=False)
class Action:
    tick: int
    team: Team
    slot: int | None
    x: float
    y: float
    card_key: str | None = None

    def __init__(self, tick: int, team: Team, slot: int | None=None, x: float | None=None, y: float | None=None, *, card_key: str | None=None) -> None:
        if x is None or y is None:
            raise ValueError('action requires x and y')
        self.tick, self.team, self.slot = (tick, team, slot)
        self.x, self.y, self.card_key = (x, y, card_key)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> 'Action':
        team_value = raw['team']
        if isinstance(team_value, str):
            team_value = Team(int(team_value)) if team_value.isdigit() else Team[team_value.upper()]
        return cls(tick=int(raw['tick']), team=Team(team_value), slot=None if raw.get('slot') is None else int(raw['slot']), x=float(raw['x']), y=float(raw['y']), card_key=raw.get('card_key'))

    def to_dict(self) -> dict[str, Any]:
        row = {'tick': self.tick, 'team': int(self.team), 'x': self.x, 'y': self.y}
        if self.slot is not None:
            row['slot'] = self.slot
        if self.card_key is not None:
            row['card_key'] = self.card_key
        return row

@dataclass(frozen=True)
class AbilityAction:
    tick: int
    team: Team
    entity_id: int

    def to_dict(self) -> dict[str, Any]:
        return {'tick': self.tick, 'team': int(self.team), 'entity_id': self.entity_id}

@dataclass
class Entity:
    entity_id: int
    team: Team
    card_id: str
    kind: UnitKind
    x: float
    y: float
    hp: int
    max_hp: int
    damage: int
    attack_interval: int
    attack_cooldown: int = 0
    move_speed: float = 0.0
    attack_range: float = 1.0
    radius: float = 0.35
    target: TargetType = TargetType.BOTH
    flying: bool = False
    lifetime: int | None = None
    age: int = 0
    x_milli: int | None = None
    y_milli: int | None = None
    deploy_remaining: int = 0
    buffs: list[str] = field(default_factory=list)
    projectile_speed: int = 0
    projectile_lifetime: int | None = None
    projectile_radius_milli: int = 0
    projectile_tower_damage_multiplier: float = 1.0
    target_filter_name: str | None = None
    projectile_chain_radius_milli: int = 0
    projectile_chain_count: int = 0
    projectile_pushback_milli: int = 0
    projectile_aoe_air: bool = False
    projectile_aoe_ground: bool = False
    projectile_target_buff: str | None = None
    shield_hp: int = 0

    def __post_init__(self) -> None:
        if self.x_milli is None:
            self.x_milli = to_millitile(self.x)
        if self.y_milli is None:
            self.y_milli = to_millitile(self.y)
        self.x = from_millitile(self.x_milli)
        self.y = from_millitile(self.y_milli)

@dataclass
class Tower:
    tower_id: str
    team: Team
    x: float
    y: float
    hp: int
    max_hp: int
    damage: int
    attack_interval: int
    attack_cooldown: int = 0
    attack_range: float = 6.0
    x_milli: int | None = None
    y_milli: int | None = None
    target: TargetType = TargetType.BOTH
    target_filter_name: str | None = None
    destroyed: bool = False

    def __post_init__(self) -> None:
        if self.x_milli is None:
            self.x_milli = to_millitile(self.x)
        if self.y_milli is None:
            self.y_milli = to_millitile(self.y)
        self.x = from_millitile(self.x_milli)
        self.y = from_millitile(self.y_milli)

@dataclass
class Projectile:
    projectile_id: int
    team: Team
    card_id: str
    source_entity_id: int | None
    target_entity_id: int | None
    x_milli: int
    y_milli: int
    speed_milli_per_tick: int
    damage: int
    target_tower_id: str | None = None
    radius_milli: int = 0
    lifetime: int | None = None
    age: int = 0
    tower_damage_multiplier: float = 1.0
    chain_radius_milli: int = 0
    chain_count: int = 0
    pushback_milli: int = 0
    aoe_air: bool = False
    aoe_ground: bool = False
    target_buff: str | None = None

@dataclass
class AreaEffect:
    effect_id: int
    team: Team
    card_id: str
    x_milli: int
    y_milli: int
    radius_milli: int
    remaining_ticks: int
    tick_interval: int
    tick_cooldown: int = 0
    damage: int = 0
    tower_damage_multiplier: float = 1.0
    spawn_character: str | None = None
    spawn_interval: int | None = None
    spawn_cooldown: int = 0
    spawn_count: int = 1
    spawn_initial_delay: int = 0

@dataclass
class BuffState:
    buff_id: str
    target_entity_id: int
    remaining_ticks: int
    speed_multiplier: float = 1.0
    attack_interval_multiplier: float = 1.0
    damage_multiplier: float = 1.0
    damage_per_second: float | None = None
    damage_interval: int | None = None
    damage_cooldown: int = 0
    shield: int = 0
    damage_per_tick: int = 0
    hit_frequency: int = 0
    hit_cooldown: int = 0

@dataclass(order=True)
class ScheduledEvent:
    tick: int
    phase: int
    sequence: int
    kind: str = field(compare=False)
    data: dict[str, Any] = field(default_factory=dict, compare=False)

@dataclass
class PlayerState:
    deck: list[str]
    hand: list[str]
    draw_queue: list[str] = field(default_factory=list)
    cycle_index: int = 0
    elixir: float = 5.0
    crowns: int = 0

@dataclass
class GameState:
    tick: int = 0
    time_limit: int = 3600
    entities: dict[int, Entity] = field(default_factory=dict)
    projectiles: dict[int, Projectile] = field(default_factory=dict)
    area_effects: dict[int, AreaEffect] = field(default_factory=dict)
    buffs: dict[tuple[int, str], BuffState] = field(default_factory=dict)
    scheduled_events: list[ScheduledEvent] = field(default_factory=list)
    towers: dict[str, Tower] = field(default_factory=dict)
    players: dict[Team, PlayerState] = field(default_factory=dict)
    winner: Team | None = None
    terminal_reason: str | None = None
    phase_index: int = 0
    phase_name: str = 'normal'

    @property
    def terminal(self) -> bool:
        return self.winner is not None or self.tick >= self.time_limit

@dataclass(frozen=True)
class Event:
    tick: int
    type: str
    data: dict[str, Any]
