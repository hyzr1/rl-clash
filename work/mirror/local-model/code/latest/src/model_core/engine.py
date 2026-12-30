from __future__ import annotations
from dataclasses import dataclass
import heapq
from math import hypot
from typing import Any, Callable, Iterable
from .cards import CardRegistry, default_registry
from .model import AbilityAction, Action, AreaEffect, BuffState, Entity, Event, GameState, PlayerState, Projectile, ScheduledEvent, TargetType, Team, Tower, UnitKind, base_card_key, from_millitile, to_millitile
from .rng import MissingRandomRecord, UnsupportedRandomSemantics
from .timeline import BattleTimeline
from .pathing import move_lane, body_overlap, separate_body
from .towers import build_towers, load_tower_stats
ARENA_WIDTH = 18.0
ARENA_HEIGHT = 32.0
TICKS_PER_SECOND = 20
MAX_ELIXIR = 10.0

@dataclass
class StepResult:
    state: GameState
    events: list[Event]

class CardSelectionError(ValueError):
    pass

class BattleEngine:

    def __init__(self, registry: CardRegistry | None=None, *, seed: int=0, time_limit: int=3600, decks: dict[Team, list[str]] | None=None, ticks_per_second: int=TICKS_PER_SECOND, timeline: BattleTimeline | None=None, opening_hands: dict[Team, list[str]] | None=None, draw_queues: dict[Team, list[str]] | None=None, target_filters: dict[str, object] | None=None, action_specs: dict[str, object] | None=None, area_effect_specs: dict[str, object] | None=None, buff_specs: dict[str, object] | None=None, random_oracle: Callable[[int, str], Any] | None=None, tower_stats: dict[str, Any] | None=None, tower_level: int=1) -> None:
        self.registry = registry or default_registry()
        self.seed = seed
        self.random_oracle = random_oracle
        self.tower_stats = tower_stats if tower_stats is not None else load_tower_stats()
        self.tower_level = tower_level
        if isinstance(time_limit, bool) or not isinstance(time_limit, int) or time_limit <= 0:
            raise ValueError('time_limit must be a positive integer')
        self.decks = decks
        if ticks_per_second <= 0:
            raise ValueError('ticks_per_second must be positive')
        self.ticks_per_second = ticks_per_second
        self.timeline = timeline or BattleTimeline()
        self.opening_hands = {team: list(cards) for team, cards in (opening_hands or {}).items()}
        self.draw_queues = {team: list(cards) for team, cards in (draw_queues or {}).items()}
        self.target_filters = dict(target_filters or {})
        self.action_specs = dict(action_specs or {})
        self.area_effect_specs = dict(area_effect_specs or {})
        self.buff_specs = dict(buff_specs or {})
        self.state = self._new_state(time_limit)
        self._next_entity_id = 1
        self._next_projectile_id = 1
        self._next_effect_id = 1
        self._event_sequence = 0

    def _new_state(self, time_limit: int) -> GameState:
        towers = build_towers(self.tower_stats, level=self.tower_level)
        baseline_deck = ['knight', 'archer', 'giant', 'goblins', 'fireball', 'cannon', 'minions', 'ice_spirit']
        if all((card_id in self.registry and self.registry.get(card_id).playable for card_id in baseline_deck)):
            default_deck = baseline_deck
        else:
            default_deck = [card.card_id for card in self.registry if card.playable][:8]
            if len(default_deck) < 5:
                raise ValueError('registry must contain at least five cards when no deck is provided')
        decks = self.decks or {Team.BLUE: default_deck, Team.RED: default_deck}
        players = {}
        opening_hands = getattr(self, 'opening_hands', {})
        draw_queues = getattr(self, 'draw_queues', {})
        for team in Team:
            deck = list(decks.get(team, default_deck))
            if len(deck) < 5:
                raise ValueError(f'{team.name} deck must contain at least five cards')
            for card_id in deck:
                self.registry.get(card_id)
            hand = list(opening_hands.get(team, deck[:4]))
            queue = list(draw_queues.get(team, [card for card in deck if card not in hand]))
            if len(hand) != 4 or not queue:
                raise ValueError(f'{team.name} opening hand/draw queue must be provided as 4+ cards')
            if any((card not in deck for card in hand + queue)) or len(hand + queue) != len(deck):
                raise ValueError(f'{team.name} opening hand/draw queue contains a card outside the deck')
            players[team] = PlayerState(deck=deck, hand=hand, draw_queue=queue)
        state = GameState(time_limit=time_limit, towers=towers, players=players)
        for player in players.values():
            player.elixir = self.timeline.starting_elixir
        return state

    def reset(self, *, time_limit: int | None=None) -> GameState:
        if time_limit is not None and (isinstance(time_limit, bool) or not isinstance(time_limit, int) or time_limit <= 0):
            raise ValueError('time_limit must be a positive integer')
        self.state = self._new_state(self.state.time_limit if time_limit is None else time_limit)
        self._next_entity_id = 1
        self._next_projectile_id = 1
        self._next_effect_id = 1
        self._event_sequence = 0
        reset_oracle = getattr(self.random_oracle, 'reset', None)
        if reset_oracle is not None:
            reset_oracle()
        return self.state

    def random_value(self, stream: str) -> Any:
        if self.random_oracle is None:
            raise MissingRandomRecord(f'missing random oracle: tick={self.state.tick} stream={stream!r}')
        return self.random_oracle(self.state.tick, stream)

    def _require_verified_area_randomness(self, name: str | None) -> None:
        spec = self.area_effect_specs.get(name)
        if getattr(spec, 'spawn_randomize_sequence', False):
            raise UnsupportedRandomSemantics(f'random area spawn sequence is not implemented: {name}')

    def _require_verified_card_randomness(self, card) -> None:
        self._require_verified_area_randomness(card.area_effect_id)
        for name in card.action_graph:
            spec = self.action_specs.get(name)
            if getattr(spec, 'spawn_type', None) == 'AreaEffectType':
                self._require_verified_area_randomness(getattr(spec, 'spawn_data', None))

    def _schedule(self, tick: int, kind: str, data: dict, *, phase: int=0) -> None:
        self._event_sequence += 1
        heapq.heappush(self.state.scheduled_events, ScheduledEvent(tick, phase, self._event_sequence, kind, data))

    def _drain_scheduled(self, events: list[Event], *, max_phase: int | None=None) -> None:
        while self.state.scheduled_events and self.state.scheduled_events[0].tick <= self.state.tick:
            if max_phase is not None and self.state.scheduled_events[0].phase > max_phase:
                break
            item = heapq.heappop(self.state.scheduled_events)
            if item.kind == 'action_graph_spawn':
                events.extend(self._execute_action_graph_spawn(item.data))
            else:
                events.append(Event(self.state.tick, 'scheduled_event', {'kind': item.kind, **item.data}))

    def _schedule_action_graph(self, card, entity: Entity, events: list[Event]) -> None:
        for name in card.action_graph:
            spec = self.action_specs.get(name)
            if spec is None:
                events.append(Event(self.state.tick, 'action_graph_unresolved', {'action': name, 'reason': 'missing_spec', 'entity_id': entity.entity_id}))
                continue
            unresolved = tuple(getattr(spec, 'unresolved_fields', ()))
            spawn_type = getattr(spec, 'spawn_type', None)
            spawn_data = getattr(spec, 'spawn_data', None)
            delay = getattr(spec, 'delay_ticks', None) or 0
            if unresolved or getattr(spec, 'condition', None) or getattr(spec, 'sub_actions', ()):
                events.append(Event(self.state.tick, 'action_graph_unresolved', {'action': name, 'reason': 'condition_or_subactions', 'unresolved_fields': list(unresolved), 'entity_id': entity.entity_id}))
                continue
            if getattr(spec, 'class_type', None) != 'ActionSpawn' or not spawn_type or (not spawn_data):
                events.append(Event(self.state.tick, 'action_graph_unresolved', {'action': name, 'reason': 'unsupported_action', 'entity_id': entity.entity_id}))
                continue
            self._schedule(self.state.tick + delay, 'action_graph_spawn', {'action': name, 'spawn_type': spawn_type, 'spawn_data': spawn_data, 'team': int(entity.team), 'parent_entity_id': entity.entity_id}, phase=1 if delay == 0 else 0)
            events.append(Event(self.state.tick, 'action_graph_scheduled', {'action': name, 'delay_ticks': delay, 'spawn_type': spawn_type, 'spawn_data': spawn_data, 'entity_id': entity.entity_id}))

    def _execute_action_graph_spawn(self, data: dict) -> list[Event]:
        spawn_type = data.get('spawn_type')
        name = str(data.get('spawn_data'))
        team = Team(int(data['team']))
        parent_id = int(data.get('parent_entity_id', -1))
        if spawn_type == 'AreaEffectType':
            self._require_verified_area_randomness(name)
            spec = self.area_effect_specs.get(name)
            if spec is None or getattr(spec, 'radius_tiles', None) is None or getattr(spec, 'life_duration_ticks', None) is None:
                return [Event(self.state.tick, 'action_graph_unresolved', {**data, 'reason': 'area_effect_spec_incomplete'})]
            parent = self.state.entities.get(parent_id)
            if parent is None:
                return [Event(self.state.tick, 'action_graph_unresolved', {**data, 'reason': 'parent_missing'})]
            effect_id = self._next_effect_id
            self._next_effect_id += 1
            effect = AreaEffect(effect_id, team, name, parent.x_milli, parent.y_milli, to_millitile(spec.radius_tiles), spec.life_duration_ticks, max(1, spec.hit_interval_ticks or 1), damage=round(spec.damage or 0), spawn_character=getattr(spec, 'spawn_character', None), spawn_interval=getattr(spec, 'spawn_interval_ticks', None), spawn_initial_delay=getattr(spec, 'spawn_initial_delay_ticks', None) or 0)
            self.state.area_effects[effect_id] = effect
            return [Event(self.state.tick, 'action_graph_spawned', {**data, 'effect_id': effect_id})]
        if spawn_type == 'BuffType':
            spec = self.buff_specs.get(name)
            if spec is None or getattr(spec, 'duration_ticks', None) is None:
                return [Event(self.state.tick, 'action_graph_unresolved', {**data, 'reason': 'buff_spec_incomplete'})]
            if parent_id not in self.state.entities:
                return [Event(self.state.tick, 'action_graph_unresolved', {**data, 'reason': 'parent_missing'})]
            buff = BuffState(name, parent_id, spec.duration_ticks, speed_multiplier=getattr(spec, 'movement_speed_multiplier', None) or 1.0, attack_interval_multiplier=getattr(spec, 'hit_speed_multiplier', None) or 1.0, damage_multiplier=getattr(spec, 'damage_multiplier', None) or 1.0, damage_per_second=getattr(spec, 'damage_per_second', None), damage_interval=getattr(spec, 'hit_frequency_ticks', None))
            self.state.buffs[parent_id, name] = buff
            return [Event(self.state.tick, 'action_graph_spawned', {**data, 'target_entity_id': parent_id})]
        return [Event(self.state.tick, 'action_graph_unresolved', {**data, 'reason': 'spawn_type_unverified'})]

    def apply_action(self, action: Action) -> list[Event]:
        state = self.state
        if state.terminal:
            return [Event(state.tick, 'action_rejected', {'reason': 'terminal'})]
        if action.tick != state.tick:
            return [Event(state.tick, 'action_rejected', {'reason': 'wrong_tick', 'expected': state.tick})]
        if not (0 <= action.x <= ARENA_WIDTH and 0 <= action.y <= ARENA_HEIGHT):
            return [Event(state.tick, 'action_rejected', {'reason': 'out_of_bounds'})]
        player = state.players[action.team]
        slot = action.slot
        if action.card_key is not None:
            key = base_card_key(action.card_key)
            matches = [i for i, card in enumerate(player.hand) if base_card_key(card) == key]
            if len(matches) != 1:
                raise CardSelectionError(f'card_key={action.card_key!r} matches {len(matches)} current hand slots')
            if slot is not None and slot != matches[0]:
                raise CardSelectionError(f'card_key={action.card_key!r} selects slot {matches[0]}, conflicts with slot {slot}')
            slot = matches[0]
        elif slot is None:
            raise CardSelectionError('action requires card_key or slot')
        if not 0 <= slot < len(player.hand):
            return [Event(state.tick, 'action_rejected', {'reason': 'invalid_slot'})]
        card_id = player.hand[slot]
        card = self.registry.get(card_id)
        if not card.playable:
            raise ValueError(f"card {card_id} has no card row in build {self.registry.source_version or 'unknown'}: zb849dc buildza32c6a")
        if player.elixir + 1e-09 < card.elixir:
            return [Event(state.tick, 'action_rejected', {'reason': 'insufficient_elixir', 'card_id': card_id})]
        if card.kind is not UnitKind.SPELL and (not self._legal_side(action.team, action.y)):
            return [Event(state.tick, 'action_rejected', {'reason': 'wrong_side', 'card_id': card_id})]
        self._require_verified_card_randomness(card)
        player.elixir -= card.elixir
        old = player.hand[slot]
        player.cycle_index = (player.cycle_index + 1) % len(player.deck)
        drawn = player.draw_queue.pop(0)
        player.draw_queue.append(old)
        player.hand[slot] = drawn
        if card.kind is UnitKind.SPELL:
            events = self._cast_spell(card_id, action)
        else:
            events = self._spawn_card(card_id, action)
        events.insert(0, Event(state.tick, 'card_played', {'team': int(action.team), 'card_id': old, 'slot': slot, 'x': action.x, 'y': action.y}))
        return events

    def apply_ability(self, action: AbilityAction) -> list[Event]:
        if action.tick != self.state.tick:
            return [Event(self.state.tick, 'ability_rejected', {'reason': 'wrong_tick', 'expected': self.state.tick})]
        entity = self.state.entities.get(action.entity_id)
        if entity is None or entity.team is not action.team:
            return [Event(self.state.tick, 'ability_rejected', {'reason': 'unknown_entity', 'entity_id': action.entity_id})]
        return [Event(self.state.tick, 'ability_rejected', {'reason': 'ability_runtime_unverified', 'entity_id': action.entity_id})]

    def step(self, actions: Iterable[Action]=()) -> StepResult:
        events: list[Event] = []
        self._drain_scheduled(events)
        for action in actions:
            events.extend(self.apply_action(action))
        self._drain_scheduled(events, max_phase=1)
        if not self.state.terminal:
            self._tick_elixir()
            events.extend(self._tick_units())
            events.extend(self._resolve_body_collisions())
            events.extend(self._tick_projectiles())
            events.extend(self._tick_area_effects())
            events.extend(self._tick_buffs())
            self._tick_towers(events)
            self.state.tick += 1
            self.state.phase_index = self.timeline.phase_index(self.state.tick)
            self.state.phase_name = self.timeline.phase_name(self.state.tick)
            self._update_terminal(events)
        return StepResult(self.state, events)

    def _tick_elixir(self) -> None:
        for player in self.state.players.values():
            player.elixir = min(MAX_ELIXIR, player.elixir + self.timeline.gain_for_tick(self.state.tick, self.ticks_per_second))

    def run(self, actions: Iterable[Action], *, until: int | None=None) -> list[Event]:
        by_tick: dict[int, list[Action]] = {}
        for action in actions:
            by_tick.setdefault(action.tick, []).append(action)
        events: list[Event] = []
        if until is not None and (isinstance(until, bool) or not isinstance(until, int) or until < self.state.tick):
            raise ValueError('until must be an integer at least the current tick')
        limit = until if until is not None else self.state.time_limit
        while self.state.tick < limit and (not self.state.terminal):
            events.extend(self.step(by_tick.get(self.state.tick, ())).events)
        return events

    def advance_to_tick(self, target_tick: int, actions: Iterable[Action]=()) -> list[Event]:
        if isinstance(target_tick, bool) or not isinstance(target_tick, int) or target_tick < self.state.tick:
            raise ValueError('target_tick must be an integer at least the current tick')
        by_tick: dict[int, list[Action]] = {}
        for action in actions:
            by_tick.setdefault(action.tick, []).append(action)
        events: list[Event] = []
        while self.state.tick < target_tick and (not self.state.terminal):
            events.extend(self.step(by_tick.get(self.state.tick, ())).events)
        if self.state.tick == target_tick and (not self.state.terminal):
            self._drain_scheduled(events)
        return events

    def _legal_side(self, team: Team, y: float) -> bool:
        return y <= ARENA_HEIGHT / 2 if team is Team.BLUE else y >= ARENA_HEIGHT / 2

    def _spawn_card(self, card_id: str, action: Action) -> list[Event]:
        card = self.registry.get(card_id)
        spawned: list[Event] = []
        for index in range(card.count):
            offset = (index - (card.count - 1) / 2) * 0.45
            entity = Entity(entity_id=self._next_entity_id, team=action.team, card_id=card.card_id, kind=card.kind, x=max(0.0, min(ARENA_WIDTH, action.x + offset)), y=action.y, hp=card.hitpoints, max_hp=card.hitpoints, damage=card.damage, attack_interval=card.attack_interval, move_speed=card.move_speed, attack_range=card.attack_range, radius=card.radius, target=card.target, flying=card.flying, lifetime=card.lifetime, deploy_remaining=card.deploy_ticks, projectile_speed=card.projectile_speed, projectile_lifetime=card.projectile_lifetime, projectile_radius_milli=to_millitile(card.projectile_radius), projectile_tower_damage_multiplier=card.tower_damage_multiplier, projectile_chain_radius_milli=to_millitile(card.projectile_chain_radius), projectile_chain_count=card.projectile_chain_count, projectile_pushback_milli=to_millitile(card.projectile_pushback), projectile_aoe_air=card.projectile_aoe_air, projectile_aoe_ground=card.projectile_aoe_ground, projectile_target_buff=card.projectile_target_buff, target_filter_name=card.target_filter_name)
            self.state.entities[entity.entity_id] = entity
            self._next_entity_id += 1
            spawned.append(Event(self.state.tick, 'entity_spawned', {'entity_id': entity.entity_id, 'team': int(entity.team), 'card_id': entity.card_id, 'x': entity.x, 'y': entity.y}))
            self._schedule_action_graph(card, entity, spawned)
        return spawned

    def _cast_spell(self, card_id: str, action: Action) -> list[Event]:
        card = self.registry.get(card_id)
        events: list[Event] = []
        if card.damage_over_time > 0 and (card.area_lifetime or card.lifetime or 1) > 1:
            effect = AreaEffect(effect_id=self._next_effect_id, team=action.team, card_id=card.card_id, x_milli=to_millitile(action.x), y_milli=to_millitile(action.y), radius_milli=to_millitile(card.area_radius), remaining_ticks=card.area_lifetime or card.lifetime or self.ticks_per_second, tick_interval=max(1, card.area_tick_interval), damage=card.damage_over_time, tower_damage_multiplier=card.tower_damage_multiplier, spawn_character=card.area_spawn_character, spawn_interval=card.area_spawn_interval, spawn_cooldown=card.area_spawn_initial_delay or 0, spawn_count=card.area_spawn_count)
            self.state.area_effects[effect.effect_id] = effect
            self._next_effect_id += 1
            events.append(Event(self.state.tick, 'area_effect_spawned', {'effect_id': effect.effect_id, 'card_id': card.card_id, 'x': action.x, 'y': action.y}))
            return events
        affected = []
        damage_by_target: dict[str | int, int] = {}
        for entity in list(self.state.entities.values()):
            if entity.team is action.team or hypot(entity.x - action.x, entity.y - action.y) > card.area_radius:
                continue
            damage_by_target[entity.entity_id] = self._apply_entity_damage(entity, card.damage)
            affected.append(entity.entity_id)
        for tower in self.state.towers.values():
            if tower.team is action.team or hypot(tower.x - action.x, tower.y - action.y) > card.area_radius:
                continue
            damage_by_target[tower.tower_id] = self._apply_entity_damage(tower, round(card.damage * card.tower_damage_multiplier))
            affected.append(tower.tower_id)
        events.append(Event(self.state.tick, 'spell_cast', {'team': int(action.team), 'card_id': card_id, 'x': action.x, 'y': action.y, 'affected': affected, 'damage_by_target': damage_by_target, 'total_damage': sum(damage_by_target.values())}))
        return events

    def _tick_units(self) -> list[Event]:
        events: list[Event] = []
        for entity in list(self.state.entities.values()):
            if entity.hp <= 0:
                del self.state.entities[entity.entity_id]
                events.append(Event(self.state.tick, 'entity_destroyed', {'entity_id': entity.entity_id}))
                continue
            if entity.deploy_remaining > 0:
                entity.deploy_remaining -= 1
                continue
            entity.age += 1
            if entity.lifetime is not None and entity.age >= entity.lifetime:
                del self.state.entities[entity.entity_id]
                events.append(Event(self.state.tick, 'entity_expired', {'entity_id': entity.entity_id}))
                continue
            if entity.hp <= 0:
                del self.state.entities[entity.entity_id]
                events.append(Event(self.state.tick, 'entity_destroyed', {'entity_id': entity.entity_id}))
                continue
            entity.attack_cooldown = max(0, entity.attack_cooldown - 1)
            target = self._nearest_target(entity)
            if target is None:
                direction = 1.0 if entity.team is Team.BLUE else -1.0
                self._move_entity(entity, 0, direction * self._effective_move_speed(entity))
                continue
            distance = hypot(entity.x - target.x, entity.y - target.y)
            if distance <= entity.attack_range and entity.attack_cooldown == 0 and (not self._attack_blocked(entity)):
                entity.attack_cooldown = self._effective_attack_interval(entity)
                damage = self._effective_damage(entity)
                if entity.projectile_speed > 0:
                    projectile = Projectile(projectile_id=self._next_projectile_id, team=entity.team, card_id=entity.card_id, source_entity_id=entity.entity_id, target_entity_id=target.entity_id if isinstance(target, Entity) else None, x_milli=entity.x_milli, y_milli=entity.y_milli, speed_milli_per_tick=entity.projectile_speed, damage=damage, target_tower_id=target.tower_id if isinstance(target, Tower) else None, radius_milli=entity.projectile_radius_milli, lifetime=entity.projectile_lifetime, tower_damage_multiplier=entity.projectile_tower_damage_multiplier, chain_radius_milli=entity.projectile_chain_radius_milli, chain_count=entity.projectile_chain_count, pushback_milli=entity.projectile_pushback_milli, aoe_air=entity.projectile_aoe_air, aoe_ground=entity.projectile_aoe_ground, target_buff=entity.projectile_target_buff)
                    self.state.projectiles[projectile.projectile_id] = projectile
                    self._next_projectile_id += 1
                    events.append(Event(self.state.tick, 'projectile_spawned', {'projectile_id': projectile.projectile_id, 'attacker': entity.entity_id, 'target': target.entity_id if isinstance(target, Entity) else target.tower_id, 'damage': damage}))
                else:
                    dealt = self._apply_entity_damage(target, damage)
                    events.append(Event(self.state.tick, 'attack', {'attacker': entity.entity_id, 'damage': dealt, 'nominal_damage': damage, 'target': getattr(target, 'entity_id', getattr(target, 'tower_id', None))}))
            elif entity.move_speed > 0 and distance > entity.attack_range:
                direction = 1.0 if entity.team is Team.BLUE else -1.0
                self._move_entity(entity, 0, direction * self._effective_move_speed(entity))
        return events

    def _move_entity(self, entity: Entity, dx: float, dy: float) -> None:
        entity.x_milli = max(0, min(to_millitile(ARENA_WIDTH), entity.x_milli + to_millitile(dx)))
        entity.y_milli = max(0, min(to_millitile(ARENA_HEIGHT), entity.y_milli + to_millitile(dy)))
        entity.x = from_millitile(entity.x_milli)
        entity.y = from_millitile(entity.y_milli)

    def _resolve_body_collisions(self) -> list[Event]:
        events: list[Event] = []
        entities = sorted(self.state.entities.values(), key=lambda item: item.entity_id)
        for index, left in enumerate(entities):
            if left.flying or left.hp <= 0:
                continue
            for right in entities[index + 1:]:
                if right.flying or right.hp <= 0 or (not body_overlap(left.x_milli, left.y_milli, to_millitile(left.radius), right.x_milli, right.y_milli, to_millitile(right.radius))):
                    continue
                left.x_milli, left.y_milli, right.x_milli, right.y_milli = separate_body(left.x_milli, left.y_milli, to_millitile(left.radius), right.x_milli, right.y_milli, to_millitile(right.radius))
                left.x, left.y = (from_millitile(left.x_milli), from_millitile(left.y_milli))
                right.x, right.y = (from_millitile(right.x_milli), from_millitile(right.y_milli))
                events.append(Event(self.state.tick, 'body_separated', {'left': left.entity_id, 'right': right.entity_id}))
        return events

    def _effective_damage(self, entity: Entity) -> int:
        value = float(entity.damage)
        for buff in self.state.buffs.values():
            if buff.target_entity_id == entity.entity_id:
                value *= buff.damage_multiplier
        return max(0, round(value))

    @staticmethod
    def _apply_entity_damage(entity: Entity | Tower, damage: int) -> int:
        remaining = max(0, int(damage))
        shield = int(getattr(entity, 'shield_hp', 0))
        absorbed = min(shield, remaining)
        if hasattr(entity, 'shield_hp'):
            entity.shield_hp -= absorbed
        entity.hp -= remaining - absorbed
        return remaining - absorbed

    def _effective_attack_interval(self, entity: Entity) -> int:
        value = float(entity.attack_interval)
        for buff in self.state.buffs.values():
            if buff.target_entity_id == entity.entity_id:
                value *= buff.attack_interval_multiplier
        return max(1, round(value))

    def _attack_blocked(self, entity: Entity) -> bool:
        return any((buff.target_entity_id == entity.entity_id and buff.attack_interval_multiplier <= 0 for buff in self.state.buffs.values()))

    def _effective_move_speed(self, entity: Entity) -> float:
        value = float(entity.move_speed)
        for buff in self.state.buffs.values():
            if buff.target_entity_id == entity.entity_id:
                value *= buff.speed_multiplier
        return max(0.0, value)

    def _tick_projectiles(self) -> list[Event]:
        events: list[Event] = []
        for projectile in list(self.state.projectiles.values()):
            projectile.age += 1
            target = self.state.entities.get(projectile.target_entity_id or -1)
            tower = self.state.towers.get(projectile.target_tower_id or '')
            target_object = target if target is not None else tower
            if target_object is None or target_object.hp <= 0:
                self.state.projectiles.pop(projectile.projectile_id, None)
                events.append(Event(self.state.tick, 'projectile_expired', {'projectile_id': projectile.projectile_id}))
                continue
            target_x = target_object.x_milli if isinstance(target_object, Entity) else target_object.x_milli
            target_y = target_object.y_milli if isinstance(target_object, Entity) else target_object.y_milli
            dx = target_x - projectile.x_milli
            dy = target_y - projectile.y_milli
            distance = max(1, int((dx * dx + dy * dy) ** 0.5))
            step = min(distance, max(1, projectile.speed_milli_per_tick))
            projectile.x_milli += dx * step // distance
            projectile.y_milli += dy * step // distance
            if distance <= max(1, projectile.speed_milli_per_tick) + projectile.radius_milli:
                damage = round(projectile.damage * (projectile.tower_damage_multiplier if isinstance(target_object, Tower) else 1.0))
                damage = self._apply_entity_damage(target_object, damage)
                if isinstance(target_object, Entity) and projectile.pushback_milli > 0:
                    self._push_entity_away(target_object, projectile.x_milli, projectile.y_milli, projectile.pushback_milli)
                if isinstance(target_object, Entity) and projectile.chain_radius_milli > 0 and (projectile.chain_count > 0):
                    chained = []
                    chain_damage_by_target: dict[int, int] = {}
                    for candidate in sorted(self.state.entities.values(), key=lambda item: item.entity_id):
                        if candidate.entity_id == target_object.entity_id or candidate.team is projectile.team or candidate.hp <= 0:
                            continue
                        if candidate.flying and (not projectile.aoe_air):
                            continue
                        if not candidate.flying and (not projectile.aoe_ground):
                            continue
                        dx = candidate.x_milli - target_object.x_milli
                        dy = candidate.y_milli - target_object.y_milli
                        if dx * dx + dy * dy <= projectile.chain_radius_milli * projectile.chain_radius_milli:
                            chain_damage_by_target[candidate.entity_id] = self._apply_entity_damage(candidate, projectile.damage)
                            chained.append(candidate.entity_id)
                            if len(chained) >= projectile.chain_count:
                                break
                    if chained:
                        events.append(Event(self.state.tick, 'projectile_chain_hit', {'projectile_id': projectile.projectile_id, 'targets': chained, 'damage': sum(chain_damage_by_target.values()), 'nominal_damage': projectile.damage, 'damage_by_target': chain_damage_by_target}))
                self.state.projectiles.pop(projectile.projectile_id, None)
                events.append(Event(self.state.tick, 'projectile_hit', {'projectile_id': projectile.projectile_id, 'target': target_object.entity_id if isinstance(target_object, Entity) else target_object.tower_id, 'damage': damage}))
            elif projectile.lifetime is not None and projectile.age >= projectile.lifetime:
                self.state.projectiles.pop(projectile.projectile_id, None)
                events.append(Event(self.state.tick, 'projectile_expired', {'projectile_id': projectile.projectile_id}))
        return events

    def _push_entity_away(self, entity: Entity, source_x: int, source_y: int, distance: int) -> None:
        dx = entity.x_milli - source_x
        dy = entity.y_milli - source_y
        if dx == 0 and dy == 0:
            dy = 1 if entity.team is Team.BLUE else -1
        length = max(1, int((dx * dx + dy * dy) ** 0.5))
        entity.x_milli = max(0, min(to_millitile(ARENA_WIDTH), entity.x_milli + dx * distance // length))
        entity.y_milli = max(0, min(to_millitile(ARENA_HEIGHT), entity.y_milli + dy * distance // length))
        entity.x, entity.y = (from_millitile(entity.x_milli), from_millitile(entity.y_milli))

    def _tick_area_effects(self) -> list[Event]:
        events: list[Event] = []
        for effect in list(self.state.area_effects.values()):
            effect.remaining_ticks -= 1
            effect.tick_cooldown = max(0, effect.tick_cooldown - 1)
            if effect.tick_cooldown == 0:
                effect.tick_cooldown = effect.tick_interval
                for entity in self.state.entities.values():
                    if entity.team is effect.team or entity.hp <= 0:
                        continue
                    dx = entity.x_milli - effect.x_milli
                    dy = entity.y_milli - effect.y_milli
                    if dx * dx + dy * dy <= effect.radius_milli * effect.radius_milli:
                        dealt = self._apply_entity_damage(entity, effect.damage)
                        events.append(Event(self.state.tick, 'area_effect_damage', {'effect_id': effect.effect_id, 'target': entity.entity_id, 'damage': dealt, 'nominal_damage': effect.damage}))
                for tower in self.state.towers.values():
                    if tower.team is effect.team or tower.hp <= 0:
                        continue
                    dx = to_millitile(tower.x) - effect.x_milli
                    dy = to_millitile(tower.y) - effect.y_milli
                    if dx * dx + dy * dy <= effect.radius_milli * effect.radius_milli:
                        damage = round(effect.damage * effect.tower_damage_multiplier)
                        dealt = self._apply_entity_damage(tower, damage)
                        events.append(Event(self.state.tick, 'area_effect_tower_damage', {'effect_id': effect.effect_id, 'target': tower.tower_id, 'damage': dealt, 'nominal_damage': damage}))
            if effect.spawn_character and effect.spawn_interval is not None:
                effect.spawn_cooldown = max(0, effect.spawn_cooldown - 1)
                if effect.spawn_cooldown == 0:
                    effect.spawn_cooldown = effect.spawn_interval
                    if effect.spawn_character in self.registry:
                        spawned = self._spawn_area_character(effect)
                        events.extend(spawned)
                    else:
                        events.append(Event(self.state.tick, 'area_spawn_unresolved', {'effect_id': effect.effect_id, 'character': effect.spawn_character}))
            if effect.remaining_ticks <= 0:
                self.state.area_effects.pop(effect.effect_id, None)
                events.append(Event(self.state.tick, 'area_effect_expired', {'effect_id': effect.effect_id}))
        return events

    def _spawn_area_character(self, effect: AreaEffect) -> list[Event]:
        card = self.registry.get(effect.spawn_character or '')
        result: list[Event] = []
        for _ in range(effect.spawn_count):
            entity = Entity(entity_id=self._next_entity_id, team=effect.team, card_id=card.card_id, kind=card.kind, x=from_millitile(effect.x_milli), y=from_millitile(effect.y_milli), hp=card.hitpoints, max_hp=card.hitpoints, damage=card.damage, attack_interval=card.attack_interval, move_speed=card.move_speed, attack_range=card.attack_range, radius=card.radius, target=card.target, flying=card.flying, lifetime=card.lifetime, deploy_remaining=card.deploy_ticks, projectile_speed=card.projectile_speed, projectile_lifetime=card.projectile_lifetime, projectile_radius_milli=to_millitile(card.projectile_radius), projectile_tower_damage_multiplier=card.tower_damage_multiplier, target_filter_name=card.target_filter_name, projectile_chain_radius_milli=to_millitile(card.projectile_chain_radius), projectile_chain_count=card.projectile_chain_count, projectile_pushback_milli=to_millitile(card.projectile_pushback), projectile_aoe_air=card.projectile_aoe_air, projectile_aoe_ground=card.projectile_aoe_ground, projectile_target_buff=card.projectile_target_buff)
            self.state.entities[entity.entity_id] = entity
            result.append(Event(self.state.tick, 'area_spawn_character', {'effect_id': effect.effect_id, 'entity_id': entity.entity_id, 'card_id': card.card_id}))
            self._next_entity_id += 1
        return result

    def _tick_buffs(self) -> list[Event]:
        events: list[Event] = []
        for key, buff in list(self.state.buffs.items()):
            target = self.state.entities.get(buff.target_entity_id)
            if target is not None and buff.damage_per_second and buff.damage_interval:
                buff.damage_cooldown = max(0, buff.damage_cooldown - 1)
                if buff.damage_cooldown == 0:
                    buff.damage_cooldown = buff.damage_interval
                    damage = max(0, round(buff.damage_per_second / self.ticks_per_second * buff.damage_interval))
                    if buff.shield > 0:
                        absorbed = min(buff.shield, damage)
                        buff.shield -= absorbed
                        damage -= absorbed
                    dealt = self._apply_entity_damage(target, damage)
                    events.append(Event(self.state.tick, 'buff_periodic_damage', {'entity_id': target.entity_id, 'buff_id': buff.buff_id, 'damage': dealt}))
            buff.remaining_ticks -= 1
            if buff.remaining_ticks <= 0:
                self.state.buffs.pop(key, None)
                events.append(Event(self.state.tick, 'buff_expired', {'entity_id': buff.target_entity_id, 'buff_id': buff.buff_id}))
        return events

    def _nearest_target(self, entity: Entity) -> Entity | Tower | None:
        candidates: list[tuple[float, Entity | Tower]] = []
        for other in self.state.entities.values():
            if other.team is entity.team or other.hp <= 0:
                continue
            if not self._target_allowed(entity, other):
                continue
            distance = hypot(entity.x - other.x, entity.y - other.y)
            candidates.append((distance, other))
        for tower in self.state.towers.values():
            if tower.team is entity.team or tower.hp <= 0:
                continue
            if not self._target_allowed(entity, tower):
                continue
            distance = hypot(entity.x - tower.x, entity.y - tower.y)
            candidates.append((distance, tower))
        return min(candidates, key=lambda item: item[0])[1] if candidates else None

    def _target_allowed(self, attacker: Entity | Tower, target: Entity | Tower) -> bool:
        target_type = attacker.target
        if isinstance(target, Tower):
            is_air = False
            is_building = True
            is_character = False
        else:
            is_air = target.flying
            is_building = target.kind is UnitKind.BUILDING
            is_character = target.kind is not UnitKind.SPELL
        if target_type is TargetType.AIR and (not is_air):
            return False
        if target_type is TargetType.GROUND and is_air:
            return False
        if target_type is TargetType.BUILDINGS and (not is_building):
            return False
        filter_name = getattr(attacker, 'target_filter_name', None)
        resolver = self.target_filters.get(filter_name) if filter_name else None
        if resolver is not None and hasattr(resolver, 'accepts'):
            if not resolver.accepts(same_team=attacker.team is target.team, is_character=is_character, flying=is_air, building=is_building):
                return False
        return True

    def _tick_towers(self, events: list[Event]) -> None:
        for tower in self.state.towers.values():
            if tower.hp <= 0:
                continue
            tower.attack_cooldown = max(0, tower.attack_cooldown - 1)
            targets = [entity for entity in self.state.entities.values() if entity.team is not tower.team and entity.hp > 0 and self._target_allowed(tower, entity) and (hypot(entity.x - tower.x, entity.y - tower.y) <= tower.attack_range)]
            if targets and tower.attack_cooldown == 0:
                target = min(targets, key=lambda item: hypot(item.x - tower.x, item.y - tower.y))
                dealt = self._apply_entity_damage(target, tower.damage)
                tower.attack_cooldown = tower.attack_interval
                events.append(Event(self.state.tick, 'tower_attack', {'tower_id': tower.tower_id, 'target': target.entity_id, 'damage': dealt, 'nominal_damage': tower.damage}))

    def _update_terminal(self, events: list[Event]) -> None:
        for tower in self.state.towers.values():
            if tower.hp <= 0 and (not tower.destroyed):
                tower.destroyed = True
                self.state.players[tower.team.opponent].crowns += 3 if tower.tower_id.endswith('_king') else 1
                events.append(Event(self.state.tick, 'tower_destroyed', {'tower_id': tower.tower_id, 'team': int(tower.team), 'crowns_awarded': 3 if tower.tower_id.endswith('_king') else 1}))
        for tower in self.state.towers.values():
            if tower.hp <= 0 and tower.tower_id.endswith('_king'):
                self.state.winner = tower.team.opponent
                self.state.terminal_reason = 'king_destroyed'
                events.append(Event(self.state.tick, 'game_over', {'winner': int(self.state.winner), 'reason': self.state.terminal_reason}))
                return
        if self.state.tick >= self.state.time_limit:
            blue_crowns = self.state.players[Team.BLUE].crowns
            red_crowns = self.state.players[Team.RED].crowns
            if blue_crowns != red_crowns:
                self.state.winner = Team.BLUE if blue_crowns > red_crowns else Team.RED
            else:
                blue = sum((max(0, t.hp) for t in self.state.towers.values() if t.team is Team.BLUE))
                red = sum((max(0, t.hp) for t in self.state.towers.values() if t.team is Team.RED))
                self.state.winner = Team.BLUE if blue > red else Team.RED if red > blue else None
            self.state.terminal_reason = 'time_limit'
