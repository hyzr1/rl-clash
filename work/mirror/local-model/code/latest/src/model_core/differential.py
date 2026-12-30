from __future__ import annotations
import hashlib
import json
from typing import Any, Iterable, Mapping
from .model import GameState

def canonical_state(state: GameState) -> dict[str, Any]:
    entities = []
    for entity in sorted(state.entities.values(), key=lambda item: item.entity_id):
        entities.append({'id': entity.entity_id, 'team': int(entity.team), 'card': entity.card_id, 'kind': str(entity.kind), 'x_milli': entity.x_milli, 'y_milli': entity.y_milli, 'hp': entity.hp, 'max_hp': entity.max_hp, 'cooldown': entity.attack_cooldown, 'age': entity.age, 'deploy_remaining': entity.deploy_remaining, 'buffs': sorted(entity.buffs), 'shield_hp': entity.shield_hp})
    projectiles = []
    for projectile in sorted(state.projectiles.values(), key=lambda item: item.projectile_id):
        projectiles.append({'id': projectile.projectile_id, 'team': int(projectile.team), 'card': projectile.card_id, 'source': projectile.source_entity_id, 'target': projectile.target_entity_id, 'x_milli': projectile.x_milli, 'y_milli': projectile.y_milli, 'age': projectile.age, 'lifetime': projectile.lifetime, 'target_tower': projectile.target_tower_id, 'speed_milli_per_tick': projectile.speed_milli_per_tick, 'damage': projectile.damage, 'radius_milli': projectile.radius_milli, 'tower_damage_multiplier': projectile.tower_damage_multiplier, 'chain_radius_milli': projectile.chain_radius_milli, 'chain_count': projectile.chain_count, 'pushback_milli': projectile.pushback_milli, 'aoe_air': projectile.aoe_air, 'aoe_ground': projectile.aoe_ground, 'target_buff': projectile.target_buff})
    areas = []
    for effect in sorted(state.area_effects.values(), key=lambda item: item.effect_id):
        areas.append({'id': effect.effect_id, 'team': int(effect.team), 'card': effect.card_id, 'x_milli': effect.x_milli, 'y_milli': effect.y_milli, 'radius_milli': effect.radius_milli, 'remaining_ticks': effect.remaining_ticks, 'tick_cooldown': effect.tick_cooldown, 'spawn_character': effect.spawn_character, 'tick_interval': effect.tick_interval, 'damage': effect.damage, 'tower_damage_multiplier': effect.tower_damage_multiplier, 'spawn_interval': effect.spawn_interval, 'spawn_cooldown': effect.spawn_cooldown, 'spawn_count': effect.spawn_count, 'spawn_initial_delay': effect.spawn_initial_delay})
    buffs = []
    for (target_id, buff_id), buff in sorted(state.buffs.items(), key=lambda item: (item[0][0], item[0][1])):
        buffs.append({'target_entity_id': target_id, 'buff_id': buff_id, 'remaining_ticks': buff.remaining_ticks, 'speed_multiplier': buff.speed_multiplier, 'attack_interval_multiplier': buff.attack_interval_multiplier, 'damage_multiplier': buff.damage_multiplier, 'damage_per_second': buff.damage_per_second, 'damage_interval': buff.damage_interval, 'damage_cooldown': buff.damage_cooldown, 'shield': buff.shield, 'damage_per_tick': buff.damage_per_tick, 'hit_frequency': buff.hit_frequency, 'hit_cooldown': buff.hit_cooldown})
    scheduled_events = [{'tick': item.tick, 'phase': item.phase, 'sequence': item.sequence, 'kind': item.kind, 'data': item.data} for item in sorted(state.scheduled_events)]
    towers = []
    for tower in sorted(state.towers.values(), key=lambda item: item.tower_id):
        towers.append({'id': tower.tower_id, 'team': int(tower.team), 'x_milli': tower.x_milli, 'y_milli': tower.y_milli, 'hp': tower.hp, 'max_hp': tower.max_hp, 'cooldown': tower.attack_cooldown, 'destroyed': tower.destroyed})
    players = []
    for team in sorted(state.players, key=int):
        player = state.players[team]
        players.append({'team': int(team), 'hand': list(player.hand), 'draw_queue': list(player.draw_queue), 'elixir_milli': round(player.elixir * 1000), 'crowns': player.crowns, 'cycle_index': player.cycle_index})
    return {'tick': state.tick, 'time_limit': state.time_limit, 'phase_index': state.phase_index, 'phase_name': state.phase_name, 'entities': entities, 'projectiles': projectiles, 'area_effects': areas, 'buffs': buffs, 'scheduled_events': scheduled_events, 'towers': towers, 'players': players, 'winner': None if state.winner is None else int(state.winner), 'terminal_reason': state.terminal_reason}

def state_hash(state: GameState) -> str:
    payload = json.dumps(canonical_state(state), ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()

def compare_projection(state: GameState, native: Mapping[str, Any]) -> list[dict[str, Any]]:
    expected = canonical_state(state)
    mismatches: list[dict[str, Any]] = []
    for key, native_value in native.items():
        if key not in expected:
            continue
        if expected[key] != native_value:
            mismatches.append({'field': key, 'linux': expected[key], 'native': native_value})
    return mismatches

def fixture_frame(state: GameState) -> dict[str, Any]:
    projection = canonical_state(state)
    return {'tick': state.tick, 'state': projection, 'state_hash': state_hash(state)}

def compare_trace(states: Iterable[GameState], native_frames: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    expected = list(states)
    observed = list(native_frames)
    mismatches: list[dict[str, Any]] = []
    for index, state in enumerate(expected):
        if index >= len(observed):
            mismatches.append({'frame': index, 'tick': state.tick, 'field': 'frame', 'reason': 'missing_native_frame'})
            continue
        frame = observed[index]
        if not isinstance(frame, Mapping):
            mismatches.append({'frame': index, 'tick': state.tick, 'field': 'frame', 'reason': 'native_frame_not_object'})
            continue
        native_tick = frame.get('tick')
        if native_tick is not None and native_tick != state.tick:
            mismatches.append({'frame': index, 'tick': state.tick, 'field': 'tick', 'linux': state.tick, 'native': native_tick})
        projection = frame.get('state', frame)
        if isinstance(projection, Mapping):
            for mismatch in compare_projection(state, projection):
                mismatches.append({'frame': index, 'tick': state.tick, **mismatch})
        else:
            mismatches.append({'frame': index, 'tick': state.tick, 'field': 'state', 'reason': 'native_projection_not_object'})
        native_hash = frame.get('state_hash')
        if native_hash is not None and native_hash != state_hash(state):
            mismatches.append({'frame': index, 'tick': state.tick, 'field': 'state_hash', 'linux': state_hash(state), 'native': native_hash})
    for index in range(len(expected), len(observed)):
        frame = observed[index]
        mismatches.append({'frame': index, 'tick': frame.get('tick') if isinstance(frame, Mapping) else None, 'field': 'frame', 'reason': 'extra_native_frame'})
    return mismatches
__all__ = ['canonical_state', 'compare_projection', 'compare_trace', 'fixture_frame', 'state_hash']
