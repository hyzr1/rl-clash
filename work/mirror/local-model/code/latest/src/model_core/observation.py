from __future__ import annotations
import zlib
from .cards import CardRegistry, default_registry
from .engine import ARENA_HEIGHT, ARENA_WIDTH
from .model import GameState, Team

def _stable_token(value: str) -> int:
    return 1 + zlib.crc32(value.casefold().encode('utf-8')) % 65535

def _unit_interval(value: float) -> float:
    return max(0.0, min(1.0, float(value)))

def _card_vocabulary(card_registry: CardRegistry) -> dict[str, int]:
    return {card.card_id.casefold(): index + 1 for index, card in enumerate(sorted(card_registry, key=lambda card: card.card_id.casefold()))}

def encode_state(state: GameState, team: Team, *, max_entities: int=64, max_projectiles: int=64, max_area_effects: int=32, max_buffs: int=64, registry: CardRegistry | None=None) -> dict[str, list]:
    for name, limit in {'max_entities': max_entities, 'max_projectiles': max_projectiles, 'max_area_effects': max_area_effects, 'max_buffs': max_buffs}.items():
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f'{name} must be a non-negative integer')
    entities = sorted(state.entities.values(), key=lambda entity: entity.entity_id)[:max_entities]
    card_registry = registry or default_registry()
    vocabulary = _card_vocabulary(card_registry)
    rows: list[list[float]] = []
    ids: list[int] = []
    for entity in entities:
        rows.append([float(int(entity.team == team)), float(int(entity.kind == 'troop')), float(int(entity.kind == 'building')), float(int(entity.flying)), _unit_interval(entity.x / ARENA_WIDTH), _unit_interval(entity.y / ARENA_HEIGHT), _unit_interval(entity.hp / max(1, entity.max_hp)), _unit_interval(entity.attack_cooldown / 60), _unit_interval(entity.age / 1200), float(vocabulary.get(entity.card_id.casefold(), 0))])
        ids.append(entity.entity_id)
    feature_dim = 10
    while len(rows) < max_entities:
        rows.append([0.0] * feature_dim)
        ids.append(-1)
    player = state.players[team]
    opponent = state.players[team.opponent]
    tower_rows = []
    for tower in sorted(state.towers.values(), key=lambda item: item.tower_id):
        tower_rows.append([float(int(tower.team == team)), _unit_interval(tower.x / ARENA_WIDTH), _unit_interval(tower.y / ARENA_HEIGHT), _unit_interval(tower.hp / max(1, tower.max_hp))])
    projectile_rows = []
    projectile_ids = []
    for projectile in sorted(state.projectiles.values(), key=lambda item: item.projectile_id)[:max_projectiles]:
        projectile_rows.append([float(int(projectile.team == team)), _unit_interval(projectile.x_milli / (ARENA_WIDTH * 1000)), _unit_interval(projectile.y_milli / (ARENA_HEIGHT * 1000)), projectile.damage / 1000.0, _unit_interval(projectile.age / max(1, projectile.lifetime or 120)), float(vocabulary.get(projectile.card_id.casefold(), 0))])
        projectile_ids.append(projectile.projectile_id)
    while len(projectile_rows) < max_projectiles:
        projectile_rows.append([0.0] * 6)
        projectile_ids.append(-1)
    area_rows = []
    area_ids = []
    for effect in sorted(state.area_effects.values(), key=lambda item: item.effect_id)[:max_area_effects]:
        area_rows.append([float(int(effect.team == team)), _unit_interval(effect.x_milli / (ARENA_WIDTH * 1000)), _unit_interval(effect.y_milli / (ARENA_HEIGHT * 1000)), _unit_interval(effect.radius_milli / 1000.0 / max(ARENA_WIDTH, ARENA_HEIGHT)), _unit_interval(effect.remaining_ticks / max(1, 20 * 60)), effect.damage / 1000.0, float(vocabulary.get(effect.card_id.casefold(), 0))])
        area_ids.append(effect.effect_id)
    while len(area_rows) < max_area_effects:
        area_rows.append([0.0] * 7)
        area_ids.append(-1)
    buff_rows = []
    buff_ids = []
    active_buffs = [(key, buff) for key, buff in sorted(state.buffs.items(), key=lambda item: (item[0][0], item[0][1])) if key[0] in state.entities][:max_buffs]
    for (target_id, buff_id), buff in active_buffs:
        target = state.entities.get(target_id)
        buff_rows.append([float(int(target.team == team)), float(target_id), _unit_interval(buff.remaining_ticks / max(1, 20 * 60)), _unit_interval(buff.speed_multiplier / 4.0), _unit_interval(buff.attack_interval_multiplier / 4.0), _unit_interval(buff.damage_multiplier / 4.0), _unit_interval(buff.shield / 1000.0), float(_stable_token(buff_id))])
        buff_ids.append(buff_id)
    while len(buff_rows) < max_buffs:
        buff_rows.append([0.0] * 8)
        buff_ids.append('')
    return {'tick': [_unit_interval(state.tick / max(1, state.time_limit))], 'entity_features': rows, 'entity_ids': ids, 'entity_mask': [1 if item != -1 else 0 for item in ids], 'tower_features': tower_rows, 'projectile_features': projectile_rows, 'projectile_ids': projectile_ids, 'projectile_mask': [1 if item != -1 else 0 for item in projectile_ids], 'area_effect_features': area_rows, 'area_effect_ids': area_ids, 'area_effect_mask': [1 if item != -1 else 0 for item in area_ids], 'buff_features': buff_rows, 'buff_ids': buff_ids, 'buff_mask': [1 if item else 0 for item in buff_ids], 'self_elixir': [player.elixir / 10.0], 'opponent_elixir_known': [0.0], 'self_crowns': [float(player.crowns)], 'opponent_crowns': [float(opponent.crowns)], 'phase_index': [float(state.phase_index)], 'phase_name': state.phase_name, 'hand_card_ids': [vocabulary.get(card_id.casefold(), 0) for card_id in player.hand], 'action_mask': [1.0 if player.elixir >= card_registry.get(card_id).elixir else 0.0 for card_id in player.hand], 'winner': [-1.0 if state.winner is None else float(int(state.winner == team))]}
