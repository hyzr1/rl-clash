from __future__ import annotations
import csv
import re
from pathlib import Path
from typing import Any
from .cards import CardRegistry
from .model import CardDefinition, TargetType, UnitKind
_SECTION = re.compile('^\\[([^]]+)\\]')

def _norm(value: str) -> str:
    return re.sub('[^a-z0-9]', '', value.lower())

def parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if not value:
        return None
    if len(value) >= 2 and value[0] == value[-1] and (value[0] in {'"', "'"}):
        return value[1:-1]
    if value.lower() in {'true', 'false'}:
        return value.lower() == 'true'
    if value.startswith('{') and value.endswith('}'):
        result: dict[str, Any] = {}
        for part in value[1:-1].split(','):
            if '=' in part:
                key, item = part.split('=', 1)
                result[key.strip()] = parse_scalar(item)
        return result
    if value.startswith('[') and value.endswith(']'):
        return [parse_scalar(item) for item in value[1:-1].split(',') if item.strip()]
    try:
        return float(value) if '.' in value else int(value)
    except ValueError:
        return value

def read_toml_sections(path: str | Path) -> dict[str, dict[str, Any]]:
    sections: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] | None = None
    for raw_line in Path(path).read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        match = _SECTION.match(line)
        if match:
            current = sections.setdefault(match.group(1), {})
            continue
        if not line or line.startswith('#') or '=' not in line or (current is None):
            continue
        key, raw = line.split('=', 1)
        current[key.strip()] = parse_scalar(raw.split('#', 1)[0])
    return sections

def _target(section: dict[str, Any]) -> TargetType:
    if section.get('TargetOnlyBuildings'):
        return TargetType.BUILDINGS
    air = bool(section.get('AttacksAir', False))
    ground = bool(section.get('AttacksGround', False))
    if air and ground:
        return TargetType.BOTH
    if air:
        return TargetType.AIR
    if ground:
        return TargetType.GROUND
    return TargetType.BUILDINGS

def _number(value: Any, default: int=0) -> int:
    if isinstance(value, dict):
        value = value.get('BaseDamage', value.get('Damage', default))
    try:
        return int(value)
    except (TypeError, ValueError):
        return default

def _float(value: Any, default: float=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

def _tower_multiplier(value: Any) -> float:
    parsed = _float(value, 0.0)
    return max(0.0, min(2.0, 1.0 + parsed / 100.0))

def _projectile_values(sections: dict[str, dict[str, Any]], *names: str) -> dict[str, Any]:
    for name in names:
        if name and f'PROJECTILE.{name}' in sections:
            candidate = sections[f'PROJECTILE.{name}']
            if 'Damage' in candidate or 'AoeToAir' in candidate or 'AoeToGround' in candidate:
                return candidate
        if name and f'EXT.{name}' in sections:
            candidate = sections[f'EXT.{name}']
            if 'Damage' in candidate:
                return candidate
    for key, candidate in sections.items():
        if key.startswith(('PROJECTILE.', 'EXT.')) and 'Damage' in candidate:
            return candidate
    return {}

def character_to_card(path: str | Path, *, card_id: str | None=None, kind: UnitKind=UnitKind.TROOP, elixir: int=0, count: int=1) -> CardDefinition:
    sections = read_toml_sections(path)
    character_key = next((key for key in sections if key.startswith(('CHARACTER.', 'BUILDING.')) and key.count('.') == 1), None)
    if character_key is None:
        raise ValueError(f'no CHARACTER section in {path}')
    values = sections[character_key]
    name = str(values.get('Name') or character_key.split('.', 1)[1])
    identifier = card_id or Path(path).stem
    hitpoints = _number(values.get('Hitpoints', 0))
    damage = _number(values.get('Damage', 0))
    projectile_name = str(values.get('Projectile') or '')
    projectile_values: dict[str, Any] = _projectile_values(sections, projectile_name, str(values.get('CustomFirstProjectile') or ''))
    damage_projectile_values = projectile_values
    if 'Damage' not in damage_projectile_values:
        damage_projectile_values = next((candidate for key, candidate in sections.items() if key.startswith('PROJECTILE.') and 'Damage' in candidate), projectile_values)
    if not damage:
        damage = _number(damage_projectile_values.get('Damage', 0))
    interval = _number(values.get('HitSpeed', 1000), 1000)
    projectile_speed = _number(damage_projectile_values.get('Speed', projectile_values.get('Speed', 0)))
    projectile_lifetime_ms = _number(damage_projectile_values.get('LifeTime', damage_projectile_values.get('Lifetime', 0)))
    deploy_ms = _number(values.get('DeployTime', values.get('DeployDelay', 0)))
    return CardDefinition(card_id=identifier, name=name, kind=kind, elixir=elixir, hitpoints=hitpoints, damage=damage, attack_interval=max(1, round(interval / 50)), move_speed=_float(values.get('Speed', 0)) / 1000 / 50, attack_range=_float(values.get('Range', 1000), 1000) / 1000, radius=_float(values.get('CollisionRadius', 350), 350) / 1000, target=_target(values), flying=bool(values.get('Flying', False) or values.get('IsFlying', False) or _number(values.get('FlyingHeight', 0)) > 0), lifetime=max(1, round(_number(values.get('LifeTime', 0)) / 50)) if _number(values.get('LifeTime', 0)) else None, count=max(1, count), projectile_speed=max(0, round(projectile_speed / 1000 / 20 * 1000)), projectile_lifetime=None if projectile_lifetime_ms <= 0 else max(1, round(projectile_lifetime_ms / 50)), projectile_radius=_float(damage_projectile_values.get('ProjectileRadius', damage_projectile_values.get('Radius', 0))) / 1000, projectile_chain_radius=_float(projectile_values.get('ChainedHitRadius', 0)) / 1000, projectile_chain_count=_number(projectile_values.get('ChainedHitCount', 0)), projectile_pushback=_float(damage_projectile_values.get('Pushback', 0)) / 1000, projectile_aoe_air=bool(damage_projectile_values.get('AoeToAir', projectile_values.get('AoeToAir', False))), projectile_aoe_ground=bool(damage_projectile_values.get('AoeToGround', projectile_values.get('AoeToGround', False))), projectile_target_buff=str(damage_projectile_values.get('TargetBuff') or projectile_values.get('TargetBuff') or '') or None, deploy_ticks=max(0, round(deploy_ms / 50)), projectile_id=projectile_name or None, action_graph=tuple((str(value) for value in (values.get('OnStartingAction'), values.get('OnHitAction')) if value)), target_filter_name=str(values.get('TargetFilter') or values.get('TargetResolver') or '') or None)

def registry_from_characters(directory: str | Path, *, allow_zero_elixir: bool=True) -> CardRegistry:
    cards = []
    for path in sorted(Path(directory).glob('*.toml')):
        try:
            card = character_to_card(path)
        except ValueError:
            continue
        if not allow_zero_elixir and card.elixir == 0:
            continue
        cards.append(card)
    return CardRegistry(cards)

def read_logic_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))

def _table_rows(root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for filename in ('spells_characters.csv', 'spells_buildings.csv', 'spells_other.csv'):
        path = root / filename
        if not path.exists():
            continue
        for row in read_logic_csv(path):
            if row.get('Name') and row['Name'] != 'string':
                row['_table'] = filename
                rows.append(row)
    return rows

def _character_paths(root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for path in sorted((root / 'characters').glob('*.toml')):
        paths[_norm(path.stem)] = path
        try:
            sections = read_toml_sections(path)
        except (OSError, UnicodeDecodeError):
            continue
        for section in sections:
            if '.' in section and section.split('.', 1)[0] in {'CHARACTER', 'BUILDING', 'SPELL_OTHER'}:
                paths[_norm(section.split('.', 1)[1])] = path
    return paths

def _character_path_for_card(root: Path, paths: dict[str, Path], card_name: str, summon: str) -> Path | None:
    for reference in (summon, card_name):
        if reference and _norm(reference) in paths:
            return paths[_norm(reference)]
    aliases = {'threemusketeers': 'threemusketeerrework', 'icewizard': 'icewizard', 'electrowizard': 'electrowizard', 'three_musketeers': 'threemusketeerrework'}
    for reference in (summon, card_name):
        key = aliases.get(_norm(reference), _norm(reference))
        if key in paths:
            return paths[key]
    return None

def _spell_path(card_name: str, row: dict[str, str], paths: dict[str, Path]) -> Path | None:
    references = [row.get('AreaEffectObject', ''), row.get('SummonCharacter', ''), card_name]
    aliases = {'fireball': 'fireballspell', 'rocket': 'rocketspell', 'arrows': 'arrows', 'zap': 'zap', 'freeze': 'freeze', 'poison': 'poison', 'tornado': 'tornado', 'icewizardcold': 'icewizard', 'electrowizardzap': 'electrowizard'}
    for ref in references:
        key = aliases.get(_norm(ref), _norm(ref))
        if key in paths:
            return paths[key]
    return None

def registry_from_logic_tables(decoded_dir: str | Path) -> CardRegistry:
    root = Path(decoded_dir)
    rows = _table_rows(root)
    paths = _character_paths(root)
    cards: list[CardDefinition] = []
    for row in rows:
        card_id = (row.get('Name') or '').strip()
        character = (row.get('SummonCharacter') or '').strip()
        if not card_id:
            continue
        try:
            elixir = int(row.get('ManaCost') or 0)
            count = int(row.get('SummonNumber') or 1)
        except ValueError:
            elixir, count = (0, 1)
        table = row.get('_table', '')
        kind = UnitKind.BUILDING if table == 'spells_buildings.csv' else UnitKind.SPELL if table == 'spells_other.csv' else UnitKind.TROOP
        path = _character_path_for_card(root, paths, card_id, character)
        if path is None and kind is UnitKind.SPELL:
            path = _spell_path(card_id, row, paths)
        if path is None:
            cards.append(CardDefinition(card_id=card_id, name=card_id, kind=kind, elixir=elixir, count=max(1, count)))
            continue
        try:
            if kind is UnitKind.SPELL:
                base = CardDefinition(card_id=card_id, name=card_id, kind=kind, elixir=elixir, count=max(1, count))
            else:
                base = character_to_card(path, card_id=card_id, kind=kind, elixir=elixir, count=count)
        except (ValueError, OSError, UnicodeDecodeError):
            continue
        if kind is UnitKind.SPELL:
            sections = read_toml_sections(path)
            effect = next((v for k, v in sections.items() if k.startswith(('PROJECTILE.', 'AEO.'))), {})
            damage = _number(effect.get('Damage', base.damage), base.damage)
            radius = _float(effect.get('Radius', 0)) / 1000
            air = bool(effect.get('AoeToAir', False))
            ground = bool(effect.get('AoeToGround', False))
            target = TargetType.BOTH if air and ground else TargetType.AIR if air else TargetType.GROUND if ground else base.target
            buff = next((v for k, v in sections.items() if k.startswith('BUFF.')), {})
            tower_percent = effect.get('CrownTowerDamagePercent', buff.get('CrownTowerDamagePercent'))
            life_ms = _number(effect.get('LifeDuration', base.lifetime or 0))
            interval_ms = _number(effect.get('HitSpeed', buff.get('HitFrequency', 50)))
            base = CardDefinition(card_id=base.card_id, name=base.name, kind=base.kind, elixir=base.elixir, hitpoints=base.hitpoints, damage=damage, attack_interval=base.attack_interval, move_speed=base.move_speed, attack_range=base.attack_range, radius=base.radius, target=target, flying=base.flying, lifetime=base.lifetime, count=base.count, area_radius=radius, tower_damage_multiplier=_tower_multiplier(tower_percent), damage_over_time=_number(buff.get('DamagePerSecond', 0)), area_lifetime=None if life_ms <= 0 else max(1, round(life_ms / 50)), area_tick_interval=max(1, round(interval_ms / 50)), area_effect_id=str(row.get('AreaEffectObject') or '') or None, buff_ids=tuple((str(k.split('.', 1)[1]) for k in sections if k.startswith('BUFF.'))), action_graph=tuple((str(v) for k in sections for v in (sections[k].get('OnStartingAction'),) if v)))
            spawn_name = str(effect.get('SpawnCharacter') or '') or None
            spawn_interval = _number(effect.get('SpawnInterval', 0))
            spawn_initial = _number(effect.get('SpawnInitialDelay', 0))
            base = CardDefinition(**{**base.__dict__, 'area_spawn_character': spawn_name, 'area_spawn_interval': None if spawn_interval <= 0 else max(1, round(spawn_interval / 50)), 'area_spawn_initial_delay': None if spawn_initial <= 0 else max(0, round(spawn_initial / 50)), 'area_spawn_count': max(1, _number(effect.get('SpawnCharacterCount', 1)))})
        cards.append(base)
    return CardRegistry(cards)
