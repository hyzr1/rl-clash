from __future__ import annotations
from dataclasses import dataclass
import csv
from pathlib import Path
from .fixed import ms_to_ticks

def _int(value: str | None) -> int | None:
    if value in (None, ''):
        return None
    try:
        return int(value)
    except ValueError:
        return None

@dataclass(frozen=True)
class AbilitySpec:
    name: str
    mana_cost: int | None
    cooldown_ticks: int | None
    cast_ticks: int | None
    trigger_delay_ticks: int | None
    buff: str | None
    pending_buff: str | None
    area_effect: str | None
    morph_target: str | None
    activation_spawn_character: str | None
    activation_spawn_delay_ticks: int | None
    on_activation_action: str | None
    unresolved_fields: tuple[str, ...] = ()

def load_abilities(path: str | Path, *, ticks_per_second: int=20) -> dict[str, AbilitySpec]:
    result: dict[str, AbilitySpec] = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            name = str(row.get('Name') or '').strip()
            if not name or name == 'String':
                continue
            unresolved = tuple((key for key in ('Stats', 'ResurrectChargeFilter', 'DashTargetFurthest', 'SwitchLanes') if row.get(key)))
            result[name] = AbilitySpec(name=name, mana_cost=_int(row.get('ManaCost')), cooldown_ticks=None if _int(row.get('Cooldown')) is None else ms_to_ticks(_int(row.get('Cooldown')) or 0, ticks_per_second), cast_ticks=None if _int(row.get('CastTime')) is None else ms_to_ticks(_int(row.get('CastTime')) or 0, ticks_per_second), trigger_delay_ticks=None if _int(row.get('TriggerDelay')) is None else ms_to_ticks(_int(row.get('TriggerDelay')) or 0, ticks_per_second), buff=row.get('Buff') or None, pending_buff=row.get('PendingBuff') or None, area_effect=row.get('AreaEffectObject') or None, morph_target=row.get('MorphTarget') or None, activation_spawn_character=row.get('ActivationSpawnCharacter') or None, activation_spawn_delay_ticks=None if _int(row.get('ActivationSpawnDeployTime')) is None else ms_to_ticks(_int(row.get('ActivationSpawnDeployTime')) or 0, ticks_per_second), on_activation_action=row.get('OnActivationAction') or None, unresolved_fields=unresolved)
    return result
__all__ = ['AbilitySpec', 'load_abilities']
