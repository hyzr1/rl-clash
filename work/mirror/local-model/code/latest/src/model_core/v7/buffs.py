from __future__ import annotations
from typing import Iterable, Mapping
SIDECAR_SCHEMA = 'cr-il-buffs-sidecar-v8.v1'
FAMILY_CHARACTER = 5
GROUPS = ('towers', 'units')

class BuffJoinError(ValueError):
    pass

def carries_buffs(row: Mapping) -> bool:
    return row.get('hp') is not None and row.get('family') == FAMILY_CHARACTER

def tick_table(raw: Mapping) -> dict:
    out = {}
    for e in raw['entities']:
        if 'buffs' not in e:
            continue
        if e['buffs'] is None:
            raise BuffJoinError(f"tick {raw.get('tick')} entity {e.get('id')}: buff read failed ({e.get('buff_error')})")
        if e['buffs']:
            out[str(e['id'])] = [[b[0], b[1], b[2]] for b in e['buffs']]
    return out

def attach(rows: Iterable[Mapping], record: Mapping) -> list:
    if record.get('kind') != 'buffs' or record.get('schema') != SIDECAR_SCHEMA:
        raise BuffJoinError(f"not a side-car record: kind {record.get('kind')!r} schema {record.get('schema')!r}")
    replay, ticks = (record['replay_id'], record['ticks'])
    rows = list(rows)
    for r in rows:
        if r.get('replay_id') != replay:
            raise BuffJoinError(f"row of {r.get('replay_id')} joined with the side-car of {replay}")
        table = ticks.get(str(r['tick']))
        if table is None:
            raise BuffJoinError(f"{replay}: tick {r['tick']} is not in the side-car")
        seen = set()
        for group in GROUPS:
            for u in r['obs'][group]:
                if 'buffs' in u:
                    raise BuffJoinError(f"{replay}: tick {r['tick']} entity {u.get('id')} already carries buffs")
                if carries_buffs(u):
                    key = str(u['id'])
                    u['buffs'] = [list(b) for b in table.get(key, ())]
                    seen.add(key)
        extra = sorted(set(table) - seen)
        if extra:
            raise BuffJoinError(f"{replay}: tick {r['tick']} owner {r.get('owner')}: side-car entities {extra[:5]} are not HP characters of the row")
    return rows

def check_rows(rows: Iterable[Mapping]) -> dict:
    stats = {'rows': 0, 'unit_rows': 0, 'with_buffs': 0, 'records': 0}
    for r in rows:
        stats['rows'] += 1
        for group in GROUPS:
            for u in r['obs'][group]:
                what = f"{r.get('replay_id')}: tick {r.get('tick')} entity {u.get('id')}"
                if not carries_buffs(u):
                    if 'buffs' in u:
                        raise BuffJoinError(f'{what}: buff list on an entity that is not an HP character')
                    continue
                buffs = u.get('buffs')
                if not isinstance(buffs, list):
                    raise BuffJoinError(f'{what}: no buff list')
                for b in buffs:
                    if not isinstance(b, list) or len(b) != 3 or any((type(v) is not int for v in b)):
                        raise BuffJoinError(f'{what}: malformed buff record {b!r}')
                stats['unit_rows'] += 1
                stats['with_buffs'] += bool(buffs)
                stats['records'] += len(buffs)
    return stats
