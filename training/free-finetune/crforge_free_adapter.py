"""Experimental, loss-aware CRForge observation adapter.

Converts the observable board for the Free model's existing client tokenizer.
The simulator supplies seat-visible fields. Command history requires a separate
event stream, and fields absent from the board are represented as unavailable.
"""
from collections import defaultdict
import json
from operator import itemgetter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

class ConversionError(ValueError):
    pass

class Adapter:
    def __init__(self, metadata):
        self.schema = metadata['schema']
        self.vocab = metadata['vocabulary']['names']
        self.header = defaultdict(list)
        for i, name in enumerate(self.schema['header_fields']): self.header[name].append(i)
        self.ent = {name:i for i,name in enumerate(self.schema['entity_fields'])}
        self._entity_columns = itemgetter(*(self.ent[name] for name in (
            'kind', 'side', 'row', 'id', 'x', 'y', 'hp', 'max_hp', 'level', 'deploy_ms',
            'dx', 'dy', 'state', 'aim_x', 'aim_y', 'target', 'time_left_ms',
        )))
        path = ROOT / 'local-model' / 'code' / 'latest' / 'data' / 'asset_names_v7.json'
        table = json.loads(path.read_text(encoding='utf-8'))['names']
        self.ids = defaultdict(list)
        for native, name in table.items(): self.ids[name.lower()].append(int(native))
        self.assets = [
            candidates[0] if len(candidates) == 1 else None
            for candidates in (self.ids.get(name.lower(), ()) if name else () for name in self.vocab)
        ]

    def field(self, obs, name):
        positions = self.header.get(name)
        if not positions: raise ConversionError(f'missing header field {name}')
        if len(positions) == 1:
            return int(obs[positions[0]])
        return [int(obs[i]) for i in positions]

    def convert(self, obs):
        if obs.shape != (int(self.schema['seat_ints']),): raise ConversionError('wrong observation shape')
        seat = self.field(obs, 'seat')
        if seat not in (0,1): raise ConversionError('invalid seat')
        count = self.field(obs, 'entity_count')
        if self.field(obs, 'entity_overflow'): raise ConversionError('entity rows were truncated')
        if not 0 <= count <= self.schema['max_entities']: raise ConversionError('invalid entity count')
        rows = obs[self.schema['header_ints']:].reshape(self.schema['max_entities'],self.schema['entity_ints'])[:count]
        entities=[]
        for row in rows.tolist():
            (kind, rel, index, uid, x, y, hp, max_hp, level, deploy_ms,
             dx, dy, state, aim_x, aim_y, target, time_left_ms) = self._entity_columns(row)
            if rel == 2: raise ConversionError('neutral entity owner unsupported')
            if rel not in (0,1): raise ConversionError('invalid entity owner')
            if kind not in (1,2,3,4): raise ConversionError('unsupported entity kind')
            mapped = 0 <= index < len(self.vocab)
            name = self.vocab[index] if mapped else None
            if seat == 1: x,y = 18000-x,32000-y
            entities.append({'simulator_id':uid, 'kind':kind, 'owner':seat if rel==0 else 1-seat,
                             'asset_id':self.assets[index] if mapped else None,
                             'name':name, 'x':x, 'y':y,
                             'hp':None if hp < 0 else hp, 'max_hp':max_hp,
                             'level':level, 'deploy_left_ms':deploy_ms,
                             'dx':dx, 'dy':dy, 'state':state, 'aim_x':aim_x, 'aim_y':aim_y,
                             'target':target, 'time_left_ms':time_left_ms})
        return {'tick':self.field(obs,'tick'), 'seat':seat, 'elixir_fixed':self.field(obs,'elixir'),
                'hand_card_ids':self.field(obs,'hand_card'), 'deck_card_ids':self.field(obs,'deck'),
                'entities':entities}

    def raw_board(self, obs):
        """Translate one seat's view without copying information from the other seat."""
        view = self.convert(obs)
        seat = view['seat']
        deck = view['deck_card_ids']
        if len(set(deck)) != 8 or min(deck) < 0:
            raise ConversionError('expected eight distinct deck cards')
        indices = {card: i for i, card in enumerate(deck)}

        def slots(cards):
            if any(card >= 0 and card not in indices for card in cards):
                raise ConversionError('hand or queue card missing from deck')
            return [indices.get(card, -1) for card in cards]

        players = [dict(owner=i, hand=[-1]*4, queue=[], elixir_fixed=None,
                        ab_slots=[], ab_block_mask=0) for i in (0, 1)]
        players[seat].update(hand=slots(view['hand_card_ids']),
                             queue=slots(self.field(obs, 'queue')),
                             elixir_fixed=view['elixir_fixed'])
        kinds = {1: 5, 2: 5, 3: 4, 4: 3}
        ids = {e['simulator_id']: kinds[e['kind']] * 1000000 + e['simulator_id']
               for e in view['entities']}
        if len(ids) != len(view['entities']) or any(not 0 <= k < 1000000 for k in ids):
            raise ConversionError('invalid or duplicate simulator entity ID')
        entities = []
        direction = 1 if seat == 0 else -1
        single_tick = self.field(obs, 'decision_ticks') == 1
        for entity in view['entities']:
            x, y = entity['x'], entity['y']
            kind = entity['kind']
            hp = entity['hp'] if kind in (1, 2) else None
            row = dict(id=ids[entity['simulator_id']], owner=entity['owner'],
                       asset_id=entity['asset_id'] if entity['asset_id'] is not None else -1,
                       name=entity['name'], hp=hp, max_hp=entity['max_hp'],
                       x=x, y=y,
                       px=x-direction*entity['dx'] if single_tick else x,
                       py=y-direction*entity['dy'] if single_tick else y,
                       z=0, pz=0, play_index=-1,
                       level=entity['level'], state=entity['state'], deploy_left_ms=entity['deploy_left_ms'],
                       heading=[0, 0], ab_busy=0, ab_lock=0, uflags=0)
            if kind == 3:
                tx, ty = entity['aim_x'], entity['aim_y']
                if not (0 <= tx <= 18000 and 0 <= ty <= 32000):
                    tx = ty = None
                elif seat == 1:
                    tx, ty = 18000 - tx, 32000 - ty
                row.update(tx=tx, ty=ty, source_id=-1, target_id=ids.get(entity['target'], -1))
            elif kind == 4:
                row.update(area_left_ms=entity['time_left_ms'], source_id=-1)
            entities.append(row)
        return dict(tick=view['tick'], players=players, entities=entities), [
            row for row, entity in zip(entities, view['entities']) if entity['kind'] == 2]
