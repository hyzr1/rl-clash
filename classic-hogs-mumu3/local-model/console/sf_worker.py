import base64
import copy
import functools
import gc
import hashlib
import hmac
import importlib
import io
import json
import os
import secrets
import sys
import time
import traceback
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None

def _no_core_files():
    if resource is None:
        return
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception as error:
        print(f'sf_worker: the core file limit was not set ({type(error).__name__}: {error})', file=sys.stderr, flush=True)

def limits():
    core = None
    if resource is not None:
        core = [int(v) for v in resource.getrlimit(resource.RLIMIT_CORE)]
    return {'core': core, 'platform': sys.platform}
_no_core_files()
PKG = Path(os.environ.get('SF_ROOT') or Path.home() / 'sfmodel/pkg')
CODE = PKG / 'code/latest'
sys.path[:0] = [str(CODE / 'src'), str(CODE), str(CODE / 'tools')]
OUT = sys.stdout
sys.stdout = sys.stderr
import torch
for _late in ('torch.utils.serialization', 'torch.utils.serialization.config'):
    try:
        importlib.import_module(_late)
    except Exception as _error:
        print(f'sf_worker: {_late} was not imported at start ({type(_error).__name__}: {_error})', file=sys.stderr, flush=True)
torch.set_num_threads(int(os.environ.get('SF_THREADS') or 2))
from model_core.v7 import runtime_guard
runtime_guard.check = functools.partial(runtime_guard.check, runtime_python=sys.prefix)
GUARD = runtime_guard.check()
import env_adapter as EA
if os.environ.get('SF_LIVE_BATTLE_CLOCK') == '1':
    # The live reader controls battle liveness. Fixed replay duration assumptions
    # can otherwise mask all cards while a match is still in progress.
    import numpy as np
    from model_core.nn import schema_sfnet_v1 as live_schema
    from model_core.v7 import features as live_features

    def live_battle_decided(tick, crowns):
        return max(int(crowns[0]), int(crowns[1])) >= 3

    def live_landing_decided(tick, crowns):
        crowns = np.asarray(crowns)
        return np.maximum(crowns[..., 0], crowns[..., 1]) >= 3

    live_features.battle_decided = live_battle_decided
    live_schema.play_landing_decided = live_landing_decided
from model_core.nn.sf_net import SFNet, SFNetConfig, count_parameters
from model_core.nn.vocab_compat import warm_start_vocab
from model_core.barrel_placement import BARREL_KEYS, BarrelPlacement
from model_core.v7 import vocab as V
try:
    TABLES = EA.AdapterTables(EA.ROOT)
except Exception as _error:
    TABLES = None
    print(f'sf_worker: the tables were not read at start ({type(_error).__name__}: {_error}); they are read at the load', file=sys.stderr, flush=True)
PROBE = None
if os.environ.get('SF_TEST_PROBE') == '1':
    PROBE = {'armed': False, 'opened': []}

    def _probe_hook(event, args, _probe=PROBE):
        if event == 'open' and _probe['armed']:
            try:
                if isinstance(args[0], (str, bytes, os.PathLike)):
                    _probe['opened'].append(os.fsdecode(args[0]))
            except Exception:
                pass
    sys.addaudithook(_probe_hook)

def _probe_answer():
    modules = {}
    for name, module in list(sys.modules.items()):
        file = getattr(module, '__file__', None)
        modules[name] = file if isinstance(file, str) else None
    return {'modules': modules, 'opened': list(PROBE['opened']), 'code': str(CODE)}

def _zero(model):
    with torch.no_grad():
        for tensor in list(model.parameters()) + list(model.buffers()):
            tensor.zero_()

def _zero_tensors(item):
    if isinstance(item, torch.Tensor):
        with torch.no_grad():
            item.zero_()
    elif isinstance(item, dict):
        for value in item.values():
            _zero_tensors(value)
    elif isinstance(item, (list, tuple)):
        for value in item:
            _zero_tensors(value)

def _scrub(buffer):
    with buffer.getbuffer() as view:
        zeros = bytes(min(len(view), 1 << 20))
        for at in range(0, len(view), len(zeros) or 1):
            n = min(len(zeros), len(view) - at)
            view[at:at + n] = zeros[:n]
    buffer.close()

def _told(what, error):
    print(f'sf_worker: {what} ({type(error).__name__}: {error})', file=sys.stderr, flush=True)
G0 = {'temperature': {'slot': 1.0, 'cell': 1.0, 'ability': 1.0}, 'greedy': {'slot': True, 'cell': True, 'ability': True}, 'gate_stream': 'shared'}
FORM_NAME = {v: k for k, v in V.FORM_NAMES.items()}
FAMILY = {EA.FAMILY_WAIT: 'wait', EA.FAMILY_PLAY: 'play', EA.FAMILY_ABILITY: 'ability'}

class Worker:

    def __init__(self):
        self.model = self.tables = self.seat = self.clock = self.next = None
        self.barrel_placement = (BarrelPlacement(CODE / 'data' / 'barrel_placement.json')
                                 if os.environ.get('SF_BARREL_PLACEMENT') == '1' else None)
        self.gameplay_policy = None
        self.gameplay_all_decks = os.environ.get('SF_GAMEPLAY_ALL_DECKS') == '1'
        self.gameplay_target_card = os.environ.get('SF_GAMEPLAY_TARGET_CARD', '')
        checkpoint = os.environ.get('SF_GAMEPLAY_CHECKPOINT')
        if checkpoint:
            sys.path.insert(0, str(PKG.parent / 'training' / 'goblin-barrel'))
            if os.environ.get('SF_REPLAY_PLUS') == '1':
                from live_replay_plus import ReplayPlus
                self.gameplay_policy = ReplayPlus(checkpoint)
            elif os.environ.get('SF_HYZR') == '1':
                from live_hyzr import LiveHyzr
                self.gameplay_policy = LiveHyzr(checkpoint)
            else:
                from predict_gameplay import ReplayGameplayPolicy
                self.gameplay_policy = ReplayGameplayPolicy(checkpoint)
        self.gameplay_active = False
        self.crforge_rl_actor = None
        self._crforge_last_raw = None
        self.crforge_rl_path = os.environ.get('SF_CRFORGE_RL') or ''
        self.info = {}
        self.urgent_tick = None
        self.last_query_tick = -100
        self.own_index = 0
        self.late = 0

    def load(self, checkpoint, _name=None):
        self._drop(collect=False)
        source, ck, model = (checkpoint, None, None)
        try:
            ck = torch.load(source, map_location='cpu', weights_only=True)
            if _name is not None:
                checkpoint = _name
            config = copy.deepcopy(dict(ck['model_config']))
            config['policy_params'] = G0
            model = SFNet(SFNetConfig.from_dict(config)).eval()
            result = model.load_state_dict(ck['model_ema'])
            vocab_checkpoint = ck
            if self.crforge_rl_path:
                rl_ck = torch.load(self.crforge_rl_path, map_location='cpu', weights_only=True)
                if rl_ck.get('full_finetune') and 'model_ema' in rl_ck:
                    result = model.load_state_dict(rl_ck['model_ema'])
                    vocab_checkpoint = rl_ck
                elif 'residual_actor' in rl_ck:
                    d_model = model.cfg.d_model
                    actor = torch.nn.Module()
                    actor.trunk = torch.nn.Sequential(
                        torch.nn.LayerNorm(d_model + 18),
                        torch.nn.Linear(d_model + 18, 192),
                        torch.nn.SiLU(),
                        torch.nn.Linear(192, 192),
                        torch.nn.SiLU(),
                    )
                    actor.play_delta = torch.nn.Linear(192, 1)
                    actor.slot_delta = torch.nn.Linear(192, 4)
                    actor.value_head = torch.nn.Linear(192, 1)
                    actor.load_state_dict(rl_ck['residual_actor'])
                    actor.eval()
                    self.crforge_rl_actor = actor
                    orig_peek = model.peek
                    def _rl_peek(tt, pos, state, ticks=None, _orig=orig_peek, _actor=actor, _self=self):
                        out = _orig(tt, pos, state, ticks=ticks)
                        raw = _self._crforge_last_raw
                        seat_obj = _self.seat
                        if raw is not None and seat_obj is not None:
                            import numpy as _np
                            side = int(seat_obj.side)
                            p = next((pl for pl in raw.get('players', ()) if pl.get('owner') == side), {})
                            elixir = float(p.get('elixir_fixed') or 0) / 100000.0
                            tick_val = float(raw.get('tick') or 0)
                            tick_frac = tick_val / 6400.0
                            overtime = float(tick_val >= 3600)
                            tw_hp = [0.0] * 6
                            own_crowns = enemy_crowns = 0
                            for ent in raw.get('entities', ()):
                                nm = ent.get('name') or ''
                                if nm not in ('KingTower', 'PrincessTower'):
                                    continue
                                o = int(ent.get('owner', 0))
                                hp = float(ent.get('hp') or 0)
                                mhp = max(1.0, float(ent.get('max_hp') or 1))
                                idx_base = 0 if o == side else 3
                                if nm == 'KingTower':
                                    tw_hp[idx_base] = hp / mhp
                                elif tw_hp[idx_base + 1] == 0.0:
                                    tw_hp[idx_base + 1] = hp / mhp
                                else:
                                    tw_hp[idx_base + 2] = hp / mhp
                            own_dead = sum(1 for h in tw_hp[1:3] if h <= 0.0)
                            enemy_dead = sum(1 for h in tw_hp[4:6] if h <= 0.0)
                            fam = out['family'][0].detach().cpu().numpy()
                            slt = out['slot'][0].detach().cpu().numpy()
                            val = float(out['value'][0].detach())
                            play_adv = float(fam[1] - fam[0])
                            ab_adv = float(fam[2] - fam[0])
                            slot_norm = _np.clip(slt - _np.max(slt), -10.0, 0.0) / 10.0
                            extra = torch.tensor([[
                                elixir, tick_frac, overtime, enemy_dead / 3.0, own_dead / 3.0,
                                *tw_hp, play_adv, ab_adv, val, *slot_norm.tolist(),
                            ]], dtype=torch.float32, device=out['z'].device)
                            h = _actor.trunk(torch.cat([out['z'], extra], dim=-1))
                            p_delta = _actor.play_delta(h).squeeze(-1)
                            s_delta = _actor.slot_delta(h)
                            out = dict(out)
                            fam_new = out['family'].clone()
                            fam_new[:, 1] = fam_new[:, 1] + p_delta
                            out['family'] = fam_new
                            out['slot'] = out['slot'] + s_delta
                        return out
                    model.peek = _rl_peek
            tables = TABLES if TABLES is not None else EA.AdapterTables(EA.ROOT)
            warm_start_vocab(model, vocab_checkpoint, tables)
            info = {'checkpoint': Path(checkpoint).name, 'parameters': count_parameters(model), 'generation': copy.deepcopy(ck.get('generation')), 'trainer': copy.deepcopy(ck.get('trainer')), 'schema': copy.deepcopy(ck.get('schema')), 'load': str(result), 'guard': GUARD, 'input_rules': config.get('input_rules'), 'decoding': 'G0: card, tile and ability take the best choice; act / wait is sampled'}
            self.model, self.tables, self.info = (model, tables, info)
        except BaseException:
            self.model = self.seat = None
            self.info = {}
            try:
                if model is not None:
                    _zero(model)
            except Exception as error:
                _told('a network of a failed load was not overwritten', error)
            raise
        finally:
            try:
                _zero_tensors(ck)
                if isinstance(source, io.BytesIO):
                    _scrub(source)
            except Exception as error:
                _told('the received model was not overwritten', error)
            source = checkpoint = ck = model = config = result = None
            gc.collect()
        return self.info

    def _drop(self, collect=True):
        had = self.model is not None
        try:
            if had:
                _zero(self.model)
        finally:
            self.model = self.seat = None
            self.info = {}
            if collect:
                gc.collect()
        return had

    def unload(self):
        return {'unloaded': self._drop()}

    def deck_cards(self, deck, level):
        entries = [e for e in self.tables.cards.entries if e.get('key')]
        cards = []
        for item in deck:
            if isinstance(item, dict):
                found = [e for e in entries if e.get('native_gid') == item['gid'] and FORM_NAME[int(e['form'])] == item.get('form', 'base')]
            else:
                found = [e for e in entries if e.get('card_key') == item]
            if not found:
                raise ValueError(f"card {item!r} is not in the model's card vocabulary")
            e = found[0]
            cards.append({'card_key': e.get('card_key') or e['key'], 'registry_card_id': e['key'], 'base_name': e.get('base_name') or e.get('name'), 'form': FORM_NAME[int(e['form'])], 'display_level': int(level), 'native_gid': e.get('native_gid')})
        return cards

    def start(self, side, deck, level, population, raw, seed, client_rules=None):
        raw = EA.client_raw(raw, tracker=False)
        pop = population if isinstance(population, int) else self.tables.tok.population_id(population) if hasattr(self.tables.tok, 'population_id') else population
        rules = {'client_mask': True, 'min_tap_tick': 90} if client_rules is None else client_rules
        self.seat = EA.SeatAdapter(int(side), self.deck_cards(deck, level), self.tables, population=pop, level=int(level), variant='emu', policy=self.model, seed=int(seed), name='console', client_rules=rules)
        self.gameplay_active = self.gameplay_policy is not None and (
            self.gameplay_all_decks or (any(card['card_key'].removesuffix('-ev1').removesuffix('-hero') == self.gameplay_target_card for card in self.seat.deck_cards)
            if self.gameplay_target_card else any(card['card_key'] in BARREL_KEYS for card in self.seat.deck_cards))
        )
        tower_ids = sorted((e['id'] for e in raw['entities'] if e.get('hp') is not None))[:6]
        towers = [e for e in raw['entities'] if e['id'] in tower_ids]
        self.seat.start(raw, towers)
        self.clock = EA.DecisionClock(int(seed) * 1000003 + int(side) & 4294967295)
        self.next = self.clock.next_tick(int(raw['tick']) - 1)
        self.urgent_tick = None
        self.last_query_tick = -100
        self.own_index = 0
        self.late = 0
        return {'towers': [(e['id'], e['name']) for e in towers], 'first_decision_tick': self.next[0], 'deck_ids': list(self.seat.deck_ids), 'deck': [c['card_key'] for c in self.seat.deck_cards],
                'gameplay_active': self.gameplay_active if self.gameplay_policy is not None else None}

    def tick(self, t, raw, opp=(), outcomes=(), tap=True, own_external=(), own_landing=20, own_d=(), blocked_slots=()):
        seat, started = (self.seat, time.perf_counter())
        for idx, D in own_d:
            idx, D = (int(idx), int(D))
            if idx in seat.own_cmds:
                seat.own_cmds[idx]['rec']['D'] = D
                event = seat.evt.get((seat.side, idx))
                if event is not None:
                    event['D'] = D
                if (seat.side, idx) in seat.hist.events:
                    seat.hist.set_own_D(idx, D)
                seat._own_taps_cache = None
                seat._evt_changed()
        for pub in opp:
            seat.on_opp_command(pub, observed_tick=t)
            # Pull one scheduled decision forward, preserving the next random draw.
            earliest = max(t, int(pub['tap']), self.last_query_tick + 3)
            if self.urgent_tick is None or earliest < self.urgent_tick:
                self.urgent_tick = earliest
        for rec in outcomes:
            seat.on_outcome(rec)
        raw = EA.client_raw(raw, tracker=False)
        self._crforge_last_raw = raw
        seat.observe(int(t), raw)
        for rec in own_external:
            seat.on_own_scheduled(rec)
        decision = own = asked = None
        scheduled_tick = self.next[0]
        if self.urgent_tick is not None and self.urgent_tick <= t < self.next[0] and EA.WS.residue_supported(t):
            self.next = (int(t), self.next[1])
        if self.next[0] < t:
            self.late += 1
            self.next = (int(t), self.next[1])
        if self.next[0] == t:
            d = seat.query(int(t), EA.WS.threat(raw, seat.side, self.tables.card_cast), self.next[1],
                           blocked_slots=blocked_slots, barrel_placement=self.barrel_placement,
                           gameplay_policy=self.gameplay_policy if self.gameplay_active else None)
            self.last_query_tick = t
            self.urgent_tick = None
            self.next = self.clock.next_tick(max(int(t), scheduled_tick))
            family = FAMILY[d['family']]
            row = seat.rows[-1]['tokens']['row'] if seat.rows else {}
            if 'ability_ready' in row and row['ability_ready'].any():
                seat.counts['ability_ready_queries'] += 1
            asked = {'family': family, 'probs': [round(float(p), 4) for p in d.get('probs', [])], 'slot_legal': [int(v) for v in row['slot_legal'].reshape(-1)[:4]] if 'slot_legal' in row else None}
            if family == 'play' and d.get('deck_index', -1) >= 0:
                decision = {'family': 'play', 'deck_index': d['deck_index'], 'slot': d['slot'], 'x': d['x'], 'y': d['y'], 'cell': d['cell']}
                own = {'owner': seat.side, 'kind': 'play', 'tap': int(t), 'D': int(t) + int(own_landing), 'deck_index': d['deck_index'], 'x': d['x'], 'y': d['y']}
            elif family == 'ability' and d.get('cgid', -1) >= 0:
                decision = {'family': 'ability', 'cgid': d['cgid']}
                own = {'owner': seat.side, 'kind': 'ability', 'tap': int(t), 'D': int(t) + int(own_landing), 'cgid': d['cgid'], 'x': 0, 'y': 0}
            if decision is not None:
                decision['probs'] = [round(float(p), 4) for p in d.get('probs', [])]
            if own is not None and tap:
                own['source_index'] = self.own_index
                self.own_index += 1
                seat.on_own_scheduled(own)
            else:
                own = None
        return {'decision': decision, 'own': own, 'asked': asked, 'halted': bool(seat.halted), 'ms': round(1000 * (time.perf_counter() - started), 2)}

    def end(self):
        seat, self.seat = (self.seat, None)
        return {} if seat is None else {'flags': seat.flags[:10], 'counts': dict(seat.counts, decided_late=self.late)}
OPS = ('load', 'load_bytes', 'unload', 'limits', 'lease_nonce', 'lease', 'start', 'tick', 'end')
MAX_LINE = 64 << 20
MAX_MODEL = 2000000000

class _OutOfStep(Exception):
    pass

def main():
    worker = Worker()
    stdin = sys.stdin.buffer
    _b64, _hashlib, _hmac, _secrets = (base64, hashlib, hmac, secrets)
    lease = {'secret': None, 'nonce': None, 'until': 0.0, 'enforce': False, 'missed': 0}
    while True:
        line = stdin.readline(MAX_LINE + 1)
        if not line:
            break
        stop, op = (False, None)
        try:
            if len(line) > MAX_LINE:
                raise _OutOfStep('a request line without an end')
            line = line.strip()
            if not line:
                continue
            request = json.loads(line)
            op = request.pop('op', None) if isinstance(request, dict) else None
            if not isinstance(op, str) or (op not in OPS and (not (PROBE is not None and op == '_probe'))):
                raise ValueError('no such request')
            if op == '_probe':
                answer = {'ok': True, **_probe_answer()}
            elif op == 'limits':
                answer = {'ok': True, **limits()}
            elif op == 'load_bytes':
                size = request.get('size')
                if isinstance(size, bool) or not isinstance(size, int) or (not 0 < size <= MAX_MODEL):
                    raise _OutOfStep('load_bytes: the size is not a whole number in range (what follows cannot be told from requests)')
                lease.update(secret=None, nonce=None, until=0.0, enforce=False, missed=0)
                received = io.BytesIO()
                chunk = bytearray(min(1 << 20, size))
                try:
                    left = size
                    with memoryview(chunk) as view:
                        while left:
                            got = stdin.readinto(view[:min(len(chunk), left)])
                            if not got:
                                raise _OutOfStep('load_bytes: the model ended early')
                            received.write(view[:got])
                            left -= got
                    received.seek(0)
                    answer = {'ok': True, **worker.load(received, _name=str(request.get('name') or 'in memory')[:80])}
                finally:
                    try:
                        chunk[:] = bytes(len(chunk))
                        if not received.closed:
                            _scrub(received)
                    except Exception as error:
                        _told('the received bytes were not overwritten', error)
                    del received, chunk
                secret = request.get('lease_secret')
                lease.update(secret=_b64.b64decode(secret) if secret else None, nonce=None, until=time.monotonic() + 60.0, enforce=bool(request.get('enforce')), missed=0)
            elif op == 'load':
                lease.update(secret=None, nonce=None, until=0.0, enforce=False, missed=0)
                answer = {'ok': True, **worker.load(**request)}
            elif op == 'lease_nonce':
                lease['nonce'] = _secrets.token_urlsafe(18)
                answer = {'ok': True, 'nonce': lease['nonce']}
            elif op == 'lease':
                ttl = request.get('ttl')
                ttl = int(ttl) if isinstance(ttl, (int, float)) and (not isinstance(ttl, bool)) and (ttl == int(ttl)) else 0
                good = lease['secret'] is not None and lease['nonce'] and (request.get('nonce') == lease['nonce']) and (0 < ttl <= 120) and _hmac.compare_digest(str(request.get('mac') or ''), _hmac.new(lease['secret'], f"{lease['nonce']}|{ttl:d}".encode(), _hashlib.sha256).hexdigest())
                if good:
                    lease.update(until=time.monotonic() + ttl, nonce=None)
                answer = {'ok': bool(good), **({} if good else {'error': 'lease: not a lease for this battle'})}
            elif op == 'unload':
                lease.update(secret=None, nonce=None, until=0.0, enforce=False)
                answer = {'ok': True, **worker.unload()}
            elif op in ('start', 'tick') and worker.model is None:
                raise ValueError('no model is loaded')
            elif op == 'tick' and lease['secret'] is not None and (time.monotonic() > lease['until']) and (lease.__setitem__('missed', lease['missed'] + 1) or lease['enforce']):
                answer = {'ok': False, 'error': 'lease'}
            else:
                answer = {'ok': True, **(getattr(worker, op)(**request) or {})}
                if op == 'end' and lease['secret'] is not None:
                    answer['lease_missed'] = lease['missed']
        except _OutOfStep as error:
            answer, stop = ({'ok': False, 'error': f'{error}; the model process ends', 'exit': True}, True)
        except Exception as error:
            answer = {'ok': False, 'error': f'{type(error).__name__}: {error}', 'trace': traceback.format_exc()[-1500:]}
        OUT.write(json.dumps(answer, default=str) + '\n')
        OUT.flush()
        if op in ('load', 'load_bytes') and (not answer.get('ok')):
            gc.collect()
        if PROBE is not None:
            PROBE['armed'] = True
        if stop:
            break
if __name__ == '__main__':
    main()
