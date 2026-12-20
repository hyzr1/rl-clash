from __future__ import annotations
import json
from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
APPDIR = Path.home() / 'app'
ROOT = Path(os.environ.get('SF_HOME') or Path.home() / 'sfmodel')
PACKAGE = ROOT / 'pkg'
PYTHON = ROOT / 'env/bin/python'
NAMES = Path(os.environ.get('SF_NAMES') or APPDIR / 'engine_names.json')
WORKER = HERE / 'sf_worker.py'
PREFIX = 'sf:'
MODELS = {'sf:standard-free': (ROOT / 'standard-free.bin', 'Standard Free Version')}
ABILITY_BLOCK_MASK = 29681792
FORMS = {0: 'base', 1: 'evolution', 2: 'hero'}
_names = None

def names() -> dict:
    global _names
    if _names is None:
        _names = json.loads(NAMES.read_text())['names']
    return _names

def available() -> list[str]:
    return [m for m, (path, _) in MODELS.items() if path.is_file() and PYTHON.is_file()]

def is_sf(model) -> bool:
    return bool(model) and str(model).startswith(PREFIX)
handles = is_sf

def runner(name: str):
    return FreeRunner(name)

def _byte(word: int, n: int) -> int:
    return int(word) >> 8 * n & 255

# These child objects share their source card, but are distinct from the King.
# Preserve their identities without attributing either to a specific attack.
KING_CHILD_IDS = {1075833378, 2959907460}

# Source-card scoped labels. No inferred projectile phase or unit identity.
CANNON_EFFECT_IDS = {2167847115, 2347974461, 2589941728}

def translate(frame: dict, unknown: set | None=None) -> dict:
    table = names()
    index_of = {}
    entities = []
    for e in frame['entities']:
        uid = int(e['category'])
        family = uid // 1000000
        us = e.get('us') or {}
        ent, prj = (us.get('ent') or (), us.get('prj') or ())
        name = table.get(str(e['data_id']))
        data_id = int(e['data_id']) & 0xffffffff
        if name is None and e.get('card_id') == 26000108 and data_id in KING_CHILD_IDS:
            name = f"BarbarianKing_Child_{data_id}"
        if name is None and e.get('card_id') == 13000096 and data_id in CANNON_EFFECT_IDS:
            name = f"Cannon_EV1_Effect_{data_id}"
        if name is None:
            name = f"unknown-{e['data_id']}"
            if unknown is not None:
                unknown.add((e['data_id'], e.get('card_id')))
        hp = int(e['hp']) if family == 5 and int(e.get('hp', -1)) >= 0 else None
        z = int(us.get('z') or 0)
        row = {'id': uid, 'owner': int(e['side']), 'asset_id': int(e['data_id']), 'name': name, 'hp': hp, 'x': int(e['x']), 'y': int(e['y']), 'px': int(e['tx']), 'py': int(e['ty']), 'z': z}
        if family == 4:
            row['pz'] = int(prj[2]) if len(prj) > 4 else z
            row['play_index'] = int(prj[4]) if len(prj) > 4 else -1
            aim = us.get('aim') or (row['x'], row['y'])
            row.update(tx=int(aim[0]), ty=int(aim[1]), source_id=int(us.get('source', -1)), target_id=int(us.get('aim_object', -1)))
        elif family == 3:
            raw = us.get('area_raw') or ()
            row['pz'] = z
            row['play_index'] = int(raw[1]) if len(raw) > 1 else -1
            row.update(area_left_ms=int(us.get('area_ms', 0)), source_id=-1)
        else:
            row['pz'] = int(ent[1]) if len(ent) > 30 else z
            row['play_index'] = int(ent[3]) if len(ent) > 30 else -1
            heading = [int(ent[8]), int(ent[9])] if len(ent) > 30 else [0, 256 if int(e['side']) == 0 else -256]
            row.update(level=int(e.get('level') or 0), state=int(e.get('behavior_state_raw') or 0), deploy_left_ms=int(e.get('deploy_remaining') or 0), heading=heading)
            if hp is not None:
                tags = us.get('tags') or (0, 0)
                row.update(max_hp=int(e['max_hp']), ab_busy=_byte(ent[30], 0) if len(ent) > 30 else 0, ab_lock=_byte(ent[22], 2) if len(ent) > 30 else 0, uflags=int(tags[0]) | int(tags[1]) << 32)
        index_of[uid] = row['play_index']
        entities.append(row)
    players = [None, None]
    for p in frame['players']:
        side = int(p['side'])
        hand = [int(i) for i in p.get('hand_deck_indices') or ()][:4]
        slots = []
        for a in p.get('abilities') or ():
            units = [u for u in a.get('units') or () if int(u) >= 0]
            if not a.get('character_id') or not units:
                slots.append({})
                continue
            slots.append({'card': int(a['character_id']), 'cooldown': int(a.get('cooldown_ms') or 0), 'uses': int(a.get('charges', -1)), 'unit_index': index_of.get(int(units[0]), -1), 'unit_uids': [int(u) for u in units], 'card_match': 1, 'ab_ad': 1})
        players[side] = {'owner': side, 'hand': hand + [-1] * (4 - len(hand)), 'queue': [int(i) for i in p.get('cycle_deck_indices') or ()], 'elixir_fixed': int(p['elixir_raw']), 'ab_slots': slots, 'ab_block_mask': ABILITY_BLOCK_MASK}
    return {'tick': int(frame['game_tick']), 'players': players, 'entities': entities}

def deck_of(player: dict) -> list[dict]:
    flags = list(player.get('deck_form_flags') or ()) + [0] * 8
    return [{'gid': int(c), 'form': FORMS.get(int(flags[i]), 'base')} for i, c in enumerate(player['deck_card_ids'])]

def queue_event(c, casters):
    """Card IDs identify plays. Ability commands identify the caster instead."""
    try:
        side,t,uid=int(c['side']),int(c['t']),int(c['a'])
        kind=int(c.get('kind',1))
        if side not in (0,1) or t<0:
            return None
        if kind==1:
            card=int(c.get('card') or 0)
            if card<=0:
                return None
            return (side,t,card,uid,int(c['b']),True)
        # Other command types must reference a known ability unit.
        if uid<=0 or (kind!=2 and (side,uid) not in casters):
            return None
        return (side,t,0,uid,0,False)
    except (ValueError,KeyError,TypeError):
        return None

def command(c: dict, index: int) -> dict:
    play=int(c.get('kind',1))==1
    return dict(owner=int(c['side']),source_index=int(index),tap=int(c['t']),D=int(c['t'])+20,
                kind='play' if play else 'ability',card_gid=int(c['card']) if play else None,
                x=int(c['a']) if play else 0,y=int(c['b']) if play else 0,
                pd=int(c.get('pd') or 0) if play else None,cgid=None if play else int(c['a']))
OWN_LANDING = 20
CARD_RECEIPT_TICKS = 35

class FreeRunner:
    app_inputs = False
    has_extras = False
    deal_rule = False
    uses_firstlight_observation = False
    api_deck_state = 'n/a'
    opponent_source = 'not tracked (the model reads the cards they play from the command queue)'
    decision_ticks = 1
    elixir_lead = 0
    target_delay = 22
    first_decision_tick = 0
    unknown_cards = ()
    fast_reaction = True
    policy_name = "sf's policy"

    def __init__(self, model: str, device: str='cpu'):
        import subprocess
        self.model_name = model
        self.checkpoint, self.what = MODELS[model]
        self.sample = True
        self.messages: list[str] = []
        self.side = 0
        self.opponent_seen: set[int] = set()
        self.frame, self.plays, self.queue = (None, [], [])
        self.process = subprocess.Popen([str(PYTHON), '-I', '-B', str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env={**os.environ, 'SF_ROOT': str(PACKAGE)})
        info = self._call(op='load', checkpoint=str(self.checkpoint))
        self.update = info.get('generation')
        self.messages.append(f"{model}: {self.what}; {info.get('parameters'):,} parameters, the model's code unchanged in its own process; {info.get('decoding')}")
        self.messages.append(f"{model}: APPROXIMATE inputs in this first test: ability slots are built from our reader, not read (hero ability may be off); a projectile's source is another memory word than the model's; a spell area has no source")
        self._reset()

    def _reset(self):
        self.started = False
        self.last_tick = -1
        self.failures = 0
        self.commands = {}
        self.caster_names = {}
        self.counter = {0: 0, 1: 0}
        self.outcomes = []
        self.own = []
        self.unknown = set()
        self.told_unknown = set()

    def _call(self, **request) -> dict:
        self.process.stdin.write(json.dumps(request) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('the model process has stopped')
        answer = json.loads(line)
        if not answer.get('ok'):
            raise RuntimeError(answer.get('error') or 'the model process refused')
        return answer

    def close(self) -> None:
        process, self.process = (getattr(self, 'process', None), None)
        if process is not None and process.poll() is None:
            try:
                process.stdin.close()
                process.wait(timeout=3)
            except Exception:
                process.kill()

    def __del__(self):
        self.close()

    def set_action_temperature(self, temperature) -> None:
        pass

    def warm_up(self) -> float:
        return 0.0

    def turn_tick(self, tick: int) -> int:
        return int(tick)

    def observe(self, observation) -> None:
        pass

    def register_plays(self, plays, revealed=None):
        for p in plays:
            if p.get('kind', 'card') == 'card' and int(p.get('side', -1)) == 1 - self.side:
                self.opponent_seen.add(int(p['card_id']))
        return []

    def adopt_api_deck(self, cards) -> str:
        return ''

    def attribute_opponent_abilities(self, plays, opponent_player) -> list[str]:
        return []

    def tracked_decks(self):
        return None

    def hand_forms(self, *args, **kwargs):
        return None

    def start_battle(self, our_deck, opponent_deck, actor_owner: int, observation=None, initial_elixir=None, **_):
        self.side = int(actor_owner)
        self.opponent_seen = set()
        self._reset()

    def end_battle(self) -> None:
        if getattr(self, 'started', False):
            try:
                end = self._call(op='end')
                self.messages.append(f"{self.model_name}: battle over; the model's own checks: {end.get('counts')}" + (f"; FLAGS {end.get('flags')}" if end.get('flags') else ''))
            except Exception as error:
                self.messages.append(f'{self.model_name}: end failed: {error}')
        self.started = False

    def see(self, frame: dict, plays: list[dict], queue: list[dict] | None=None) -> None:
        self.frame, self.plays, self.queue = (frame, plays, queue or [])

    def check_line(self, plays: int) -> str:
        return f'{self.model_name}: {plays} plays; {len(self.commands)} commands read from the queue; {len(self.own)} of our plays not yet seen in it'

    def decide(self, observation):
        frame = self.frame
        tick = int(frame['game_tick'])
        if tick <= self.last_tick or self.failures >= 5:
            return []
        me = next((p for p in frame['players'] if int(p['side']) == self.side))
        try:
            raw = translate(frame, self.unknown)
            # Preserve a recently vanished caster across queue delivery.
            for unit in raw['entities']:
                if unit['owner'] != self.side and unit['id']//1000000 == 5:
                    self.caster_names[unit['owner'],unit['id']] = (tick,unit['name'])
            if not self.started:
                if not me.get('deck_card_ids'):
                    return []
                start = self._call(op='start', side=self.side, deck=deck_of(me), level=16, population=1, raw=raw, seed=int(frame.get('seed') or 0) & 2147483647)
                self.started, self.last_tick = (True, tick)
                self.messages.append(f"{self.model_name}: our deck in the model's names: {', '.join(start['deck'])}")
                if start.get('gameplay_active') is False:
                    self.messages.append('Standard Free is active for this battle. The selected Log Bait model requires Goblin Barrel.')
                return []
            opp, own_d = ([], [])
            casters={(int(p['side']),int(u)) for p in frame['players']
                     for slot in p.get('abilities') or () for u in slot.get('units') or () if u is not None and int(u)>0}
            for c in frame.get('queue') or ():
                key=queue_event(c,casters)
                if key is None:
                    continue
                is_play=key[-1]
                if key in self.commands:
                    continue
                if int(c['side']) == self.side:
                    mine = next((o for o in self.own if not o['seen'] and not o.get('queued') and
                                 ((is_play and o['rec']['kind']=='play' and o['card']==int(c['card'])) or
                                  (not is_play and o['rec']['kind']=='ability' and o['rec']['cgid']==int(c['a'])))), None)
                    self.commands[key] = mine or {}
                    if mine is not None:
                        mine['queued'] = True
                        mine['seen'] = not is_play
                        if is_play and getattr(self,'diagnostics',False):
                            expected = (mine['rec']['x']//1000, mine['rec']['y']//1000)
                            actual = (int(c['a'])//1000, int(c['b'])//1000)
                            if expected != actual:
                                self.messages.append(f"Card {mine['card']} intended tile {expected}, queue reported {actual}")
                        mine['rec']['D'] = int(c['t']) + 20
                        own_d.append([mine['rec']['source_index'], mine['rec']['D']])
                        if not is_play:
                            self.outcomes.append((mine['rec']['D'] + 1, dict(mine['rec'], status='accepted')))
                    continue
                rec = command(c, self.counter[int(c['side'])])
                self.counter[int(c['side'])] += 1
                # An already-advanced elixir ledger cannot accept a retroactive spend.
                # Keep tap time intact and account for a late report at the last observed tick.
                rec['D'] = max(rec['D'], self.last_tick)
                self.commands[key] = rec
                if not is_play:
                    when,name = self.caster_names.get((rec['owner'],rec['cgid']),(-1000,None))
                    if tick-when <= 35 and name and not name.startswith('unknown-'):
                        rec['caster_name'] = name
                opp.append(rec)
                if not is_play and getattr(self,'diagnostics',False):
                    self.messages.append(f"Opponent ability at tick {rec['tap']} from unit {rec['cgid']}")
                self.outcomes.append((rec['D'] + 1, dict(rec, status='accepted')))
            for o in self.own:
                rec = o['rec']
                if o['seen'] or rec['kind'] != 'ability':
                    continue
                current = next((a for a in me.get('abilities') or ()
                                if rec['cgid'] in [int(u) for u in a.get('units') or ()]), None)
                if current is not None and int(current.get('cooldown_ms') or 0) > o['cooldown']:
                    o['seen'] = True
                    self.outcomes.append((rec['D']+1, dict(rec,status='accepted')))
                elif tick-rec['tap'] >= 35:
                    o['seen'] = True
                    self.outcomes.append((tick, dict(rec,status='rejected')))
                    if getattr(self,'diagnostics',False):
                        self.messages.append(f"Ability at tick {rec['tap']} unconfirmed after 35 ticks")
            # A queue entry acknowledges the request, not the deployment.
            hand = raw['players'][self.side]['hand']
            complete = len(set(hand)) == 4 and all(0 <= i < 8 for i in hand)
            for o in self.own:
                if o['seen']:
                    continue
                rec = o['rec']
                if rec['kind'] == 'play':
                    left = complete and rec['deck_index'] not in hand
                    if left or tick - rec['tap'] >= CARD_RECEIPT_TICKS:
                        o['seen'] = True
                        # Send the receipt only with the confirming observation.
                        # Preserve the queue time for on-time dispatches.
                        rec['D'] = min(rec['D'], tick - 1) if left else tick - 1
                        own_d.append([rec['source_index'], rec['D']])
                        status = 'accepted' if left else 'rejected'
                        self.outcomes.append((tick,dict(rec,status=status)))
                        if not left and getattr(self,'diagnostics',False):
                            self.messages.append(f"Card {o['card']} unconfirmed after {CARD_RECEIPT_TICKS} ticks")
                        continue
                    if o.get('queued'):
                        if rec['D'] < tick:
                            rec['D'] = tick
                            own_d.append([rec['source_index'], tick])
                        continue
                if rec['D'] < tick + 7:
                    rec['D'] = tick + 7
                    own_d.append([rec['source_index'],rec['D']])
            self.own = [o for o in self.own if not o['seen']]
            due = [rec for at, rec in self.outcomes if at <= tick]
            self.outcomes = [(at, rec) for at, rec in self.outcomes if at > tick]
            answer = self._call(op='tick', t=tick, raw=raw, opp=opp, outcomes=due, tap=True, own_landing=OWN_LANDING, own_d=own_d)
            self.last_tick, self.failures = (tick, 0)
        except Exception as error:
            self.failures += 1
            self.messages.append(f'{self.model_name}: tick {tick} failed ({error})' + ('; five in a row: it stops deciding for this battle' if self.failures >= 5 else ''))
            return []
        for item in sorted(self.unknown - self.told_unknown):
            self.messages.append(f'{self.model_name}: a unit our name table does not know (data id {item[0]}, card {item[1]})')
        self.told_unknown |= self.unknown
        if answer.get('halted') and (not getattr(self, '_told_halt', False)):
            self._told_halt = True
            self.messages.append(f"{self.model_name}: the model's deck self-check stopped it for this battle (an input disagreed)")
        decision, own = (answer.get('decision'), answer.get('own'))
        if not decision or not own:
            return []
        if decision['family'] == 'play':
            deck_index = int(decision['deck_index'])
            card = int(me['deck_card_ids'][deck_index])
            hand = [int(i) for i in me.get('hand_deck_indices') or ()]
            if deck_index not in hand:
                self.outcomes.append((tick+1, dict(own,status='rejected',D=tick)))
                return []
            self.own.append({'rec': own, 'card': card, 'seen': False})
            return [('play_card', hand.index(deck_index), card, [int(decision['x']) // 1000, int(decision['y']) // 1000], 0)]
        unit = int(decision.get('cgid', -1))
        for a in me.get('abilities') or ():
            if unit in [int(u) for u in a.get('units') or ()]:
                cooldown = int(a.get('cooldown_ms') or 0)
                if cooldown > 0 or any(o['rec'].get('cgid') == unit and not o['seen'] for o in self.own):
                    break
                self.own.append({'rec': own, 'card': int(a.get('character_id') or 0), 'seen': False, 'cooldown': cooldown})
                return [('press_ability', int(a['controller_slot']), None, None, 0)]
        self.outcomes.append((tick+1,dict(own,status='rejected')))
        return []
LOAD_WARM_S = 15.0
ANSWER_S = 4.0
LOAD_S = 180.0
START_S = 15.0

class LocalFreeRunner(FreeRunner):
    policy_name = 'Standard Free Version'

    def __init__(self, python, home, weights=None, threads: int=2, lease_secret: str | None=None, enforce: bool=False):
        import queue
        import subprocess
        import sys
        import threading
        global NAMES, _names
        home = Path(home)
        NAMES, _names = (home / 'engine_names.json', None)
        self.model_name, self.what = ('Standard Free Version', 'on this computer')
        self.sample = True
        self.messages: list[str] = []
        self.side = 0
        self.opponent_seen: set[int] = set()
        self.frame, self.plays, self.queue = (None, [], [])
        self.update = None
        self.answers: 'queue.Queue' = queue.Queue()
        more = {}
        if sys.platform == 'win32':
            more['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
        else:
            more['preexec_fn'] = lambda: os.nice(5)
        self.process = subprocess.Popen([str(python), '-I', '-B', str(home / 'console/sf_worker.py')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._errors(home), env={**os.environ, 'SF_ROOT': str(home), 'SF_THREADS': str(max(1, int(threads)))}, **more)
        threading.Thread(target=self._read, args=(self.process, self.answers), daemon=True).start()
        self.lease_missed = None
        self.warm = False
        self._reset()
        if weights is not None:
            self._load(weights, lease_secret, enforce)

    @staticmethod
    def _errors(home):
        import subprocess
        try:
            log = Path(home) / 'console' / 'worker.log'
            if log.exists() and log.stat().st_size > 200000:
                log.write_bytes(log.read_bytes()[-100000:])
            return open(log, 'ab')
        except OSError:
            return subprocess.DEVNULL

    def errors_tail(self, home, size: int=2000) -> str:
        try:
            return (Path(home) / 'console' / 'worker.log').read_bytes()[-size:].decode('utf-8', 'replace')
        except OSError:
            return ''

    @staticmethod
    def _read(process, answers) -> None:
        try:
            for line in iter(process.stdout.readline, b''):
                answers.put(line)
        except Exception:
            pass
        answers.put(None)

    def _answer(self, limit: float) -> dict:
        import queue
        try:
            line = self.answers.get(timeout=limit)
        except queue.Empty:
            self.close()
            raise RuntimeError(f'the model process did not answer in {limit:.1f} s') from None
        if not line:
            raise RuntimeError('the model process has stopped')
        answer = json.loads(line)
        if not answer.get('ok'):
            raise RuntimeError(answer.get('error') or 'the model process refused')
        return answer

    def _send(self, request: dict, tail=None) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            raise RuntimeError('the model process has stopped')
        process.stdin.write((json.dumps(request) + '\n').encode())
        if tail is not None:
            process.stdin.write(tail)
        process.stdin.flush()

    def ready(self) -> None:
        self._send({'op': 'unload'})
        self._answer(LOAD_S)
        self.warm = True

    def _call(self, **request) -> dict:
        self._send(request)
        op = request.get('op')
        opening = op == 'start' or (op == 'tick' and getattr(self, 'opening', False))
        answer = self._answer(max(START_S, ANSWER_S) if opening else ANSWER_S)
        if op == 'start':
            self.opening = True
        elif op == 'tick' and answer.get('asked'):
            self.opening = False
        return answer

    def _load(self, weights: bytes, lease_secret: str | None=None, enforce: bool=False) -> dict:
        request = {'op': 'load_bytes', 'size': len(weights), 'name': 'standard'}
        if lease_secret:
            request.update(lease_secret=lease_secret, enforce=bool(enforce))
        self._send(request, weights)
        info = self._answer(LOAD_WARM_S if self.warm else LOAD_S)
        self.warm = True
        self.update = info.get('generation')
        return info

    def reload(self, weights: bytes, lease_secret: str | None=None, enforce: bool=False) -> None:
        self._reset()
        self.lease_missed = None
        self._load(weights, lease_secret, enforce)

    def lease_nonce(self) -> str:
        return str(self._call(op='lease_nonce')['nonce'])

    def lease(self, nonce: str, ttl: float, mac: str) -> None:
        self._call(op='lease', nonce=nonce, ttl=ttl, mac=mac)

    def end_battle(self) -> None:
        if getattr(self, 'started', False):
            try:
                end = self._call(op='end')
                missed = end.get('lease_missed')
                self.lease_missed = int(missed) if isinstance(missed, (int, float)) else None
                self.messages.append(f"{self.model_name}: battle over; its own checks: {end.get('counts')}" + (f"; FLAGS {end.get('flags')}" if end.get('flags') else ''))
            except Exception as error:
                self.messages.append(f'{self.model_name}: end failed: {error}')
        self.started = False

    def unload(self) -> None:
        self._call(op='unload')

    def close(self) -> None:
        process, self.process = (getattr(self, 'process', None), None)
        if process is not None and process.poll() is None:
            try:
                process.stdin.close()
                process.wait(timeout=2)
            except Exception:
                process.kill()

def local_runner(python, home, weights=None, threads: int=2, lease_secret: str | None=None, enforce: bool=False):
    return LocalFreeRunner(python, home, weights, threads, lease_secret, enforce)
