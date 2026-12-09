from __future__ import annotations
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
MODES = ('off', 'games', 'wins', 'nonstop')

class AutoPlay:

    def __init__(self, serial: str, note, stop_allowed=lambda: '', report=None):
        self.serial = serial
        self.note = note
        self.report = report
        self.reported: list[str] = []
        self.state_since = time.time()
        self.seen_state = ''
        self.stop_allowed = stop_allowed
        self.mode, self.target = ('off', 0)
        self.gem_restart = False
        self.gems_spent = 0
        self.gem_limit = 0
        self.games = self.wins = 0
        self.state = 'off'
        self.failures = 0
        self.thread = None
        self.lock = threading.Lock()
        self.battle_tap = 0.0
        self.battle_seen = False
        self.blocking, self.block_since, self.backs = (None, 0.0, 0)
        self.read_failures = 0
        self.ok_taps = 0
        self.paging, self.page_taps = (None, 0)
        self.seen_buttons = ''
        self.home_taps: list = []
        self.bubble_taps = 0
        self.battle_try = None
        self.battle_misses = 0
        self.trail, self.on_since = ([], time.time())
        self.no_effect = 0
        self.search_since = 0.0

    def set(self, mode: str, target: int=0, gem_restart: bool=False, gem_limit: int=0, gem_spent: int=0) -> str:
        if mode not in MODES:
            return f'unknown mode {mode}'
        with self.lock:
            self.mode, self.target = (mode, max(0, int(target)))
            limit, start = (max(0, int(gem_limit or 0)), max(0, int(gem_spent or 0)))
            self.gems_spent = start if gem_restart and (not self.gem_restart) else max(self.gems_spent, start)
            self.gem_restart, self.gem_limit = (bool(gem_restart), limit)
            self.games = self.wins = 0
            self.failures = 0
            self.battle_seen = False
            self.state = 'off' if mode == 'off' else 'waiting for the battle to end'
            self.reported = []
            self.read_failures = self.ok_taps = self.page_taps = 0
            self.paging, self.seen_buttons = (None, '')
            self.home_taps, self.bubble_taps, self.battle_try, self.battle_misses = ([], 0, None, 0)
            self.trail, self.on_since = ([], time.time())
            self.no_effect, self.search_since = (0, 0.0)
            self.seen_state, self.state_since = ('', time.time())
        if mode != 'off':
            self._tell('turned on', f'mode {mode} target {target}')
        if mode != 'off' and (self.thread is None or not self.thread.is_alive()):
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        return 'ok'

    def status(self) -> dict:
        return {'mode': self.mode, 'target': self.target, 'games': self.games, 'wins': self.wins, 'state': self.state}

    def on_result(self, won: bool | None) -> None:
        if self.mode == 'off':
            return
        with self.lock:
            self.wins += 1 if won else 0
            self._finish_if_done()

    def _finish_if_done(self) -> None:
        if self.done():
            self.note(f'auto play-again finished: {self.games} games, {self.wins} wins')
            self.mode, self.state = ('off', f'finished: {self.games} games, {self.wins} wins')

    def done(self) -> bool:
        return self.mode == 'games' and self.games >= self.target or (self.mode == 'wins' and self.wins >= self.target)

    def _loop(self) -> None:
        import ui_catalog as C
        import ui_nav as U
        U._TAPPERS[self.serial] = None
        import mac_profile
        U.ADB = str(mac_profile.ADB)
        try:
            U.install(self.serial)
        except Exception as error:
            self._stop(f'auto play-again cannot read the game: {error}', traceback.format_exc())
            return
        while self.mode != 'off':
            try:
                pause = self._step(U, C)
                self.read_failures = 0
                self._trace(f'state: {self.state}')
                self._stuck(U)
                time.sleep(pause)
            except (Exception, SystemExit) as error:
                self.read_failures += 1
                self.state = f'reading the game failed ({type(error).__name__}); retrying'
                self._tell(f'reading failed: {type(error).__name__}: {str(error)[:80]}', traceback.format_exc())
                if self.read_failures >= 3:
                    self._diagnose(U, error)
                time.sleep(min(3.0 * 2 ** (self.read_failures - 1), 30.0))

    def _diagnose(self, U, error) -> None:
        import subprocess
        try:
            out = subprocess.run([U.ADB, '-s', self.serial, 'shell', 'echo ok; pidof com.supercell.clashroyale'], capture_output=True, text=True, timeout=8, creationflags=134217728 if sys.platform == 'win32' else 0).stdout.split()
        except (OSError, subprocess.SubprocessError):
            out = []
        if not out or out[0] != 'ok':
            why, do = ('the emulator does not answer', 'check that it is open; restart it if this stays')
        elif len(out) < 2:
            why, do = ('Clash Royale is not open on the emulator', 'open the game')
        else:
            why, do = ('the game does not answer the reader', 'restart Clash Royale if this stays')
        self.state = f'cannot read the game: {why} ({do}); trying again'
        self._tell(f'reading failed 3 times in a row: {why}', f'{type(error).__name__}: {str(error)[:300]}')

    def _covered(self, U) -> str:
        try:
            front = U.foreground(self.serial)
        except (Exception, SystemExit):
            return ''
        return '' if not front or 'supercell' in front or 'GameApp' in front else front
    MAINTENANCE_ASK_S, WORD_OLD_S, FULL_ASK_S = (30.0, 60.0, 15.0)

    def _server_says(self, key: str, ask_s: float) -> bool:
        try:
            import model_server as MS
            on = bool((MS.HELLO.subscription or {}).get(key))
        except Exception:
            return False
        try:
            asked = getattr(self, 'maintenance_asked', 0.0)
            last = max(asked, float(MS.HELLO.ok_at or 0.0))
            if MS.HELLO.ok_at and time.time() - last > (ask_s if on else self.WORD_OLD_S):
                self.maintenance_asked = time.time()
                MS.HELLO.check_now()
                on = bool((MS.HELLO.subscription or {}).get(key))
        except Exception:
            pass
        return on

    def _maintenance(self) -> bool:
        return self._server_says('maintenance', self.MAINTENANCE_ASK_S)

    def _full(self) -> bool:
        return self._server_says('full', self.FULL_ASK_S)
    POPUP_TAPS = {44: ('a reward', 1.2), 182: ('a Lucky Drop', 0.45)}
    POPUP_GRACE_S, POPUP_TRIES = (3.0, 5)
    PAGED = {185: 'rewards'}
    PAGE_TAPS = 14
    SAFE_LABELS = ('OK', 'Close', 'Claim', 'Claim All', 'Collect', 'Continue', 'Next', 'Got it!', 'Okay', 'Tap to continue', 'Done')
    UNSAFE_NAMES = ('CONFIRM', 'PURCHASE', 'SHOP', 'BUY', 'GEMS', 'OFFER', 'TRADE', 'UPGRADE', 'EXIT', 'DELETE', 'INVENTORY', 'STORAGE')
    BATTLE_RETAP_S = 20.0
    MATCHMAKING_WAIT_S = 45.0
    BUBBLE_TAPS = 2
    BATTLE_MISSES = 3
    CLEAR_LOOKS = 2
    HOME_TAPS_TOLD, HOME_TOLD_AFTER_S = (8, 150.0)

    @staticmethod
    def _in_button(e: dict) -> bool:
        return any(('button' in q.lower() for q in e['path']))

    def _step(self, U, C):
        clear_before, self.clear_looks = (getattr(self, 'clear_looks', 0), 0)
        p = U.popups(self.serial)
        state, popups = (p.get('state'), p.get('popups') or [])
        self._trace(f"game state {state}, pop-ups {[q.get('name') or q.get('type') for q in popups]}, layers {p.get('layers')}")
        if state == 4:
            shown = U.elements(self.serial)
            ok = [e for e in shown if e['text'].strip() == 'OK' and self._in_button(e)]
            self._trace(f'{len(shown)} elements; buttons ' + self._buttons(shown))
            if len(ok) == 1:
                if self.battle_seen:
                    self.battle_seen = False
                    with self.lock:
                        self.games += 1
                        self._finish_if_done()
                if self.ok_taps >= 3:
                    front = self._covered(U)
                    if front:
                        self.state = 'Clash Royale is not in front on the emulator (another screen covers it): open the game'
                        return 3.0
                self.ok_taps += 1
                self.state = 'battle over: leaving the results screen'
                U.tap_xy(self.serial, ok[0]['x'], ok[0]['y'])
                self._trace(f"tapped OK at {ok[0]['x']},{ok[0]['y']}", again=True)
                return 3.0
            self.battle_seen = True
            self.ok_taps = 0
            self.home_taps, self.bubble_taps, self.battle_try, self.battle_misses = ([], 0, None, 0)
            self.no_effect, self.search_since = (0, 0.0)
            if self._reconnect(U):
                return 2.0
            self.state = 'battle under way'
            return 1.0
        self.ok_taps = 0
        if state != 3:
            if not self.state.startswith(('waiting for the home screen', 'cannot read the game')):
                self.home_wait_since = time.time()
            if time.time() - getattr(self, 'home_wait_since', time.time()) > 30 and state is None:
                self._diagnose(U, RuntimeError('the game shows no screen (no state read for 30 s)'))
                return 5.0
            self.state = 'waiting for the home screen'
            return 1.0
        if self.battle_try and popups and (time.time() - self.battle_try['at'] < 15):
            self._battle_missed(U, 'the pop-up ' + ', '.join((str(q.get('name') or q.get('type')) for q in popups)))
        if popups:
            return self._popup(U, popups)
        self.blocking, self.backs = (None, 0)
        els = U.elements(self.serial)
        texts: dict[str, list] = {}
        for e in els:
            if e['text'].strip():
                texts.setdefault(e['text'].strip(), []).append(e)
        if any((self._in_button(e) for word in U.CANCEL_WORDS for e in texts.get(word, []))):
            self.state = 'matchmaking'
            self.battle_try, self.battle_misses = (None, 0)
            self.no_effect = 0
            self.search_since = self.search_since or time.time()
            return 1.0
        self.search_since = 0.0
        bubble = texts.get('Collect now!', [])
        if bubble and self.bubble_taps < self.BUBBLE_TAPS:
            self.bubble_taps += 1
            self.state = 'collecting a reward'
            self._tap(U, 'Collect now!', bubble[0]['x'], bubble[0]['y'])
            return 2.0
        if self.done():
            return 1.0
        why = self.stop_allowed()
        if why:
            self.state = f'no new battle: {why}'
            return 5.0
        if self._maintenance():
            self.state = 'waiting: Clash AI maintenance'
            return 10.0
        if self._full():
            self.state = 'waiting: Clash AI server is full right now'
            return 5.0
        w = U.where(self.serial)
        self._trace(f'home: {len(els)} elements, screen {U.screen_size(self.serial)}; ' + json.dumps({k: w.get(k) for k in ('clear_home', 'menu_open', 'home_top_bar', 'battle_tab', 'popups')}, default=str) + '; buttons ' + self._buttons(els))
        if not w.get('clear_home'):
            if self.battle_try and time.time() - self.battle_try['at'] < self.MATCHMAKING_WAIT_S:
                self.state = 'starting the battle (matchmaking)'
                return 1.0
            if self.battle_try:
                self._battle_missed(U, 'another screen (not the Battle tab)')
            self.state = 'going back to the Battle tab'
            C.back_to_clear(self.serial)
            return 0.5
        sw, h = U.screen_size(self.serial)
        restart = self._restart_button(U, els, sw, h, False)
        if restart:
            if self.gem_restart:
                wait = self._gem_restart(U, els, sw, h)
                if wait is None and (not self.state.startswith('Restart not pressed')):
                    self.state = 'Restart not pressed: more than one Restart button shows'
                return 10.0 if wait is None else wait
            price = self._price(els, restart[0], sw, h) if len(restart) == 1 else None
            self.state = f"challenge over: Restart costs {(price if price else 'some')} gems; not pressed"
            self._tell('challenge over: Restart costs gems, the option is off', f'price {price}; gems {self._gems(els)}; buttons: {self._buttons(els)}')
            return 10.0
        battle = [e for e in U.battle_buttons(els, sw, h, tap=True) if self._in_button(e)]
        if len(battle) == 1 and time.time() - self.battle_tap > self._retap_after():
            if time.time() - self.battle_tap < 120 and self._covered(U):
                self.state = 'Clash Royale is not in front on the emulator (another screen covers it): open the game'
                return 3.0
            if self.battle_misses >= self.BATTLE_MISSES:
                self.state = 'Play again cannot press Battle here (it opens something else): press Battle yourself'
                return 3.0
            fresh = U.elements(self.serial)
            now = [e for e in U.battle_buttons(fresh, sw, h, tap=True) if self._in_button(e)]
            if len(now) != 1 or abs(now[0]['x'] - battle[0]['x']) > 6 or abs(now[0]['y'] - battle[0]['y']) > 6:
                self.state = 'the home screen is still moving'
                return 0.3
            cost = U.cost_near(fresh, now[0], sw, h) or U.money_near(fresh, now[0]['x'], now[0]['y'])
            self.clear_looks = clear_before + 1
            if self.clear_looks < self.CLEAR_LOOKS and (not self.battle_try):
                self.state = 'home is clear: pressing Battle'
                return 1.0
            if cost:
                self.state = 'not pressed: the Battle button shows a price here (gems or gold)'
                self._tell('the Battle button costs something: not tapped', f"button: {now[0]['text']!r} at {now[0]['x']},{now[0]['y']}; cost seen: {cost.get('text')!r} ({cost.get('name')!r} at {cost.get('x')},{cost.get('y')})\nbuttons: {self._buttons(fresh)}\naround the button: {self._around(fresh, now[0], sw, h)}")
                bare = not str(cost.get('text') or '').strip() and (not cost.get('path'))
                return 3.0 if bare else 15.0
            if self.battle_try and time.time() - self.battle_try['at'] < 600:
                self.no_effect += 1
                self._trace(f"the Battle tap {round(time.time() - self.battle_try['at'])} s ago changed nothing ({self.no_effect} in a row)", again=True)
                if self.no_effect == self.NO_EFFECT_TOLD:
                    self._tell('Battle pressed and nothing started', f'{self.no_effect} taps without effect; buttons: {self._buttons(fresh)}\naround the button: {self._around(fresh, now[0], sw, h)}')
            self.state = 'queued the next game (Battle)' if self.no_effect < self.NO_EFFECT_TOLD else f'Battle pressed {self.no_effect} times and no battle started; trying once a minute'
            self._tap(U, 'Battle', now[0]['x'], now[0]['y'])
            self.battle_tap = time.time()
            self.battle_try = {'at': self.battle_tap, 'x': now[0]['x'], 'y': now[0]['y'], 'path': '/'.join(now[0]['path'][-4:]), 'buttons': self._buttons(els), 'screen': U.screen_size(self.serial)}
            self._trace(f"tapped Battle at {battle[0]['x']},{battle[0]['y']}", again=True)
            return 3.0
        if not self.state.startswith(('queued the next game', 'Battle pressed')):
            self.state = 'waiting at home'
        return 1.0
    NO_EFFECT_TOLD = 3

    def _retap_after(self) -> float:
        return self.BATTLE_RETAP_S if self.no_effect < self.NO_EFFECT_TOLD else 60.0

    @staticmethod
    def _around(els: list, b: dict, w: int, h: int) -> str:
        near = [e for e in els if abs(e['x'] - b['x']) < 0.25 * w and abs(e['y'] - b['y']) < 0.08 * h]
        return '; '.join((f"{(e.get('text') or '').strip()[:16]!r} {e.get('name')}@{e['x']},{e['y']} <{'/'.join(e['path'][-3:])}>" for e in near[:24]))[:1500]
    RETRY_WORDS = ('RETRY LOGIN', 'RETRY')
    RETRY_LOOK_S = 10.0

    def _reconnect(self, U) -> bool:
        stall = getattr(sys.modules.get('__main__'), 'mid_battle_stall', None)
        try:
            stalled = bool(stall and stall())
        except Exception:
            stalled = False
        if not stalled:
            self.retry_done = False
            return False
        now = time.time()
        if getattr(self, 'retry_done', False) or now - getattr(self, 'retry_look', 0.0) < self.RETRY_LOOK_S:
            return False
        self.retry_look = now
        self.state = 'the game froze (connection to Supercell): looking for its Retry'
        try:
            shown = U.native_dialog(self.serial)
        except Exception:
            return False
        retry = [d for d in shown if d['text'].strip().upper() in self.RETRY_WORDS]
        if len(retry) != 1:
            return False
        self.retry_done = True
        self.state = 'the game lost its connection: pressed its Retry'
        U.tap_xy(self.serial, retry[0]['x'], retry[0]['y'])
        self._tell('connection lost mid-battle: pressed Retry', f"dialog: {[d['text'] for d in shown][:8]}")
        return True

    def _tap(self, U, what: str, x, y) -> None:
        U.tap_xy(self.serial, x, y)
        self.home_taps.append((time.time(), what, x, y))
        del self.home_taps[:-40]
        first = self.home_taps[0][0]
        if len(self.home_taps) >= self.HOME_TAPS_TOLD and time.time() - first >= self.HOME_TOLD_AFTER_S:
            taps = ' | '.join((f'{round(t - first)} s {w}@{px},{py}' for t, w, px, py in self.home_taps[-24:]))
            self._tell('taps at home and no battle', f'{len(self.home_taps)} taps in {round(time.time() - first)} s: {taps}')

    def _battle_missed(self, U, what: str) -> None:
        t, self.battle_try = (self.battle_try, None)
        self.battle_misses = self.battle_misses + 1 if what == getattr(self, 'miss_what', None) else 1
        self.miss_what = what
        self._trace(f'after the Battle tap: {what} (miss {self.battle_misses})', again=True)
        if self.battle_misses < 2:
            return
        try:
            size = U.screen_size(self.serial)
        except (Exception, SystemExit):
            size = '?'
        self._tell('the Battle tap opened something else', f"""opened: {what}\ntapped {t['x']},{t['y']} (the text "Battle" in {t['path']}); screen {t['screen']}, now {size}\nbuttons before the tap: {t['buttons']}\nmisses in a row: {self.battle_misses}""")

    def _popup(self, U, popups: list) -> float:
        names = [str(p.get('name') or p.get('type') or '') for p in popups]
        key = tuple(names)
        unsafe = any((any((u in n.upper() for u in self.UNSAFE_NAMES)) for n in names))
        for p in reversed(popups) if not unsafe else ():
            if p.get('type') in self.POPUP_TAPS:
                what, wait = self.POPUP_TAPS[p['type']]
                w, h = U.screen_size(self.serial)
                self.state = f'opening {what}'
                self._tap(U, f'middle ({what})', w // 2, h // 2)
                return wait
        if popups[-1].get('type') in self.PAGED and (not unsafe):
            if key != self.paging:
                self.paging, self.page_taps = (key, 0)
            spot = self._free_spot(U) if self.page_taps < self.PAGE_TAPS else None
            if spot:
                self.page_taps += 1
                self.state = f"going through {self.PAGED[popups[-1]['type']]} ({self.page_taps})"
                self._tap(U, 'page', *spot)
                return 1.0
        else:
            self.paging = None
        if key != self.blocking:
            self.blocking, self.block_since, self.backs = (key, time.time(), 0)
            self.state = f"a pop-up is open: {', '.join(names)}"
            return 0.5
        if time.time() - self.block_since < self.POPUP_GRACE_S or self.backs >= self.POPUP_TRIES:
            if self.backs >= self.POPUP_TRIES:
                self.state = f"a pop-up stays open: {', '.join(names)} (left alone)"
            return 0.5
        self.backs += 1
        self.block_since = time.time()
        if self.backs > 2 and self._safe_press(U, names):
            return 1.0
        self.state = f"closing {', '.join(names)} (Back {self.backs}/{self.POPUP_TRIES})"
        U.back(self.serial)
        return 1.0
    GEM_RESTART_MAX = 100

    @staticmethod
    def _gems(els: list) -> int:
        import re
        for e in els:
            if e['text'].strip() and 'gem_clip' in e['path']:
                digits = re.sub('[^0-9]', '', e['text'])
                return int(digits) if digits else -1
        return -1

    def _restart_button(self, U, els: list, w: int, h: int, anywhere: bool) -> list:
        words = set(U.RESTART_WORDS)
        return [e for e in els if e['text'].strip() and U._word(e) & words and self._in_button(e) and (anywhere or ('button_timeline' in e['path'] and 0.7 * h < e['y'] < 0.9 * h and (abs(e['x'] - w / 2) < 0.12 * w)))]

    @staticmethod
    def _price(els: list, b: dict, w: int, h: int):
        import re
        found = [int(re.sub('[^0-9]', '', e['text'])) for e in els if e is not b and e['text'].strip() and re.fullmatch('\\d[\\d\\s.,]*', e['text'].strip()) and (abs(e['x'] - b['x']) < 0.2 * w) and (abs(e['y'] - b['y']) < 0.06 * h) and re.sub('[^0-9]', '', e['text'])]
        return max(found) if found else None

    def _gem_restart(self, U, els: list, w: int, h: int, anywhere: bool=False):
        found = self._restart_button(U, els, w, h, anywhere)
        if len(found) != 1:
            return None
        b = found[0]
        if U.money_near(els, b['x'], b['y']):
            self.state = 'Restart not pressed: a real-money price is next to it'
            return None
        price = self._price(els, b, w, h)
        if price is None or price > self.GEM_RESTART_MAX:
            self.state = f'Restart not pressed: it costs {price} gems (Play again pays {self.GEM_RESTART_MAX} at most)' if price else 'Restart not pressed: its price could not be read'
            self._tell('gem restart: price', f"button {b['text']!r} at {b['x']},{b['y']}; price {price}; buttons: {self._buttons(els)}")
            return None if anywhere else 5.0
        if self.gem_limit and self.gems_spent + price > self.gem_limit:
            self.state = f'Restart not pressed: your gem total is used ({self.gems_spent} of {self.gem_limit} gems spent). Raise the total to go on'
            return None if anywhere else 10.0
        gems = self._gems(els)
        if gems < price:
            self.state = f"Grand Challenge: Restart needs {price} gems, {('your gems could not be read' if gems < 0 else f'you have {gems}')}: not pressed"
            return None if anywhere else 10.0
        if time.time() - self.battle_tap <= self.BATTLE_RETAP_S:
            return 1.0
        fresh = U.elements(self.serial)
        again = self._restart_button(U, fresh, w, h, anywhere)
        if len(again) != 1 or abs(again[0]['x'] - b['x']) > 6 or abs(again[0]['y'] - b['y']) > 6:
            self.state = 'the screen is still moving'
            return 0.3
        self._tap(U, f'Restart ({price} gems)', b['x'], b['y'])
        self.battle_tap = time.time()
        self.gems_spent += price
        self.state = f'Grand Challenge restarted ({price} gems; {self.gems_spent} spent' + (f' of your total of {self.gem_limit})' if self.gem_limit else ', no total set)')
        if self.report:
            try:
                self.report('play again: gem restart', f"{price} gems; {self.gems_spent} spent since set; {gems} before; button {b['text']!r}")
            except Exception:
                pass
        return 3.0

    def _free_spot(self, U):
        els = U.elements(self.serial)
        w, h = U.screen_size(self.serial)
        buttons = [e for e in els if self._in_button(e) or 'button' in str(e.get('name') or '').lower()]
        for fx, fy in ((0.5, 0.5), (0.5, 0.42), (0.5, 0.6), (0.3, 0.5), (0.7, 0.5)):
            x, y = (round(w * fx), round(h * fy))
            if any((abs(b['x'] - x) < 0.18 * w and abs(b['y'] - y) < 0.07 * h for b in buttons)) or U.money_near(els, x, y):
                continue
            return (x, y)
        self.seen_buttons = self._buttons(els)
        return None

    def _safe_press(self, U, names: list) -> bool:
        if any((any((u in n.upper() for u in self.UNSAFE_NAMES)) for n in names)) or any((not n for n in names)):
            return False
        els = U.elements(self.serial)
        self.seen_buttons = self._buttons(els)
        buttons = [e for e in els if e['text'].strip() and self._in_button(e)]
        gems = [e for e in els if any((k in (e.get('name') or '').lower() for k in ('gem', 'diamond')))]
        for label in self.SAFE_LABELS:
            hit = [b for b in buttons if b['text'].strip().lower() == label.lower()]
            if len(hit) != 1:
                continue
            b = hit[0]
            if U.money_near(els, b['x'], b['y']) or any((abs(g['x'] - b['x']) < 250 and abs(g['y'] - b['y']) < 150 for g in gems)):
                continue
            self.state = f"closing {', '.join(names)} ({b['text']})"
            self._tap(U, b['text'].strip()[:14], b['x'], b['y'])
            return True
        return False

    def _trace(self, what: str, again: bool=False) -> None:
        if not again and any((w == what for _, w in self.trail[-3:])):
            return
        self.trail.append((round(time.time() - self.on_since), what[:400]))
        del self.trail[:-80]

    def _buttons(self, els: list) -> str:
        return ', '.join((f"{e['text'].strip()[:14]}@{e['x']},{e['y']}" for e in els if e['text'].strip() and self._in_button(e)))[:260]

    def _failed(self, why: str) -> float:
        self.failures += 1
        if self.failures >= 3:
            self._stop(f'auto play-again stopped: {why} (3 tries)')
            return 1.0
        self.state = f'{why}; trying again'
        return 5.0

    def _stop(self, why: str, detail: str='') -> None:
        self.note(why)
        self.mode, self.state = ('off', why)
        self._tell(why, detail)

    def _tell(self, kind: str, detail: str='') -> None:
        if self.report is None or kind in self.reported or len(self.reported) >= 12:
            return
        self.reported.append(kind)
        if self.trail and kind != 'turned on':
            room = max(600, 3600 - len(detail))
            lines = [f'{t} {w}' for t, w in self.trail[-45:]]
            while lines and sum((len(x) + 3 for x in lines)) > room:
                lines.pop(0)
            detail = f'{detail}\ntrail (seconds since on): ' + ' | '.join(lines)
        try:
            self.report(f'play again: {kind}', f'state: {self.state}\nmode {self.mode} target {self.target} games {self.games} wins {self.wins} failures {self.failures}\n{detail}'[-4000:])
        except Exception:
            pass
    WAITS = ('no new battle', 'waiting: Clash AI', 'challenge over', 'not pressed', 'Grand Challenge: Restart needs', 'Restart not pressed')

    def line(self) -> str:
        s, mode = (str(self.state or ''), self.mode)
        if s.startswith('finished'):
            return 'Play again ' + s
        if mode == 'off':
            return s if s.startswith(('auto play-again', 'cannot')) else ''
        if s == 'battle under way':
            return 'in a battle; the next one starts by itself'
        if s == 'matchmaking' or s.startswith('starting the battle'):
            wait = int(time.time() - self.search_since) if self.search_since else 0
            return 'searching for an opponent' + (f' ({wait // 60} min; the game decides how long)' if wait >= 120 else '')
        if s.startswith('challenge over'):
            return s[0].upper() + s[1:] + '. Under "When a challenge ends" choose "Restart it with my gems" to let Play again pay, or choose another mode in the game: Play again goes on by itself.'
        if s.startswith('not pressed'):
            return 'The Battle button shows a price here, so Play again did not press it. Press it yourself or choose another mode: Play again goes on by itself.'
        if s.startswith(('Grand Challenge: Restart needs', 'Restart not pressed', 'Grand Challenge restarted')):
            return s
        if s.startswith('Battle pressed'):
            return s + '. Press Battle once yourself if it stays like this; it was reported to us.'
        if s == 'no new battle: Clash AI maintenance break':
            return 'paused for the maintenance break; it goes on by itself afterwards'
        if s.startswith('no new battle: '):
            return 'waiting: ' + s[len('no new battle: '):]
        if s.startswith('waiting: Clash AI server is full'):
            return 'our server is full right now; the next battle starts by itself when a place is free'
        if s.startswith('waiting: Clash AI'):
            return 'waiting for the Clash AI maintenance to end'
        if s.startswith(('Clash Royale is not in front', 'Play again cannot press', 'cannot read the game')):
            return s
        if s.startswith('a pop-up stays open'):
            return 'a window in the game stays open: close it and Play again goes on (reported to us)'
        if s.startswith('reading the game failed'):
            return 'reading the game again...'
        return 'starting the next battle'

    def _stuck(self, U) -> None:
        if self.state != self.seen_state:
            self.seen_state, self.state_since = (self.state, time.time())
            return
        limit = 120
        if self.state == 'matchmaking':
            limit = max(limit, 300)
        if time.time() - self.state_since < limit or self.state in ('battle under way',) or self.state.startswith(self.WAITS):
            return
        label = 'stuck 2 min' if limit == 120 else f'stuck {limit} s'
        if f'{label}: {self.state[:60]}' in self.reported or len(self.reported) >= 12:
            return
        try:
            shown = json.dumps(U.popups(self.serial))[:600]
        except (Exception, SystemExit) as error:
            shown = f'popups failed: {type(error).__name__}: {error}'
        try:
            w = U.where(self.serial)
            shown += '\nwhere: ' + json.dumps({k: w.get(k) for k in ('state', 'clear_home', 'menu_open', 'battle_tab', 'full_screen', 'popups')}, default=str)[:600]
        except (Exception, SystemExit) as error:
            shown += f'\nwhere failed: {type(error).__name__}: {error}'
        try:
            shown += f"\nbuttons: {self._buttons(U.elements(self.serial)) or '-'}; screen {U.screen_size(self.serial)}"
        except (Exception, SystemExit) as error:
            shown += f'\nbuttons failed: {type(error).__name__}: {error}'
        if self.seen_buttons:
            shown += f"\nthe pop-up's buttons when no safe one was found: {self.seen_buttons}"
        front = self._covered(U)
        shown += f"\nin front: {('another Android screen (' + front[-60:] + ')' if front else 'the game (or not known)')}"
        shown += f'\nOK taps {self.ok_taps}, page taps {self.page_taps}, reads failed in a row {self.read_failures}'
        self._tell(f'{label}: {self.state[:60]}', shown)
