from __future__ import annotations
import json
import re
import threading
import time
import urllib.request
from urllib.parse import urlsplit
HOSTS = ('discord.com', 'discordapp.com', 'ptb.discord.com', 'canary.discord.com')
DOWN_AFTER = 60
STUCK_AFTER = 45
REPEAT = 15 * 60
AUTO_STUCK = 180
AUTO_OFF = 60
GAME_GONE = 60

def valid(url: str) -> bool:
    try:
        u = urlsplit(url.strip())
    except ValueError:
        return False
    return u.scheme == 'https' and u.hostname in HOSTS and bool(re.fullmatch('/api/webhooks/\\d+/[\\w-]+/?', u.path))

class Alerts:

    def __init__(self, url: str=''):
        self.url = url if valid(url or '') else ''
        self.sent: dict[str, float] = {}
        self.since: dict[str, float] = {}
        self.down_told = False
        self.last_result = ''

    def post(self, text: str, wait: bool=False) -> None:
        if not self.url:
            return
        body = json.dumps({'username': 'Clash AI', 'content': text[:1900]}).encode()

        def send():
            try:
                req = urllib.request.Request(self.url, data=body, headers={'Content-Type': 'application/json', 'User-Agent': 'ClashAI'})
                try:
                    import trust_roots
                    ctx = trust_roots.context()
                except Exception:
                    ctx = None
                urllib.request.urlopen(req, timeout=10, context=ctx).read()
                self.last_result = 'sent'
            except Exception as error:
                self.last_result = f'not sent ({type(error).__name__})'
        worker = threading.Thread(target=send, daemon=True, name='alert')
        worker.start()
        if wait:
            worker.join(12)

    def once(self, kind: str, text: str, now: float) -> None:
        if now - self.sent.get(kind, 0.0) >= REPEAT:
            self.sent[kind] = now
            self.post(text)

    def held(self, key: str, on: bool, now: float) -> float:
        if not on:
            self.since.pop(key, None)
            return 0.0
        return now - self.since.setdefault(key, now)

    def check(self, server_down: bool, devices: list, ended: list, now: float | None=None, auto_mode: str='off', running: bool=True) -> None:
        if not self.url:
            return
        now = time.time() if now is None else now
        if self.held('server', server_down, now) >= DOWN_AFTER and (not self.down_told):
            self.down_told = True
            self.once('server', "⚠️ **Clash AI can't reach its server.** Play again starts no new battle until it is back (you get a message then).", now)
        if not server_down and self.down_told:
            self.down_told = False
            self.sent.pop('server', None)
            self.post("✅ **Clash AI's server is back.** Play again goes on by itself.")
        for d in devices:
            name = d.get('name') or 'device'
            errors = [w.get('text', '') if isinstance(w, dict) else str(w) for w in d.get('warnings') or []]
            stuck = d.get('mode') == 'play' and bool(d.get('in_battle')) and bool(errors)
            if self.held(f'stuck:{name}', stuck, now) >= STUCK_AFTER:
                self.once(f'stuck:{name}', f"⚠️ **{name}: the bot is in a battle but cannot play** ({'; '.join(errors)[:200]}). Take over in the game if you can.", now)
        for d in devices:
            self.play_again(d, auto_mode, running, now)
        for name in ended:
            self.once(f'ended:{name}', f'⚠️ **{name}: the console stopped by itself.** Press Start consoles in Clash AI to start it again.', now)

    def play_again(self, d: dict, auto_mode: str, running: bool, now: float) -> None:
        name = d.get('name') or 'device'
        ap = d.get('autoplay') or {}
        on = auto_mode != 'off' and running and (d.get('mode') == 'play')
        codes = {str(w.get('code')) for w in d.get('warnings') or [] if isinstance(w, dict) and w.get('code')}
        reachable = d.get('reachable', True)
        finished = bool(ap.get('finished'))
        off = on and reachable and (ap.get('mode', 'off') == 'off') and (not finished)
        if self.held(f'apoff:{name}', off, now) >= AUTO_OFF:
            what = str(ap.get('state') or '')[:80]
            self.once(f'apoff:{name}', f'⚠️ **{name}: Play again stopped by itself**' + (f' ({what})' if what else '') + '. Open Clash AI and choose Play again again, or start the next battle yourself.', now)
        if on and finished and (self.held(f'apdone:{name}', True, now) == 0.0):
            self.once(f'apdone:{name}', f"✅ **{name}: Play again finished** ({str(ap.get('state') or '')[:80]}).", now)
        elif not finished:
            self.held(f'apdone:{name}', False, now)
        stuck = on and reachable and (int(ap.get('stuck_s') or 0) >= AUTO_STUCK)
        if stuck:
            self.once(f'apstuck:{name}', f"⚠️ **{name}: Play again is stuck** for {int(ap.get('stuck_s')) // 60} min ({str(ap.get('state') or '')[:80]}). Check the game: a pop-up or menu may need a tap.", now)
        game_gone = on and '203' in codes
        if self.held(f'game:{name}', game_gone, now) >= GAME_GONE:
            self.once(f'game:{name}', f'⚠️ **{name}: Clash Royale is not running** (closed or crashed). Open the game again; Play again goes on by itself.', now)
        device_gone = on and ('201' in codes or not reachable)
        if self.held(f'device:{name}', device_gone, now) >= GAME_GONE:
            self.once(f'device:{name}', f'⚠️ **{name}: the MuMu device is off or not answering.** Start it in MuMu, then press Start consoles in Clash AI if it does not come back.', now)
