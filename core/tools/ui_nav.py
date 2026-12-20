from __future__ import annotations
import gzip
import json
import os
import subprocess
import sys
import time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADB_CANDIDATES = ('/Applications/MuMuPlayer Pro.app/Contents/MacOS/MuMu Android Device.app/Contents/MacOS/tools/adb', '/Applications/MuMuPlayer.app/Contents/MacOS/MuMuEmulator.app/Contents/MacOS/tools/adb')
ADB = next((a for a in ADB_CANDIDATES if os.path.isfile(a)), 'adb')
SCALE_FILE = os.path.join(HERE, 'build', 'ui_scale.json')

def sh(serial: str, cmd: str, timeout: float=30) -> str:
    return subprocess.run([ADB, '-s', serial, 'shell', cmd], capture_output=True, text=True, timeout=timeout).stdout
try:
    import device_tools as DT
except ImportError:
    DT = None

def _served() -> bool:
    return DT is not None and DT.active()

def install(serial: str) -> None:
    if _served():
        return
    tools = os.path.join(HERE, 'build', 'winport', 'x86_64') if sys.platform == 'win32' else os.path.join(HERE, 'build')
    for tool in ('ui_dump', 'popup_probe', 'mastery_dump'):
        local = os.path.join(tools, tool)
        if os.path.exists(local):
            subprocess.run([ADB, '-s', serial, 'push', local, f'/data/local/tmp/{tool}'], capture_output=True)
    sh(serial, 'chmod 755 /data/local/tmp/ui_dump /data/local/tmp/popup_probe /data/local/tmp/mastery_dump 2>/dev/null')

def popups(serial: str) -> dict:
    if _served():
        out = DT.run(ADB, serial, 'popup_probe', '$(pidof com.supercell.clashroyale) 1', timeout=30).decode('utf-8', 'replace').strip()
    else:
        out = sh(serial, '/data/local/tmp/popup_probe $(pidof com.supercell.clashroyale) 1').strip()
    return json.loads(out.splitlines()[-1]) if out else {}
_SIZE: dict[str, tuple[int, int]] = {}

def screen_size(serial: str) -> tuple[int, int]:
    if serial not in _SIZE:
        out = sh(serial, 'wm size')
        w, h = out.strip().split()[-1].split('x')
        _SIZE[serial] = (int(w), int(h))
    return _SIZE[serial]
_TAPPERS: dict = {}

def _real_panel(adb, serial) -> tuple[str, int | None, int | None]:
    import re as _re
    out = subprocess.run([str(adb), '-s', serial, 'shell', 'getevent -pl'], capture_output=True, text=True, timeout=10).stdout
    for block in _re.split('\\nadd device \\d+: ', '\n' + out):
        path = block.split('\n', 1)[0].strip()
        if '"clashai-touch"' in block:
            continue
        x = _re.search('ABS_MT_POSITION_X\\s*:.*?max (\\d+)', block)
        y = _re.search('ABS_MT_POSITION_Y\\s*:.*?max (\\d+)', block)
        if path.startswith('/dev/input/') and x and y:
            return (path, int(x.group(1)), int(y.group(1)))
    return ('/dev/input/event1', None, None)

def _tapper(serial: str):
    if serial not in _TAPPERS:
        try:
            sys.path.insert(0, os.path.join(HERE, 'mac012'))
            import tapper as _T
            _T.touch_device = _real_panel
            _TAPPERS[serial] = _T.Tapper(ADB, serial, *screen_size(serial))
        except Exception as e:
            print(f'fast_tap unavailable on {serial} ({e}): using input tap', file=sys.stderr)
            _TAPPERS[serial] = None
    t = _TAPPERS[serial]
    if t is not None and (not t.alive()):
        _TAPPERS.pop(serial)
        return _tapper(serial)
    return t

def tap_xy(serial: str, x: float, y: float) -> None:
    t = _tapper(serial)
    if t is None:
        subprocess.run([ADB, '-s', serial, 'shell', 'input', 'tap', str(round(x)), str(round(y))])
        return
    at = t.tap((x, y))
    time.sleep(max(0.0, at - time.time()) + 0.04)

def swipe(serial: str, x0: float, y0: float, x1: float, y1: float, ms: int=600) -> None:
    t = _tapper(serial)
    if t is None:
        subprocess.run([ADB, '-s', serial, 'shell', 'input', 'swipe', *map(str, map(round, (x0, y0, x1, y1))), str(ms)])
        return
    steps = max(5, ms // 16)
    sx, sy = t.scale
    at = t._send(f'drag {round(x0 * sx)} {round(y0 * sy)} {round(x1 * sx)} {round(y1 * sy)} {steps} {ms // steps}\n', ms)
    time.sleep(max(0.0, at - time.time()) + ms / 1000.0 + 0.05)

def back(serial: str) -> None:
    subprocess.run([ADB, '-s', serial, 'shell', 'input', 'keyevent', '4'])

def foreground(serial: str) -> str:
    out = sh(serial, 'dumpsys activity activities | grep -m1 topResumedActivity')
    return out.split()[-2] if out.strip() else ''

def native_dialog(serial: str) -> list[dict]:
    import re as _re
    sh(serial, 'uiautomator dump /sdcard/clashai_ui.xml >/dev/null 2>&1')
    xml = sh(serial, 'cat /sdcard/clashai_ui.xml')
    out = []
    for text, x0, y0, x1, y1 in _re.findall('text="([^"]+)"[^>]*?bounds="\\[(\\d+),(\\d+)\\]\\[(\\d+),(\\d+)\\]"', xml):
        out.append({'text': text, 'x': (int(x0) + int(x1)) // 2, 'y': (int(y0) + int(y1)) // 2})
    return out

def wait_for(cond, timeout: float=5.0, every: float=0.05):
    end = time.time() + timeout
    while True:
        v = cond()
        if v or time.time() >= end:
            return v
        time.sleep(every)

def tree(serial: str) -> list[dict]:
    cmd = 'FLOATS=1 /data/local/tmp/ui_dump $(pidof com.supercell.clashroyale) 60'
    got, raw = (b'', None)
    for _ in range(2):
        try:
            if _served():
                raw = DT.run(ADB, serial, 'ui_dump', '$(pidof com.supercell.clashroyale) 60', timeout=15, env='FLOATS=1').decode('utf-8', 'replace')
            else:
                got = subprocess.run([ADB, '-s', serial, 'exec-out', cmd + ' | gzip -1'], capture_output=True, timeout=15).stdout
            break
        except subprocess.TimeoutExpired:
            sh(serial, 'pkill -f ui_dump')
    if raw is None and _served():
        raw = ''
    if raw is None:
        try:
            raw = gzip.decompress(got).decode('utf-8', 'replace') if got else ''
        except (OSError, EOFError):
            raw = ''
        if not raw:
            raw = sh(serial, cmd, timeout=60)
    rows = []
    for l in raw.splitlines():
        if l.startswith('{"d"'):
            try:
                rows.append(json.loads(l))
            except ValueError:
                rows.append({'d': json.loads(l[:l.index(',')] + '}')['d'], 'vt': '', 'n': 0, 'str': {}, 'f': None, 'f8': '00', 'box': None})
    out, stack = ([], [])
    for r in rows:
        while stack and stack[-1][0] >= r['d']:
            stack.pop()
        pm, pvis = (stack[-1][1], stack[-1][2]) if stack else ((1, 0, 0, 1, 0, 0), True)
        f = r.get('f') or [0] * 20
        a, b, c, d, tx, ty = f[4:10]
        pa, pb, pc, pd, ptx, pty = pm
        m = (pa * a + pc * b, pb * a + pd * b, pa * c + pc * d, pb * c + pd * d, pa * tx + pc * ty + ptx, pb * tx + pd * ty + pty)
        vis = pvis and int(r.get('f8', '01')[:2], 16) & 1 == 1
        s = r['str']
        box = r.get('box') or [0, 0, 0, 0]
        is_text = r['n'] == 0 and box[2] > box[0] and (box[3] > box[1]) and (box[2] - box[0] < 3000)
        node = {'depth': r['d'], 'instance': s.get('+98*') or s.get('+98$') or '', 'export': s.get('+80', ''), 'text': s.get('+e8') or s.get('+e8i') or '' if is_text else '', 'm': m, 'visible': vis, 'box': r.get('box'), 'n': r.get('n', 0)}
        if node['text'] and s.get('+e8x'):
            try:
                node['utext'] = bytes.fromhex(s['+e8x']).decode('utf-8')
            except ValueError:
                pass
        if node['text'] and node['box']:
            l, t, rr, bb = node['box']
            if rr > l and bb > t and (rr - l < 3000):
                cx, cy = ((l + rr) / 2, (t + bb) / 2)
                node['tx'], node['ty'] = (m[0] * cx + m[2] * cy + m[4], m[1] * cx + m[3] * cy + m[5])
        node['anc'] = [st[1] for st in stack]
        out.append(node)
        stack.append((r['d'], m, vis))
    return out

def scale(serial: str, nodes: list[dict], width: int, height: int | None=None) -> float:
    saved = {}
    try:
        saved = json.load(open(SCALE_FILE))
    except (OSError, ValueError):
        pass
    for n in nodes:
        if n['visible'] and (n['instance'] == 'icon_menu_battle' or n['export'] == 'icon_menu_battle') and (len(n['anc']) >= 4):
            bar = n['anc'][-4]
            if bar[4] < 1 or bar[5] < 1:
                continue
            k = width / 2 / bar[4]
            if height and abs(k * bar[5] - height) > 0.03 * height:
                continue
            if saved.get(serial) != k:
                saved[serial] = k
                os.makedirs(os.path.dirname(SCALE_FILE), exist_ok=True)
                json.dump(saved, open(SCALE_FILE, 'w'))
            return k
    if serial in saved:
        return saved[serial]
    return width / 579.0

def elements(serial: str, nodes: list[dict] | None=None) -> list[dict]:
    w, h = screen_size(serial)
    nodes = nodes if nodes is not None else tree(serial)
    k = scale(serial, nodes, w, h)
    found, path = ([], [])
    for n in nodes:
        path = path[:n['depth']] + [n['instance'] or n['export']]
        if not n['visible']:
            continue
        label = n['text'] or n['instance'] or n['export']
        if not label:
            continue
        x, y = (n['tx'], n['ty']) if 'tx' in n else (n['m'][4], n['m'][5])
        px, py = (round(x * k), round(y * k))
        if 0 <= px < w and 0 <= py < h:
            found.append({'label': label, 'text': n['text'], 'utext': n.get('utext') or n['text'], 'name': n['instance'] or n['export'], 'x': px, 'y': py, 'path': [p for p in path[:-1] if p], 'n': n.get('n', 0)})
    return found

def find(serial: str, label: str, els: list[dict] | None=None) -> dict | None:
    els = els if els is not None else elements(serial)
    label, k = (label.strip(), 1)
    if label.endswith('@bottom') or label.endswith('@top'):
        name, where = label.rsplit('@', 1)
        hit = [e for e in els if e['label'].lower() == name.lower()]
        return (max if where == 'bottom' else min)(hit, key=lambda e: e['y']) if hit else None
    if '#' in label:
        label, k = label.rsplit('#', 1)
        k = int(k)
    if '/' in label:
        parent, name = label.rsplit('/', 1)
        # New lobby exports three renamed backgrounds. Only the rightmost is the menu.
        # Resolve the same control for both home detection and menu dismissal.
        if label == 'button_list_menu/button_bg' and k == 3:
            modern = [e for e in els if e['name'] == 'main_screen_top_button_bg'
                      and list(e['path'][-4:]) == ['profile_strip', 'profile_button',
                                                  'button_list_menu', 'button_timeline']]
            if modern:
                w, h = screen_size(serial)
                right = [e for e in modern if e['x'] > .85 * w and e['y'] < .2 * h]
                if len(right) == 1:
                    return right[0]
                return None
        hit = [e for e in els if name.lower() in (e['name'].lower(), e['text'].strip().lower()) and parent.lower() in (p.lower() for p in e['path'])]
        hit.sort(key=lambda e: (e['x'], e['y']))
        return hit[k - 1] if len(hit) >= k else None
    if k != 1:
        hit = sorted((e for e in els if e['label'].lower() == label.lower()), key=lambda e: (e['x'], e['y']))
        return hit[k - 1] if len(hit) >= k else None
    want = label.lower()
    in_button = lambda e: any(('button' in p.lower() for p in e['path']))
    for key in ('text', 'name'):
        hit = [e for e in els if e[key].strip().lower() == want]
        hit = list({(e['x'], e['y']): e for e in hit}.values())
        if len(hit) == 1:
            return hit[0]
        if hit:
            inb = [e for e in hit if in_button(e)]
            if len(inb) == 1:
                return inb[0]
            raise LookupError(f'{len(hit)} visible elements match {label!r}: pick one with #K or PARENT/NAME: ' + ', '.join((f"({e['x']},{e['y']}) {'/'.join(e['path'][-2:])}" for e in hit[:6])))
    return None
MONEY = __import__('re').compile('(HK\\$|US\\$|NT\\$|CA\\$|A\\$|R\\$|\\$|€|£|¥|₩|₹|RM|Rp)\\s?\\d')
MONEY_RADIUS_PX = 150

def money_near(els: list[dict], x: int, y: int) -> dict | None:
    for e in els:
        if e['text'] and MONEY.search(e['text']) and (abs(e['x'] - x) < MONEY_RADIUS_PX * 1.8) and (abs(e['y'] - y) < MONEY_RADIUS_PX):
            return e
    return None
MENU_LABELS = ('Battle Log', 'Leaderboards', 'TV Royale', 'Get Help')
BATTLE_WORDS = ('Battle', 'Kämpfen', 'Combat', 'Batalla', 'Batalha', 'Batalhar', 'Battaglia', 'Bitwa', 'Savaş', 'Битва', 'Бой', 'Strijd', 'Gevecht', 'Pertempuran', 'Bertarung', '전투', 'バトル', '对战', '對戰', 'Trận đấu', 'معركة')
RESTART_WORDS = ('Restart', 'Neu starten', 'Recommencer', 'Reiniciar', 'Ricomincia', 'Rozpocznij ponownie', 'Yeniden başlat', 'Перезапуск', 'Opnieuw', 'Mulai ulang', '재시작', 'リスタート', '重新开始', '重新開始')
CANCEL_WORDS = ('Cancel', 'Abbrechen', 'Annuler', 'Cancelar', 'Annulla', 'Anuluj', 'İptal', 'Отмена', 'Annuleren', 'Batal', '취소', 'キャンセル', '取消', 'Hủy', 'إلغاء')

def _word(e: dict) -> set:
    return {(e.get('text') or '').strip(), (e.get('utext') or '').strip()}

def cost_near(els: list[dict], b: dict, w: int, h: int) -> dict | None:
    for e in els:
        if e is b or abs(e['x'] - b['x']) > 0.2 * w or abs(e['y'] - b['y']) > 0.05 * h:
            continue
        name = (e.get('name') or '').lower()
        text = (e.get('text') or '').strip()
        if any((k in name for k in ('gem', 'diamond'))) or (MONEY.search(text) if text else None):
            return e
        if 'button_timeline' in e['path'] and __import__('re').fullmatch('\\d[\\d\\s.,]*', text or 'x'):
            return e
    return None

def battle_buttons(els: list[dict], w: int, h: int, tap: bool=False) -> list[dict]:
    near = [e for e in els if e['text'].strip() and 'button_timeline' in e['path'] and (0.7 * h < e['y'] < 0.9 * h) and (abs(e['x'] - w / 2) < 0.12 * w)]
    if tap:
        if any((_word(e) & set(RESTART_WORDS) for e in near)):
            return []
        near = [e for e in near if not _word(e) & set(RESTART_WORDS)]
    named = [e for e in near if _word(e) & set(BATTLE_WORDS)]
    if named or (tap and (not named) and (len(near) != 1)):
        return named
    return near if len(near) == 1 else []

def where(serial: str) -> dict:
    p = popups(serial)
    out = {'state': p.get('state'), 'popups': [x.get('name') for x in p.get('popups', [])], 'layers': p.get('layers')}
    if p.get('state') != 3:
        return out
    els = elements(serial)
    labels = {e['label'] for e in els}
    h = screen_size(serial)[1]
    out['menu_open'] = any((m in labels for m in MENU_LABELS))
    try:
        out['home_top_bar'] = find(serial, 'button_list_menu/button_bg#3', els) is not None
    except LookupError:
        out['home_top_bar'] = False
    out['battle_tab'] = bool(battle_buttons(els, screen_size(serial)[0], h)) or any((_word(e) & set(RESTART_WORDS) and 'button_timeline' in e['path'] and (e['y'] < 0.9 * h) for e in els))
    out['clear_home'] = not out['popups'] and (not out['menu_open']) and out['home_top_bar'] and out['battle_tab']
    return out

def tap(serial: str, label: str, els: list[dict] | None=None) -> dict | None:
    els = els if els is not None else elements(serial)
    e = find(serial, label, els)
    for _ in range(40):
        if e is None:
            return None
        els2 = elements(serial)
        e2 = find(serial, label, els2)
        if e2 is not None and abs(e2['x'] - e['x']) <= 3 and (abs(e2['y'] - e['y']) <= 3):
            e, els = (e2, els2)
            break
        e, els = (e2, els2)
    else:
        return None
    if e:
        price = money_near(els, e['x'], e['y'])
        if price:
            raise PermissionError(f"not tapping {label!r} at ({e['x']},{e['y']}): real-money price {price['text']!r} at ({price['x']},{price['y']})")
        tap_xy(serial, e['x'], e['y'])
    return e
if __name__ == '__main__':
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(2)
    serial, cmd = (sys.argv[1], sys.argv[2])
    install(serial)
    if cmd == 'popups':
        print(json.dumps(popups(serial)))
    elif cmd == 'where':
        print(json.dumps(where(serial)))
    elif cmd == 'list':
        want = sys.argv[3].lower() if len(sys.argv) > 3 else ''
        for e in elements(serial):
            if want in e['label'].lower():
                print(f"{e['label'][:50]:50s} {('(text)' if e['text'] else '(name)'):7s} tap ({e['x']}, {e['y']})")
    elif cmd == 'tap':
        try:
            e = tap(serial, ' '.join(sys.argv[3:]))
            print(f"tapped {e['label']!r} at ({e['x']}, {e['y']})" if e else 'not on screen')
        except (LookupError, PermissionError) as error:
            print(f'not tapped: {error}')
