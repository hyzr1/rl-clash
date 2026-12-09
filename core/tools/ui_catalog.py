from __future__ import annotations
import json
import os
import subprocess
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ui_nav as U
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'build', 'ui_catalog')
PRIVATE = ('social', 'inbox')
TABS = (('shop', 'icon_menu_shop'), ('collection', 'icon_menu_cards'), ('social', 'icon_menu_team'), ('tournaments', 'icon_menu_tornament'), ('battle', 'icon_menu_battle'))
MENU = 'button_list_menu/button_bg#3'
MENU_ENTRIES = tuple((a for a in sys.argv[3:])) or ('Settings', 'Tournaments', 'TV Royale', 'Training Camp')

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)

def snapshot(serial: str, screen: str) -> dict:
    els = U.elements(serial)
    p = U.popups(serial)
    private = any((k in screen for k in PRIVATE))
    in_button = lambda e: any(('button' in q.lower() for q in e['path']))
    rows = [{'label': e['label'], 'kind': 'text' if e['text'] else 'name', 'x': e['x'], 'y': e['y'], 'path': '/'.join(e['path'][-4:]), 'in_button': in_button(e)} for e in els if not (private and e['text'])]
    snap = {'screen': screen, 'serial': serial, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'state': p.get('state'), 'popups': [x.get('name') for x in p.get('popups', [])], 'layers': p.get('layers'), 'elements': rows}
    os.makedirs(OUT, exist_ok=True)
    json.dump(snap, open(os.path.join(OUT, f'{screen}.json'), 'w'), indent=1)
    if not private:
        subprocess.run(f"'{U.ADB}' -s {serial} exec-out screencap -p > '{os.path.join(OUT, screen + '.png')}'", shell=True)
    labels = sorted({r['label'] for r in rows if r['in_button'] and r['kind'] == 'text'})
    log(f"  {screen}: {len(rows)} elements, pop-ups {snap['popups']}, button labels {labels[:15]}")
    return snap

def clear_home(serial: str) -> bool:
    p = U.popups(serial)
    return p.get('state') == 3 and (not p.get('popups'))
MENU_LABELS = ('Battle Log', 'Leaderboards', 'Settings', 'Get Help')

def home_clear(serial: str) -> tuple[bool, dict]:
    w = U.where(serial)
    return (bool(w.get('clear_home')), {'state': w.get('state'), 'popups': [{'name': n} for n in w.get('popups', [])], 'layers': w.get('layers')})

def _old_home_clear(serial: str) -> tuple[bool, dict]:
    p = U.popups(serial)
    if p.get('state') != 3 or p.get('popups'):
        return (False, p)
    els = U.elements(serial)
    labels = {e['label'] for e in els}
    return (not any((m in labels for m in MENU_LABELS)) and battle_tab(serial, els), p)

def battle_tab(serial: str, els: list[dict]) -> bool:
    h = U.screen_size(serial)[1]
    return any((e['text'] in ('Battle', 'Restart') and 'button_timeline' in e['path'] and (e['y'] < 0.9 * h) for e in els))

def popup_key(p: dict) -> tuple:
    return (tuple((x.get('name') for x in p.get('popups', []))), (p.get('layers') or [0] * 6)[5])

def wait_change(serial: str, before: tuple, limit: float=4.0) -> bool:
    return bool(U.wait_for(lambda: popup_key(U.popups(serial)) != before, limit, 0.05))

def back_to_clear(serial: str, tries: int=8) -> None:
    clear = lambda: (lambda w: w.get('clear_home') or w.get('state') != 3)(U.where(serial))
    stuck, back_to_clear._last = (0, None)
    for _ in range(tries):
        w = U.where(serial)
        if stuck >= 2:
            stuck = 0
            if 'GameApp' not in U.foreground(serial):
                log('  an Android screen over the game (support chat?): Back')
                U.back(serial)
                U.wait_for(lambda: 'GameApp' in U.foreground(serial), 3.0, 0.2)
                continue
            retry = [d for d in U.native_dialog(serial) if d['text'].strip().upper() == 'RETRY LOGIN']
            if retry:
                log('  Connection lost: RETRY LOGIN')
                U.tap_xy(serial, retry[0]['x'], retry[0]['y'])
                U.wait_for(lambda: U.popups(serial).get('state') == 3, 30.0, 0.5)
                continue
        sig = (tuple(w.get('popups') or []), w.get('menu_open'), w.get('home_top_bar'), w.get('battle_tab'))
        stuck = stuck + 1 if sig == getattr(back_to_clear, '_last', None) else 0
        back_to_clear._last = sig
        if w.get('state') != 3:
            return
        if w.get('clear_home'):
            time.sleep(0.1)
            if U.where(serial).get('clear_home'):
                return
            continue
        els = U.elements(serial)
        if not w.get('popups') and any((e['text'] == 'Cancel' and any(('button' in q.lower() for q in e['path'])) for e in els)) and any((e['text'] == 'Tip' for e in els)):
            log('  matchmaking (its Cancel and a Tip show): left alone')
            return
        before = popup_key(U.popups(serial))
        if w.get('popups') == ['CONFIRM_POPUP']:
            c = [e for e in els if e['text'] == 'Cancel' and 'popup_confirm' in e['path']]
            if c and (U.popups(serial).get('popups') or [{}])[0].get('name') == 'CONFIRM_POPUP':
                log('  the exit question is open: Cancel')
                U.tap(serial, 'popup_confirm/Cancel')
                wait_change(serial, before, 3.0)
            else:
                U.wait_for(lambda: popup_key(U.popups(serial)) != before, 1.5)
            continue
        if w.get('menu_open') and (not w.get('popups')):
            m = U.find(serial, MENU, els)
            if m:
                U.tap(serial, MENU)
                U.wait_for(lambda: not U.where(serial).get('menu_open'), 3.0)
                continue
        if w.get('popups') or w.get('menu_open'):
            U.back(serial)
            wait_change(serial, before)
            if w.get('menu_open') and (not w.get('popups')):
                U.wait_for(lambda: not U.where(serial).get('menu_open'), 3.0)
            continue
        icon = [e for e in els if e['name'] == 'icon_menu_battle']
        h = U.screen_size(serial)[1]
        ok = [e for e in els if e['text'] == 'OK' and e['y'] > 0.9 * h and any(('button' in q for q in e['path']))]
        if not icon and ok and (not w.get('popups')):
            log('  deck-edit mode: OK')
            U.tap_xy(serial, ok[0]['x'], ok[0]['y'])
            U.wait_for(lambda: any((e['name'] == 'icon_menu_battle' for e in U.elements(serial))), 2.0, 0.05)
            continue
        if icon:
            log('  not a clear Battle tab: the Battle icon')
            U.tap(serial, 'icon_menu_battle@bottom')
        U.wait_for(clear, 3.0, 0.1)

def tabs(serial: str) -> None:
    snapshot(serial, 'home_battle')
    for screen, icon in TABS:
        e = U.tap(serial, icon)
        log(f"tab {screen}: tapped {icon} at {((e['x'], e['y']) if e else None)}")
        time.sleep(2.5)
        snapshot(serial, f'tab_{screen}')
    b = U.find(serial, 'Battle')
    log('back on the Battle tab:', b and (b['x'], b['y']))

def menu(serial: str) -> None:
    for entry in MENU_ENTRIES:
        back_to_clear(serial)
        if not home_clear(serial)[0]:
            log('not a clear home screen; stopping')
            return
        m = U.tap(serial, MENU)
        time.sleep(1.5)
        if entry == MENU_ENTRIES[0]:
            snapshot(serial, 'menu')
        e = U.tap(serial, entry)
        log(f"menu -> {entry}: {((e['x'], e['y']) if e else 'not found')}")
        time.sleep(2.5)
        snap = snapshot(serial, 'menu_' + entry.lower().replace(' ', '_'))
        if snap['state'] == 4:
            log(f'{entry} started a battle (state 4): stopping here')
            return
        back_to_clear(serial)
        time.sleep(1.0)
if __name__ == '__main__':
    serial, what = (sys.argv[1], sys.argv[2])
    U.install(serial)
    end = time.time() + 1200
    while not clear_home(serial) or not U.find(serial, 'icon_menu_battle'):
        if time.time() > end:
            raise SystemExit('no clear home screen with the Battle button in 20 min')
        time.sleep(0.5)
    log(serial, 'at a clear home screen')
    (tabs if what == 'tabs' else menu)(serial)
