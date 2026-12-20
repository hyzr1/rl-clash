"""MuMu 2 Competitive Multideck admission. Keep the normal clock guard."""
import hashlib
import subprocess
import time

MODE = 72000513


def account_key(player):
    value = player.get("account")
    if not isinstance(value, list) or len(value) != 2 or not all(type(x) is int for x in value):
        return None
    return hashlib.sha256(f"{value[0]}:{value[1]}".encode()).hexdigest()


def player_hud(serial):
    import ui_nav as ui
    p = ui.popups(serial)
    if p.get("state") != 4 or p.get("popups"):
        return False
    elements = ui.elements(serial)
    h = ui.screen_size(serial)[1]
    paths = [e["path"] for e in elements if e["y"] > .8*h and e["text"].strip()]
    labels = [e["text"].strip() for e in elements if e["y"] > .8*h]
    controls = (any("TID_NEXT_CARD" in path for path in paths)
                and any("elixirAmount" in path for path in paths)
                and sum("card_item_elixir_ingame" in path for path in paths) >= 4)
    english = ("Next:" in labels and "Max: 10" in labels
               and sum(label.isdecimal() for label in labels) >= 6)
    return ((controls or english)
            and not any(any("spectat" in part.lower() or "replay" in part.lower()
                            for part in e["path"]) for e in elements))


class CrownBattle:
    def __init__(self, key, hud):
        self.key, self.hud = key, hud
        self.reset()

    def reset(self):
        self.identity = self.message = None
        self.ready = False
        self.retry = 0
        self.tick = -1

    def wait(self, message):
        if self.message != message:
            print("Crown battle:", message, flush=True)
            self.message = message
        return None

    def prepare(self, frame):
        if frame.get("game_mode") != MODE or not frame.get("battle_active"):
            self.reset()
            return frame
        players = frame.get("players") or []
        if type(frame.get("game_tick")) is not int or not frame.get("coherent") or len(players) != 2 or {p.get("side") for p in players} != {0, 1}:
            return self.wait("waiting for both players")
        matches = [p for p in players if self.key and account_key(p) == self.key]
        if len(matches) != 1:
            self.reset()
            return self.wait("unverified MuMu 2 account, staying read-only")
        me = matches[0]
        chain = frame.get("chain") or {}
        identity = (frame.get("seed"), chain.get("battle"), chain.get("player_state"),
                    me["side"], me.get("deck_block"), tuple(me.get("deck_card_ids") or []))
        if identity != self.identity or frame.get("game_tick", -1) < self.tick:
            self.reset()
            self.identity = identity
        self.tick = frame.get("game_tick", -1)
        if not self.ready:
            if time.monotonic() < self.retry:
                return None
            self.retry = time.monotonic() + 1
            try:
                self.ready = self.hud()
            except (KeyError, TypeError, OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                self.ready = False
            if not self.ready:
                return self.wait("waiting for playable hand after deck selection")
            print("Crown battle: verified MuMu 2 hand, side", me["side"], flush=True)
            return None  # discard the frame that waited on the UI probe
        # The multideck reader can expose both hands. Pass only local hand
        # information to the normal guard and policy, keeping public abilities.
        return dict(frame, players=[p if p is me else {
            "side": p["side"], "abilities": p.get("abilities", []),
            "hand_deck_indices": [-1]*4, "next_deck_index": -1,
            "cycle_deck_indices": [], "deck_card_ids": [], "elixir_raw": 0,
        } for p in players])

