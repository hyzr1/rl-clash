"""Append live results and summarize matchup records from either launcher."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

HISTORY = Path(__file__).resolve().parents[1] / "match-history.jsonl"
FORMS = {0: "base", 1: "evolution", 2: "hero"}


class MatchHistory:
    def __init__(self, side, model, launcher, names, path=HISTORY):
        self.side, self.model, self.launcher = side, model, launcher
        self.names, self.path = names, path
        self.match_id = uuid4().hex
        self.decks = [{}, {}]
        self.full = [False, False]
        self.tick = None
        self.saved = False

    def observe(self, frame):
        if not frame.get("coherent") or self.saved:
            return
        self.tick = frame["game_tick"]
        for player in frame.get("players", ()):
            side = player.get("side")
            if side not in (0, 1):
                continue
            cards = player.get("deck_card_ids") or []
            flags = player.get("deck_form_flags") or []
            self.full[side] |= len(cards) == 8 and len(set(cards)) == 8 and all(c > 0 for c in cards)
            for i, card in enumerate(cards):
                if card > 0:
                    self._card(side, card, flags[i] if i < len(flags) else None)
        for command in frame.get("queue") or ():
            side, card = command.get("side"), command.get("card")
            if side == 1 - self.side and isinstance(card, int) and card > 0 and command.get("kind", 1) == 1:
                self._card(side, card, (command.get("pd") or 0) & 3 or None)

    def _card(self, side, gid, flag):
        deck = self.decks[side]
        form = FORMS.get(flag)
        if gid not in deck or form in ("evolution", "hero"):
            deck[gid] = form

    def finish(self, result, reason):
        if self.saved:
            return
        self.saved = True
        def deck(side):
            return [{"id": gid, "name": self.names.get(str(gid), str(gid)), "form": form}
                    for gid, form in self.decks[side].items()]
        record = {
            "match_id": self.match_id, "recorded_at": datetime.now(timezone.utc).isoformat(),
            "launcher": self.launcher, "model": self.model, "result": result, "reason": reason,
            "last_tick": self.tick, "our_deck": deck(self.side), "opponent_deck": deck(1-self.side),
            "opponent_deck_complete": self.full[1-self.side] or len(self.decks[1-self.side]) == 8,
        }
        try:
            with self.path.open("ab", buffering=0) as stream:
                stream.write((json.dumps(record, ensure_ascii=True) + "\n").encode("utf-8"))
        except OSError as error:
            print(f"Could not write match history: {error}")


def summarize(path):
    groups = defaultdict(Counter)
    overall = Counter()
    models = defaultdict(Counter)
    cards = defaultdict(Counter)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            result = record["result"]
            overall[result] += 1
            models[record['model']][result] += 1
            deck = record["opponent_deck"]
            for card in deck:
                form = card['form']
                name = card['name'] + (f" [{form}]" if form in ('evolution', 'hero') else '')
                cards[record['model'], name][result] += 1
            if record["opponent_deck_complete"]:
                key = ", ".join(sorted(card["name"] + (
                    f" [{card['form']}]" if card["form"] in ("evolution", "hero") else "")
                    for card in deck))
                groups[record["model"], key][result] += 1

    def score(counts):
        wins, losses = counts["win"], counts["loss"]
        rate = f"{wins / (wins + losses):.1%}" if wins + losses else "n/a"
        return f"{wins}W / {losses}L / {counts['unknown']} unknown | {rate} win rate"

    print("Overall", score(overall))
    for model, counts in sorted(models.items()):
        print(f"{model} | {score(counts)}")
    print("Complete opponent decks")
    for (model, deck), counts in sorted(groups.items(), key=lambda pair: -sum(pair[1].values())):
        print(f"{model} | {score(counts)} | {deck}")


    print("Observed opponent cards (matches may count under multiple cards)")
    for (model, card), counts in sorted(cards.items(), key=lambda pair: -sum(pair[1].values())):
        print(f"{model} | {score(counts)} | {card}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", nargs="?", type=Path, default=HISTORY)
    args = parser.parse_args()
    summarize(args.history)


class LiveHistory:
    """Keep optional result tracking independent of the launcher's play state."""

    def __init__(self, model, names_path):
        self.model = model
        self.match = self.tracker = self.epoch = None
        self.disabled = False
        try:
            self.names = json.loads(names_path.read_text(encoding="utf-8"))["names"]
        except (OSError, ValueError, KeyError):
            self.names = {}

    def observe(self, frame, health):
        if self.disabled or not frame.get("coherent"):
            return
        try:
            epoch = health["epoch"]
            if epoch != self.epoch:
                self.finish()
                if not health["can_control"]:
                    return
                from play_again import ResultTracker
                side = health["local_side"]
                self.match = MatchHistory(side, self.model, "Hyper", self.names)
                self.tracker = ResultTracker(side, frame["game_tick"])
                self.epoch = epoch
            self.match.observe(frame)
            outcome = self.tracker.update(frame)
            if outcome is not None:
                won, reason = outcome
                self.match.finish("win" if won is True else "loss" if won is False else "unknown", reason)
        except Exception as error:
            self.disabled = True
            print(f"Match history paused: {error}", flush=True)

    def finish(self):
        if self.match is not None:
            self.match.finish("unknown", "battle ended without a confirmed result")
        self.match = self.tracker = self.epoch = None

class BackgroundHistory:
    """Receive live observations without blocking the play loop."""

    def __init__(self, model, names_path):
        from queue import Queue
        from threading import Thread

        self.queue = Queue(maxsize=256)
        self.history = LiveHistory(model, names_path)
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def observe(self, frame, health):
        from queue import Full

        try:
            self.queue.put_nowait((frame, health))
        except Full:
            pass

    def close(self):
        self.queue.put(None, timeout=2)
        self.thread.join(timeout=2)

    def _run(self):
        while True:
            item = self.queue.get()
            if item is None:
                self.history.finish()
                return
            frame, health = item
            if frame.get("battle_active"):
                self.history.observe(frame, health)
            else:
                self.history.finish()
