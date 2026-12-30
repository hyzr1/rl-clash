"""A replay-trained placement adjustment for tower-targeted Goblin Barrels."""

import json
from pathlib import Path


BARREL_KEYS = frozenset({"goblin-barrel", "goblin-barrel-ev1"})
TOWER_X = (3, 14)
TOWER_Y = 25
OFFSETS = tuple((x, y) for y in range(-3, 4) for x in range(-3, 4))
OFFSET_INDEX = {offset: index for index, offset in enumerate(OFFSETS)}


def locate(cell):
    y, x = divmod(cell, 18)
    lane = int(x >= 9)
    dx = (x - TOWER_X[lane]) * (1 if lane == 0 else -1)
    return lane, OFFSET_INDEX.get((dx, y - TOWER_Y))


def placement_cell(lane, offset):
    dx, dy = OFFSETS[offset]
    x = TOWER_X[lane] + dx * (1 if lane == 0 else -1)
    return (TOWER_Y + dy) * 18 + x


def relative_cell(x, y, side):
    if side == 1:
        x, y = 18000 - x, 32000 - y
    if 0 <= x < 18000 and 0 <= y < 32000:
        return 18 * (y // 1000) + x // 1000
    return None


def context_keys(tick, previous, lane, evolved_deck):
    phase = 0 if tick < 2400 else 1 if tick < 4800 else 2
    prefix = f"{int(evolved_deck)}:{phase}"
    if previous is None:
        return prefix, f"{prefix}:first"
    prev_lane, prev_offset = previous
    return prefix, f"{prefix}:{int(lane == prev_lane)}:{prev_offset}"


class BarrelPlacement:
    def __init__(self, path):
        with Path(path).open(encoding="utf-8") as source:
            data = json.load(source)
        if data["schema"] != "barrel-placement-v1":
            raise ValueError("Unsupported Goblin Barrel placement model")
        self.adjustments = data["adjustments"]

    def choose(self, base_cell, logits, tick, previous, evolved_deck, tower_hp, legal_min):
        lane, offset = locate(base_cell)
        if offset is None or tower_hp[4 + lane] <= 0:
            return base_cell
        _, key = context_keys(tick, previous, lane, evolved_deck)
        adjustment = self.adjustments.get(key)
        if adjustment is None:
            return base_cell

        best = base_cell
        best_score = float(logits[base_cell]) + adjustment[offset]
        for index, bias in enumerate(adjustment):
            candidate = placement_cell(lane, index)
            score = float(logits[candidate])
            if score > legal_min and score + bias > best_score:
                best, best_score = candidate, score + bias
        return best
