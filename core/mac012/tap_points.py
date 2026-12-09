from __future__ import annotations
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parent / 'ref-cr-native-sandbox'):
    if str(path) not in sys.path:
        sys.path.append(str(path))
import layout_fix
from native_core.mumu_live_actions import ScreenLayout
SCREEN = (900, 2000)
X_TILES, Y_TILES = (18, 32)
ABILITY_BUTTONS = {'left': (140, 1955), 'right': (1300, 1955)}
LAYOUT = ScreenLayout.from_size(*SCREEN)

def cell(column: int, row: int, side: int) -> int:
    if side == 1:
        column, row = (X_TILES - 1 - column, Y_TILES - 1 - row)
    return row * X_TILES + column

def card_taps(slot: int, column: int, row: int, side: int) -> list[list[int]]:
    return [list(LAYOUT.hand_point(int(slot))), list(LAYOUT.deployment_point(cell(int(column), int(row), side), side))]

def ability_point(side_name: str) -> list[int]:
    x, y = ABILITY_BUTTONS[side_name]
    return list(layout_fix.bar_point(LAYOUT.width, LAYOUT.height, x, y))

def ability_tap(controller: int, controllers: int) -> list[list[int]]:
    return [ability_point('right' if controllers < 2 or int(controller) == 2 else 'left')]

def _nearest(point, candidates):
    return min(candidates, key=lambda c: (c[1][0] - point[0]) ** 2 + (c[1][1] - point[1]) ** 2)[0]
_TILES: dict[int, list] = {}

def read_taps(points: list, side: int, controllers: list[int]) -> tuple | None:
    if len(points) == 2:
        slot = _nearest(points[0], [(s, LAYOUT.hand_point(s)) for s in range(4)])
        if side not in _TILES:
            _TILES[side] = [((c, r), LAYOUT.deployment_point(cell(c, r, side), side)) for c in range(X_TILES) for r in range(Y_TILES)]
        column, row = _nearest(points[1], _TILES[side])
        return ('card', slot, column, row)
    if len(points) == 1 and controllers:
        name = _nearest(points[0], [(n, ability_point(n)) for n in ('left', 'right')])
        if len(controllers) < 2:
            return ('ability', controllers[0])
        return ('ability', sorted(controllers)[0 if name == 'left' else 1])
    return None
