from __future__ import annotations
from native_core.mumu_live_actions import ScreenLayout
_original = ScreenLayout.deployment_point

def deployment_point(self, canonical_position: int, side: int=0) -> tuple[int, int]:
    if type(canonical_position) is not int or not 0 <= canonical_position < 576:
        raise ValueError('placement must be a cell in the 18x32 grid')
    if type(side) is not int or side not in (0, 1):
        raise ValueError('side must be 0 or 1')
    row, column = divmod(canonical_position, 18)
    x_fraction = 1 - (column + 0.5) / 18
    return (round(self.arena_left + x_fraction * (self.arena_right - self.arena_left)), round(self.arena_bottom - (row + 0.5) / 32 * (self.arena_bottom - self.arena_top)))
ScreenLayout.deployment_point = deployment_point
REF_W, REF_H = (1440, 2560)
BAR_TOP_REF = 2068
VIEW_W_REF = 1329.2
_upstream_from_size = ScreenLayout.from_size.__func__

def bar_point(width: int, height: int, x: float, y: float) -> tuple[int, int]:
    b = min(width / REF_W, height / REF_H)
    return (round((width - REF_W * b) / 2 + x * b), round(height - (REF_H - y) * b))

def from_size(cls, width: int, height: int) -> 'ScreenLayout':
    if width <= 0 or height <= 0:
        raise ValueError('invalid Android display size')
    ref = _upstream_from_size(cls, REF_W, REF_H)
    b = min(width / REF_W, height / REF_H)
    bx, by = ((width - REF_W * b) / 2, height - REF_H * b)
    bar_top = height - (REF_H - BAR_TOP_REF) * b
    s = min(width / VIEW_W_REF, bar_top / BAR_TOP_REF)
    rx, ry = ((ref.arena_left + ref.arena_right) / 2, (ref.arena_top + ref.arena_bottom) / 2)
    cx, cy = (width / 2, bar_top * ry / BAR_TOP_REF)
    top, bottom = MEASURED_ROWS.get((width, height), (cy + (ref.arena_top - ry) * s, cy + (ref.arena_bottom - ry) * s))
    return cls(width, height, cx - REF_W / 2 * s, REF_W * s, cx + (ref.arena_left - rx) * s, cx + (ref.arena_right - rx) * s, top, bottom, ref.hand_y * b + by, tuple((x * b + bx for x in ref.hand_x)))
MEASURED_ROWS = {(900, 2000): (208.6, 1452.5)}
ScreenLayout.from_size = classmethod(from_size)
