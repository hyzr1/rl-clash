from __future__ import annotations
from dataclasses import dataclass
from .fixed import MILLITILE

@dataclass(frozen=True)
class PathStep:
    x_milli: int
    y_milli: int
    blocked: bool = False
    reason: str | None = None

def move_lane(*, x_milli: int, y_milli: int, target_x_milli: int, direction: int, speed_milli: int, arena_width_milli: int=18 * MILLITILE, arena_height_milli: int=32 * MILLITILE) -> PathStep:
    speed = max(0, int(speed_milli))
    dx = max(-speed, min(speed, int(target_x_milli) - int(x_milli)))
    remaining = max(0, speed - abs(dx))
    dy = int(direction) * remaining
    return PathStep(max(0, min(arena_width_milli, int(x_milli) + dx)), max(0, min(arena_height_milli, int(y_milli) + dy)))

def body_overlap(x0: int, y0: int, r0: int, x1: int, y1: int, r1: int) -> bool:
    dx = int(x1) - int(x0)
    dy = int(y1) - int(y0)
    radius = max(0, int(r0)) + max(0, int(r1))
    return dx * dx + dy * dy < radius * radius

def separate_body(x0: int, y0: int, r0: int, x1: int, y1: int, r1: int) -> tuple[int, int, int, int]:
    dx = int(x1) - int(x0)
    dy = int(y1) - int(y0)
    needed = max(0, int(r0) + int(r1) - abs(dx if abs(dx) >= abs(dy) else dy))
    if abs(dx) >= abs(dy):
        sign = 1 if dx >= 0 else -1
        return (x0 - sign * (needed // 2), y0, x1 + sign * (needed - needed // 2), y1)
    sign = 1 if dy >= 0 else -1
    return (x0, y0 - sign * (needed // 2), x1, y1 + sign * (needed - needed // 2))
__all__ = ['PathStep', 'body_overlap', 'move_lane', 'separate_body']
