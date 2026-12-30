from __future__ import annotations
from math import isfinite, isqrt
MILLITILE = 1000
MILLIS_PER_SECOND = 1000

def tile_to_milli(value: float | int) -> int:
    if isinstance(value, bool) or not isfinite(float(value)):
        raise ValueError('tile coordinate must be finite')
    return int(round(float(value) * MILLITILE))

def milli_to_tile(value: int) -> float:
    return int(value) / MILLITILE

def ms_to_ticks(milliseconds: int, ticks_per_second: int=20) -> int:
    if milliseconds < 0 or ticks_per_second <= 0:
        raise ValueError('milliseconds and ticks_per_second must be non-negative/positive')
    return (milliseconds * ticks_per_second + MILLIS_PER_SECOND // 2) // MILLIS_PER_SECOND

def ticks_to_ms(ticks: int, ticks_per_second: int=20) -> int:
    if ticks < 0 or ticks_per_second <= 0:
        raise ValueError('ticks and ticks_per_second must be non-negative/positive')
    return (ticks * MILLIS_PER_SECOND + ticks_per_second // 2) // ticks_per_second

def distance_sq(x0: int, y0: int, x1: int, y1: int) -> int:
    dx = int(x1) - int(x0)
    dy = int(y1) - int(y0)
    return dx * dx + dy * dy

def within_radius(x0: int, y0: int, x1: int, y1: int, radius: int) -> bool:
    if radius < 0:
        raise ValueError('radius must be non-negative')
    return distance_sq(x0, y0, x1, y1) <= int(radius) * int(radius)

def integer_distance(x0: int, y0: int, x1: int, y1: int) -> int:
    return isqrt(distance_sq(x0, y0, x1, y1))
__all__ = ['MILLITILE', 'distance_sq', 'integer_distance', 'milli_to_tile', 'ms_to_ticks', 'ticks_to_ms', 'tile_to_milli', 'within_radius']
