from __future__ import annotations

def minimum_play_cost(card_identity, displayed_cost):
    if displayed_cost is None:
        return None
    key = ''.join((c for c in str(card_identity or '').casefold() if c.isalnum()))
    if key in ('spiritempress', 'mergemaiden'):
        return min(displayed_cost, 3)
    return displayed_cost
