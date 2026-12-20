"""One extra paired practice slot per draw, no duplicates inside a stratum."""
import math, statistics

def sample(pool, decks, win_rate, rng):
    typical = statistics.median([pool[i]["uses"] for i in decks if pool[i].get("uses")] or [1])
    usage = {i:math.sqrt(max(1,float(pool[i].get('uses') or typical))) for i in decks}
    rates = {i:min(1,max(0,win_rate(i))) for i in decks}
    def draw(n, weight):
        remaining=list(decks)
        for _ in range(n):
            i=rng.choices(remaining,weights=[weight(j) for j in remaining])[0]
            remaining.remove(i)
            yield i
    return [*draw(12,usage.get),
            *draw(12,lambda i:.02+(1-rates[i])**2),
            *draw(8,lambda i:.02+(4*rates[i]*(1-rates[i]))**2)]

