"""Rotate UC practice using results against a fixed champion."""
import json
from collections import defaultdict

START = 19456
MIN_GAMES = 96
MAX_GAMES = 256


def score(values):
    return (sum(values) + 4) / (len(values) + 8)


def target(baseline):
    # Interpolate from a 12-point gain at 20% to a 5-point gain at 70%.
    gain = min(.15, max(.025, .148 - .14 * baseline))
    return min(1.0, baseline + gain)


def practice_order(folder, state, champion, ranks, count, rng):
    if not state:
        history = defaultdict(list)
        for line in (folder / "progress.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["old"] == champion and row["fault"] == "none":
                history[row["opponent_rank"]].append((row["reward"] + 1) / 2)
        state.update(
            baseline={str(rank): score(history[rank][-256:]) for rank in ranks},
            order=[], values=[], decisions=[], cycle=0, pending=[], cursor=0,
        )
    by_rank = {rank: index + 1 for index, rank in enumerate(ranks)}
    if not state["order"]:
        state["order"] = sorted(ranks, key=lambda rank: state["baseline"][str(rank)])
    rank = state["order"][0]
    baseline = state["baseline"][str(rank)]
    goal = target(baseline)
    values = state["values"]
    if len(values) >= MIN_GAMES and (score(values) >= goal or len(values) >= MAX_GAMES):
        state["decisions"].append(dict(
            rank=rank, baseline=baseline, target=goal, games=len(values),
            score=score(values), reached=score(values) >= goal,
        ))
        state["order"].pop(0)
        state["values"]=[]
        if not state["order"]:
            state["cycle"] += 1
            state["pending"].append(dict(cycle=state["cycle"], matchups=state["decisions"]))
            state["order"] = [item["rank"] for item in sorted(
                state["decisions"], key=lambda item: item["score"] - item["target"])]
            state["decisions"]=[]
        rank = state["order"][0]
    # Half focused, half round-robin coverage. Each entry is a two-seat pair.
    focus = count // 2
    cursor = state["cursor"]
    broad = [ranks[(cursor + offset) % len(ranks)] for offset in range(count - focus)]
    state["cursor"] = (cursor + len(broad)) % len(ranks)
    order = [by_rank[rank]] * focus + [by_rank[item] for item in broad]
    rng.shuffle(order)
    return rank, order
