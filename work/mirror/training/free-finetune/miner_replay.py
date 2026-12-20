"""Collect and revisit damaging positions in the Miner simulator."""
from collections import deque

import numpy as np
from aq_search import DefenseSearch
from drill3_search import score
from dual_league import digest


class MinerReplay:
    def __init__(self, vector, adapter):
        self.scout = DefenseSearch(vector)
        self.towers = [adapter.header[f'own_{tower}_{stat}'][0]
                       for tower in ('king', 'left', 'right') for stat in ('hp', 'max_hp')]

    def begin(self, saved, pair_count, rng):
        bank = saved.setdefault('miner_defense_replays', [])
        # Each matched experiment uses two copies of the two-seat replay.
        selected = rng.sample(bank, min(len(bank), pair_count // 8))
        self.records = [record for record in selected for _ in range(2)]
        self.anchors = {}
        self.swings = {}
        self.branched = set()
        self.probes = 0
        self.probe_errors = 0
        return self.records

    def observe(self, league, vector, active, step):
        if step < 4 or step % 4:
            return
        alive = set(active)
        for i in range(2 * len(self.records), len(league.seeds), 2):
            if i not in alive or i + 1 not in alive:
                continue
            pair = vector.observations[i:i + 2]
            rows = pair[[0, 1], [0, 1]][:, self.towers].astype(float)
            hp = rows[:, ::2] / np.maximum(1, rows[:, 1::2])
            history = self.anchors.setdefault(i, deque(maxlen=3))
            if len(history) == history.maxlen:
                start, checksum, prior_hp = history[0]
                drops = np.maximum(prior_hp - hp, 0).max(axis=1)
                lane = int(drops.argmax())
                severity = float(drops[lane])
                if severity >= .15 and severity > self.swings.get(i, (0,))[0]:
                    self.swings[i] = severity, start, checksum, lane
            history.append((step, digest(pair), hp))

    def alternative(self, vector, i, side, chosen, step):
        pair = i // 2
        if pair >= len(self.records) or pair % 2 == 0:
            return chosen
        record = self.records[pair]
        if step != len(record['actions']) or i % 2 != record['lane']:
            return chosen
        observation = vector.observations[i, side]
        mask = vector.masks[i, side]
        left, right = observation[self.scout.hp[1:3]]
        lane = 4 if 0 < left <= right or right == 0 else 13
        moves = [chosen, 0]
        for slot in range(4):
            for x, y in ((lane, 10), (8 if lane == 4 else 9, 13), (17-lane, 7)):
                action = vector.schema.play(slot, x, y)
                if mask[action]:
                    moves.append(action)
        first = vector.schema.first_ability
        moves.extend(first + int(k) for k in np.flatnonzero(mask[first:]))
        moves = list(dict.fromkeys(moves))
        if len(moves) < 2:
            return chosen
        self.probes += 1
        indices = np.full(len(moves), i, dtype=np.int32)
        seats = np.full(len(moves), side, dtype=np.int32)
        candidates = np.array(moves, dtype=np.int32)
        fields = vector.schema.info
        base = observation[self.scout.hp]
        values = []
        for horizon in (75, 150):
            try:
                future, info = vector.lookahead(indices, seats, candidates, horizon)
            except (RuntimeError, ValueError) as exc:
                self.probe_errors += 1
                print('Miner replay probe failed:', exc, flush=True)
                return chosen
            gains = score(future[:, self.scout.hp], future[:, self.scout.bank],
                          info[:, fields['winner']], side, base)
            gains[(info[:, fields['fault']] != 0) | (info[:, fields[f'illegal_{side}']] != 0)] = -np.inf
            if not np.isfinite(gains[0]):
                return chosen
            values.append(gains)
        gains = np.minimum(*values)
        best = int(gains.argmax())
        if best and gains[best] >= 100:
            self.branched.add(i)
            return moves[best]
        return chosen

    def commit(self, league):
        bank = league.saved['miner_defense_replays']
        for i, (damage, step, checksum, lane) in self.swings.items():
            if league.results.get(i + lane) != -1 or league.results.get(i + 1 - lane) is None:
                continue
            bank.append(dict(seed=int(league.seeds[i]), deck=league.deck_indices[i],
                             digest=checksum, lane=lane, damage=damage,
                             actions=np.stack(league.traces[:step])[:, i:i + 2].tolist()))
        del bank[:-64]
        pairs = [(league.results.get(i - 2), league.results.get(i)) for i in self.branched]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        print('Miner replay', dict(bank=len(bank), replay_games=2*len(self.records),
               probes=self.probes, changed=len(self.branched), errors=self.probe_errors,
               matched=len(pairs), control_wins=sum(a == 1 for a, _ in pairs),
               defense_wins=sum(b == 1 for _, b in pairs)), flush=True)
