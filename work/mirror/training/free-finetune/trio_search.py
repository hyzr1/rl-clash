"""Short defensive rollouts for AQ training. Never replace a sampled PPO action."""
import time
import numpy as np


class DefenseSearch:
    def __init__(self, vector):
        self.budget = np.full(vector.count, 0.09)
        self.positions = self.branches = self.improved = self.late = self.faults = 0
        header = vector.schema.header
        self.hp = [header[f'{side}_{tower}_hp'][0] for side in ('own', 'enemy')
                   for tower in ('king', 'left', 'right')]
        self.rollout_seconds = 0.0
        self.late_positions = 0
        self.windows = {}
        self.examples = {}
        self.push_ids = {vector.card_id(k) for k in ('HogRider','RamRider','BattleRam','Golem','ElixirGolem','Giant','RoyalHogs')}
        self.last_push = {}
        self.push_probes = self.push_misses = self.push_changed = 0
        self.crowns = [header[k][0] for k in ('crowns','crowns_enemy')]
        self.bank = header['elixir'][0]

    def measure_leads(self, vector, actions, seats, active, tick):
        # A 15-tick decision at 3300 or 5700 has 15.05 seconds left.
        if not (3300 <= tick <= 3600 or 5700 <= tick <= 6000):
            return
        phase = 'regulation' if tick <= 3600 else 'overtime'
        for i in active:
            seat = int(seats[i])
            obs = vector.observations[i, seat]
            own, enemy = obs[self.crowns]
            hp = obs[self.hp]
            key = (phase, i)
            if tick in (3300, 5700):
                # Only an actual crown lead wins regulation immediately.
                ahead = own > enemy
                if phase == 'overtime' and own == enemy:
                    left = [x for x in hp[:3] if x > 0]
                    right = [x for x in hp[3:] if x > 0]
                    ahead = bool(left and right and min(left) > min(right))
                if ahead:
                    self.windows[key] = [int(sum(hp[:3]))] + [0] * 13
            if key in self.windows:
                row = self.windows[key]
                row[1] = max(row[1], row[0] - int(sum(hp[:3])))
                row[2] += 1
                full_wait = obs[self.bank] >= 100000 and actions[i, seat] == 0
                row[3] += int(full_wait)
                if full_wait and vector.masks[i, seat, 1:].any():
                    row[4] += 1

    def review(self, vector, actions, seats, trajectories, active, tick, step):
        if tick < 300:
            return
        self.measure_leads(vector, actions, seats, active, tick)
        # Probe more frequently near regulation and overtime deadlines.
        late = 3300 <= tick <= 3650 or tick >= 5700
        stride = 6 if late else 24
        requests = []
        spans = []
        pushes = []
        for i in active:
            if self.budget[i] <= 0:
                continue
            seq = trajectories[i]
            if not seq or seq[-1]['tick'] != tick:
                continue
            seat = int(seats[i])
            mask = vector.masks[i, seat]
            chosen = int(actions[i, seat])
            observation = vector.observations[i, seat]
            # Vector coordinates and side flags are relative to the observing seat.
            lane = None
            if (step+i)%2 == 0 and tick-self.last_push.get(i,-1000)>=90:
                units = vector.schema.entities(observation)
                e = vector.schema.entity
                risks = [u for u in units if u[e['side']]==1 and u[e['hp']]>0
                         and 0<u[e['y']]<=17500 and u[e['row']] in self.push_ids]
                if risks:
                    lane = 4 if min(risks,key=lambda u:u[e['y']])[e['x']] < 9000 else 13
            if lane is None and (step+i)%stride:
                continue
            candidates = [chosen, 0]
            left, right = observation[self.hp[1:3]]
            col = 4 if 0 < left <= right or right == 0 else 13
            if (step // stride) % 3 == 0:
                col = 17 - col
            if lane is not None:
                col=lane
            for slot in range(4):
                for x, y in ((col, 10), (8 if col < 9 else 9, 13), (col, 7)):
                    action = vector.schema.play(slot, x, y)
                    if mask[action]:
                        candidates.append(action)
                        if lane is None or y!=10:
                            break
            first = vector.schema.first_ability
            candidates.extend(first + int(k) for k in np.flatnonzero(mask[first:]))
            unique = list(dict.fromkeys(candidates))
            if len(unique) < 2:
                continue
            if lane is not None:
                self.last_push[i]=tick
                pushes.append((i,seat,unique))
            else:
                start = len(requests)
                requests.extend((i, seat, action) for action in unique)
                spans.append((i, seat, start, len(requests)))
        if requests:
            self.evaluate(vector,actions,trajectories,tick,late,requests,spans,75)
        if pushes:
            requests,spans=[],[]
            for i,seat,unique in pushes:
                start=len(requests)
                requests.extend((i,seat,a) for a in unique)
                spans.append((i,seat,start,len(requests)))
            self.evaluate(vector,actions,trajectories,tick,late,requests,spans,150)

    def evaluate(self,vector,actions,trajectories,tick,late,requests,spans,horizon):
        indices, sides, moves = np.asarray(requests, dtype=np.int32).T
        started = time.perf_counter()
        future, info = vector.lookahead(indices, sides, moves, horizon)
        self.rollout_seconds += time.perf_counter() - started
        fields = vector.schema.info
        self.branches += len(moves)
        for i, seat, start, end in spans:
            group = info[start:end]
            if group[:, fields['fault']].any() or group[:, fields[f'illegal_{seat}']].any():
                self.faults += 1
                continue
            self.positions += 1
            self.late_positions += int(late)
            rows = future[start:end]
            hp = rows[:, self.hp].astype(float)
            own = hp[:, :3].sum(axis=1)
            enemy = hp[:, 3:].sum(axis=1)
            # Charge for spending elixir and credit counterpressure. Only penalize
            # missed defense when a legal alternative saves real tower damage.
            value = own - enemy + 45 * rows[:, self.bank] / 10000
            if horizon==150:
                self.push_probes += 1
                # Preserve a winning line or tower take. Never prefer a losing fork.
                winners=group[:,fields['winner']]
                if winners[0]==seat or np.any((vector.observations[i,seat,self.hp[3:]]>0)&(hp[0,3:]<=0)):
                    continue
                old=int(value.argmax())
                value=own - 0.35*enemy + 10*rows[:,self.bank]/10000
                value[winners==1-seat]=-np.inf
                if not np.isfinite(value).any():
                    continue
                if not np.isfinite(value[0]):
                    value[0]=own[0]-0.35*enemy[0]+10*rows[0,self.bank]/10000
                self.push_changed+=int(old!=value.argmax())
            best = int(value.argmax())
            saved = own[best] - own[0]
            gain = value[best] - value[0]
            missed = saved >= 100 and gain >= 75
            phase = 'regulation' if tick <= 3600 else 'overtime'
            if late and tick <= 6000 and (phase, i) in self.windows:
                row = self.windows[phase, i]
                waiting = actions[i, seat] == 0
                full = vector.observations[i, seat, self.bank] >= 100000
                group = (0 if full else 1) if waiting else 2
                row[8+group] += 1
                if missed:
                    # Peak projected saving per game avoids adding overlapping forks.
                    row[11+group] = max(row[11+group], int(saved))
                if waiting:
                    row[5] += int(missed)
                    if full:
                        row[6] += 1
                        row[7] += int(missed)
            if saved < 100 or gain < 75:
                continue
            # Keep one peak opportunity per game for offline inspection.
            # These labels are short forecasts only and never overwrite policy actions.
            if saved>self.examples.get(i,{}).get('tower_hp',0):
                self.examples[i]=dict(tick=int(tick),seat=int(seat),horizon=horizon,
                    selected=int(moves[start]),alternative=int(moves[start+best]),
                    tower_hp=int(saved),projected_gain=round(float(gain),2),
                    elixir_change=round(float(rows[best,self.bank]-rows[0,self.bank])/10000,2))
            self.push_misses += int(horizon==150)
            self.improved += 1
            self.late += int(late)
            penalty = min(self.budget[i], 0.018 if late or horizon==150 else 0.009, gain / 30000)
            trajectories[i][-1]['reward'] -= penalty
            self.budget[i] -= penalty

    def report(self, results):
        print('AQ push probes, missed, changed',self.push_probes,self.push_misses,self.push_changed,flush=True)
        print('AQ fork seconds', round(self.rollout_seconds, 4), flush=True)
        print('AQ probes late/normal', self.late_positions, self.positions-self.late_positions, flush=True)
        for phase in ('regulation', 'overtime'):
            rows = [(results[i], row) for (name, i), row in self.windows.items()
                    if name == phase and results.get(i) is not None]
            if rows:
                print('AQ leads', phase, len(rows), 'eventual losses', sum(outcome < 0 for outcome, _ in rows),
                      'observed damage', sum(row[1] for _, row in rows),
                      'full waits', sum(row[3] for _, row in rows),
                      'decisions', sum(row[2] for _, row in rows),
                      'legal full waits', sum(row[4] for _, row in rows),
                      'probed missed waits', sum(row[5] for _, row in rows), flush=True)
                for lost in (True, False):
                    subset = [r for outcome, r in rows if (outcome < 0) == lost]
                    if subset:
                        print('AQ endgame', phase, 'lost' if lost else 'nonloss', len(subset),
                              'decisions legal_full valid_full_probes missed_full damage',
                              *(sum(r[j] for r in subset) for j in (2,4,6,7,1)), flush=True)
                        for j,kind in enumerate(('full','partial','played')):
                            print('AQ peak', phase, 'lost' if lost else 'nonloss', kind,
                                  sum(r[8+j]>0 for r in subset), sum(r[11+j]>0 for r in subset),
                                  sum(r[11+j] for r in subset), flush=True)
        print('AQ search', self.positions, 'positions', self.branches, 'branches',
              self.improved, 'missed defenses', self.late, 'late', self.faults, 'invalid', flush=True)
