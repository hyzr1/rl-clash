"""Bounded training-only defensive probes. No action replacement or live calls."""
import numpy as np
from aq_search import DefenseSearch
from drill3_events import siege_ids

class DrillSearch(DefenseSearch):
    def __init__(self,vector,adapter,learn):
        super().__init__(vector)
        self.adapter=adapter
        self.learn=learn
        self.budget.fill(.04)
        self.seen=set()
        self.bowler=0
        self.disabled=False
        self.examined=0
    def review(self,vector,actions,seats,trajectories,active,tick,step):
        if self.disabled or tick<150 or self.examined>=384:
            return
        try:
            self.probe(vector,actions,seats,trajectories,active,tick,step)
        except Exception as exc:
            self.disabled=True
            print('Drill probes disabled',repr(exc),flush=True)
    def probe(self,v,actions,seats,trajs,active,tick,step):
        requests=[]
        groups=[]
        for i in active:
            if self.examined>=384:break
            seq=trajs[i]
            if not seq or seq[-1]['tick']!=tick or self.budget[i]<=0:continue
            s=int(seats[i])
            obs=v.observations[i,s]
            ids=set(siege_ids(obs,self.adapter))
            event=any((i,k) not in self.seen for k in ids)
            if not event and ((step+i)%5 or tick-self.last_push.get(i,-1000)<150):continue
            e=v.schema.entity
            risks=[u for u in v.schema.entities(obs) if u[e['side']]==1 and u[e['hp']]>0 and 0<u[e['y']]<=17500 and u[e['row']] in self.push_ids]
            if not risks and not event:continue
            if event:
                self.seen.update((i,k) for k in ids)
                self.bowler+=1
            lane=4 if risks and min(risks,key=lambda u:u[e['y']])[e['x']]<9000 else 13
            mask=v.masks[i,s]
            chosen=int(actions[i,s])
            moves=[chosen,0]
            for slot in range(4):
                for x,y in ((lane,10),(8 if lane==4 else 9,13),(17-lane,10)):
                    a=v.schema.play(slot,x,y)
                    if mask[a]:moves.append(a)
            first=v.schema.first_ability
            moves.extend(first+int(k) for k in np.flatnonzero(mask[first:]))
            moves=list(dict.fromkeys(moves))
            if len(moves)<2:continue
            self.last_push[i]=tick
            groups.append((i,s,slice(len(requests),len(requests)+len(moves))))
            requests.extend((i,s,a) for a in moves)
            self.examined+=1
        if not requests:return
        args=np.array(requests,dtype=np.int32).T
        ids=np.unique(args[0])
        if not self.learn:
            state=v.observations[ids].copy()
            legal=v.masks[ids].copy()
            planned=actions[ids].copy()
        forks=[v.lookahead(*args,h) for h in (75,150)]
        if not self.learn and not (np.array_equal(state,v.observations[ids]) and np.array_equal(legal,v.masks[ids]) and np.array_equal(planned,actions[ids])):
            raise RuntimeError('Fork isolation check failed')
        self.branches+=2*len(requests)
        fields=v.schema.info
        for i,s,sl in groups:
            base=v.observations[i,s,self.hp]
            estimates=[]
            for obs,info in forks:
                g=info[sl]
                if g[:,fields['fault']].any() or g[:,fields[f'illegal_{s}']].any():
                    self.faults+=1
                    break
                estimates.append(score(obs[sl][:,self.hp],obs[sl,self.bank],g[:,fields['winner']],s,base))
            if len(estimates)!=2:continue
            self.positions+=1
            gain=float(np.minimum(*estimates).max())
            if gain>=100:
                self.improved+=1
                debit=min(self.budget[i],.01,gain/40000.)
                if self.learn:trajs[i][-1]['reward']-=debit
                self.budget[i]-=debit
    def summary(self):
        print('Drill probe summary',dict(learn=self.learn,positions=self.positions,
              branches=self.branches,bowler=self.bowler,misses=self.improved,
              invalid=self.faults,disabled=self.disabled),flush=True)

def score(hp,bank,winners,seat,base):
    # Prefer robust damage savings after charging for elixir and foregone damage.
    hp=np.asarray(hp,dtype=float)
    own=hp[:,:3].sum(1)
    value=own-hp[:,3:].sum(1)+45*np.asarray(bank,dtype=float)/10000
    gain=np.minimum(own-own[0],value-value[0])
    gain[winners==1-seat]=0
    if winners[0]==seat or np.any((base[3:]>0)&(hp[0,3:]<=0)):gain.fill(0)
    return gain


def shadow_ok(rows):
    return (len(rows)==5 and all(not x['disabled'] and not x['learn'] and x['invalid']==0 for x in rows)
            and sum(x['positions'] for x in rows)>=200 and sum(x['misses'] for x in rows)>0)
