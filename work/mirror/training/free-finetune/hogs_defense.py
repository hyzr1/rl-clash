"""Replay paired positions from before a losing tower-health swing."""
import numpy as np
from dual_league import digest
from hogs_matchups import groups,quota

class DefensePractice:
    def __init__(self,args,models,vector,pool,adapter):
        super().__init__(args,models,vector,pool,adapter)
        self.focus_groups=groups(pool)
        print('Opponent groups', {k:len(v) for k,v in self.focus_groups.items()},flush=True)
        self.tower_cols=[adapter.header[f'own_{tower}_{stat}'][0]
                         for tower in ('king','left','right') for stat in ('hp','max_hp')]

    def defense_potential(self,obs,seats):
        # One elixir is 10,000 units. Limit incentives for stockpiling.
        bank=obs[:,:,self.elixir].astype(float)/10000.
        idx=np.arange(len(seats))
        lead=bank[idx,seats]-bank[idx,1-seats]
        return .03*np.tanh(lead/4.)

    def load_rotation(self,worker,vector,load):
        from hogs_matchups import RankedRotation
        self.rotation=RankedRotation(self,worker,vector,load)

    def focused_pair(self,pair):
        return self.rotation.pick(self.saved,pair)

    def begin(self,seeds):
        self.anchors={}
        self.swings={}
        result=super().begin(seeds)
        self.repeated={2*i for i,rec in enumerate(self.prefix) if rec is not None}
        return result

    def practice_pairs(self,normal):
        if self.mode!='both':
            return normal
        phase=self.saved['batch']%20
        if phase==2:
            return self.saved.get('defense_pairs',[])[-24:]
        if phase==12 and self.saved.get('defense_pairs'):
            return normal[-24:]
        return normal

    def before(self,vector,active,margin):
        super().before(vector,active,margin)
        step=len(self.traces)
        if self.mode!='both' or step<4 or step%4:
            return
        live=set(active)
        for i in range(0,len(self.seeds),2):
            if i in self.repeated or i not in live or i+1 not in live:
                continue
            pair=vector.observations[i:i+2]
            towers=pair[[0,1],[0,1]][:,self.tower_cols].astype(float)
            health=towers[:,::2]/np.maximum(1.,towers[:,1::2])
            history=self.anchors.setdefault(i,[])
            if len(history)==3:
                start,checksum,old,prior=history.pop(0)
                for s in (0,1):
                    damage=float((old[s]-health[s]).max())
                    swing=float(prior[s]-margin[i+s])
                    if damage>=.20 and swing>=.15:
                        item=(min(damage,swing),start,checksum)
                        if item[0]>self.swings.get(i+s,(0,))[0]:
                            self.swings[i+s]=item
            history.append((step,digest(pair),health,margin[i:i+2].copy()))

    def commit(self,*args):
        bank=self.saved.setdefault('defense_pairs',[])
        added=set()
        for j,(severity,step,checksum) in sorted(self.swings.items(),key=lambda x:-x[1][0]):
            i=j-j%2
            if i in added or self.results.get(j)!=-1 or self.results.get(j^1) is None:
                continue
            added.add(i)
            bank.append(dict(seed=int(self.seeds[i]),deck=self.deck_indices[i],digest=checksum,
                             actions=np.stack(self.traces[:step])[:,i:i+2].tolist()))
            if len(added)==24:
                break
        self.saved['defense_pairs']=bank[-24:]
        if added:
            print('Saved pre-damage pairs',len(added),flush=True)
        return super().commit(*args)
