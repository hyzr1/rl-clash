"""Dual PPO league. Privileged labels are consumed only after rollouts."""
from pathlib import Path
import hashlib
import json
import os
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def atomic_save(payload, path):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)

def export(model, games, path):
    from model_core.nn.vocab_compat import VOCAB_EXTENSION
    atomic_save(dict(model_ema=model.state_dict(), games=games, model_config=vars(model.cfg),
                     vocab_extension=VOCAB_EXTENSION, full_finetune=True), path)

def digest(obs):
    return hashlib.sha256(obs.tobytes()).hexdigest()

def auxiliary(head, z, labels, cards, predict=False):
    pred = head(z.float())
    hand, upcoming, archetype, scalar = pred.split([cards,cards+1,101,3],dim=1)
    target = torch.zeros_like(hand)
    target.scatter_(1,labels[:,:4].long(),1)
    hand_loss = F.binary_cross_entropy_with_logits(hand,target,pos_weight=hand.new_tensor(12.))
    next_loss = F.cross_entropy(upcoming,labels[:,4].long())
    # Existing classifier covers the original 100 decks plus mirrors.
    # Extra UC variants still contribute to PPO and all other auxiliary tasks.
    deck_id=labels[:,5].long()
    known=deck_id<archetype.shape[1]
    deck_loss=F.cross_entropy(archetype,deck_id.masked_fill(~known,-100),reduction='sum')/known.sum().clamp_min(1)
    numeric = F.mse_loss(scalar.sigmoid(),labels[:,6:])
    loss = 0.005*(hand_loss+next_loss+deck_loss)+0.04*numeric
    if predict:
        elixir_loss = F.smooth_l1_loss(scalar[:, 0].sigmoid(), labels[:, 6], beta=0.1)
        loss = loss + 0.002 * (hand_loss + next_loss) + 0.01 * elixir_loss
    return loss

class League:
    phases = {3:'old_counter',6:'old_hyper',9:'mirror'}
    extra_counters = ()
    def __init__(self,args,models,vector,pool,adapter):
        self.args = args
        self.models = models
        self.path = args.out / 'dual-latest.pt'
        self.cards = len(adapter.vocab)
        self.pool = pool
        self.device = next(models[0].parameters()).device
        self.heads = [nn.Linear(m.cfg.d_model,2*self.cards+105).to(self.device) for m in models]
        self.optim = [torch.optim.AdamW([*m.parameters(),*h.parameters()],lr=args.lr,
                       weight_decay=1e-4,fused=self.device.type=='cuda') for m,h in zip(models,self.heads)]
        self.saved = dict(games=0,wins=0,losses=0,draws=0,batch=0,pool_size=12,
                          stats={},recoveries=[],history={},eval_at=10000)
        self.hand = adapter.header['hand_card']
        self.elixir = adapter.header['elixir'][0]
        self.hp = [adapter.header['enemy_'+t+'_hp'][0] for t in ('king','left','right')]
        self.hash = hashlib.sha256(args.ranked_opponents.read_bytes()).hexdigest()
        if self.path.exists():
            data = torch.load(self.path,map_location='cpu',weights_only=True)
            if data['pool_hash'] != self.hash:
                raise ValueError('Deck pool changed during resume')
            self.saved = data['state']
            for i in range(2):
                models[i].load_state_dict(data['weights'][i])
                self.heads[i].load_state_dict(data['heads'][i])
                self.optim[i].load_state_dict(data['optim'][i])
            torch.set_rng_state(data['rng'])
        else:
            for role,m in zip(('hyper','counter'),models):
                export(m,0,args.out/f'{role}-00000000.pt')
                export(m,0,args.out/f'{role}-champion.pt')
        self.bench = None
        print('Dual league resumed at',self.saved['games'],flush=True)

    def begin(self,seeds):
        import copy
        state = self.saved
        rng = random.Random(741291+state['games'])
        phase = state['batch']%10
        self.mode = self.phases.get(phase,'both')
        self.mode = os.environ.get('DUAL_TEST_MODE',self.mode) if self.args.out.name.startswith('test-') else self.mode
        self.train = [self.mode!='old_hyper',self.mode=='both' or self.mode=='old_hyper']
        players = list(self.models)
        self.old = ''
        if self.mode!='both':
            frozen = 0 if self.mode=='old_hyper' else 1
            role = 'counter' if self.mode=='old_counter' else 'hyper'
            files = sorted(self.args.out.glob(role+'-[0-9]???????.pt'))
            if role=='counter':
                files.extend(self.extra_counters)
            if self.mode=='old_hyper' and getattr(self,'target_champion',False):
                files=[self.args.out/'hyper-champion.pt']
            weights = []
            for f in files:
                wins, games = state['history'].get(self.mode+f.name,[0,0])
                weights.append(.15+(1-(wins+4)/(games+8))**2)
            chosen = rng.choices(files,weights)[0]
            self.old = chosen.name
            if self.bench is None:
                self.bench = copy.deepcopy(self.models[0]).eval()
            self.bench.load_state_dict(torch.load(chosen,map_location='cpu',weights_only=True)['model_ema'])
            players[frozen] = self.bench
        size = state['pool_size']
        stats = state['stats']
        rates = [(stats.get(str(i),[0,0])[0]+5)/(stats.get(str(i),[0,0])[1]+10) for i in range(1,size+1)]
        self.prefix = []
        choices = []
        self.traces = []
        self.snapshots = {}
        self.wait_ticks = [0,0]
        self.plays = {}
        self.counts = [[0]*5 for _ in range(2)]
        self.results = {}
        self.deck_indices = []
        replay = state['recoveries'] if self.mode=='both' and (state['batch']%20==12 or (self.args.out.name.startswith("test-") and os.getenv("TEST_RECOVERY"))) else []
        if hasattr(self,'practice_pairs'):
            replay=self.practice_pairs(replay)
        for p in range(len(seeds)//2):
            record = None
            if self.mode=='mirror':
                index = 0
            elif replay and p < len(replay):
                record = replay[-1-p]
                index = record['deck']
                seeds[2*p:2*p+2] = [record['seed']]*2
            elif hasattr(self,'focused_pair') and (focused_index:=self.focused_pair(p)) is not None:
                index=focused_index
            elif p%10<5:
                index = 1+state.get('cursor',0)%size
                state['cursor']=state.get('cursor',0)+1
            else:
                weights = [(1-x)**2+.02 if p%10<8 else x*x+.02 for x in rates]
                index = rng.choices(range(1,size+1),weights)[0]
            choices.extend([self.pool[index]]*2)
            self.deck_indices.extend([index]*2)
            self.prefix.append(record)
        self.seeds = seeds
        print('League batch',state['batch'],self.mode,self.old,'decks',size,'recovery pairs',
              sum(x is not None for x in self.prefix),flush=True)
        return players,choices

    def before(self,vector,active,margin):
        step = len(self.traces)
        self.replaying = set()
        for p,record in enumerate(self.prefix):
            if record is None:
                continue
            if step < len(record['actions']):
                self.replaying.update((2*p,2*p+1))
            elif step==len(record['actions']):
                if digest(vector.observations[2*p:2*p+2])!=record['digest']:
                    raise RuntimeError('Replay failed exact observation check')
                self.prefix[p]=None
                print('Verified recovery at step',step,flush=True)
        if step in (80,150,210,250,300) and self.mode=='both':
            live=set(active)
            for i in range(0,len(self.seeds),2):
                if i not in live or i+1 not in live or i in self.replaying:
                    continue
                deficit = max(-margin[j] for j in (i,i+1))
                elixir = max(int(vector.observations[j,1-j%2,self.elixir])-int(vector.observations[j,j%2,self.elixir]) for j in (i,i+1))
                severity = max(deficit,elixir/100000)
                if severity>=.22 and severity>self.snapshots.get(i,(-1,))[0]:
                    self.snapshots[i]=(severity,step,digest(vector.observations[i:i+2]))

    def actions(self,actions):
        self.traces.append(actions.copy())

    def observe(self,i,s,obs,family,slot,tick,role):
        enemy = obs[1-s]
        own = obs[s]
        hand = enemy[self.hand].clip(0,self.cards-1).tolist()
        if family==1:
            self.plays.setdefault((i,s),[]).append((tick,int(own[self.hand[slot]])))
        data = self.counts[role]
        data[family]+=1
        data[3]+=int(own[self.elixir]>=100000)
        data[4]+=int(family==0 and own[self.elixir]>=100000)
        return (hand,float(enemy[self.elixir])/100000,float(own[self.hp].sum()))

    def finish(self,i,outcome,info,trajs):
        good = info['fault']=='none'
        self.results[i]=outcome if good else None
        for role,group in enumerate(trajs):
            seq=group[i]
            if not good:
                seq.clear()
                continue
            side = i%2 if role==0 else 1-i%2
            plays = self.plays.get((i,1-side),[])
            future=0
            for j,item in enumerate(seq):
                hand,elixir,hp = item.pop('priv')
                while future<len(plays) and plays[future][0]<=item['tick']:
                    future+=1
                next_card=plays[future][1] if future<len(plays) else self.cards
                later=seq[min(j+10,len(seq)-1)]['priv'][2] if j<len(seq)-1 else hp
                item['label']=hand+[next_card,(self.deck_indices[i] if role==0 else 0),elixir,
                                     min(1.,max(0.,(hp-later)/4000)),.5+.5*outcome*(1 if role==0 else -1)]
        if self.mode=='both' and good:
            rec=self.saved['stats'].setdefault(str(self.deck_indices[i]),[0,0])
            rec[0]+=(outcome+1)/2
            rec[1]+=1
        if self.old and good:
            rec=self.saved['history'].setdefault(self.mode+self.old,[0,0])
            rec[0]+=(1+outcome*(1 if self.train[0] else -1))/2
            rec[1]+=1

    def commit(self,games,wins,losses,draws):
        state=self.saved
        for i,(_,step,checksum) in self.snapshots.items():
            if all(self.results.get(j) is not None for j in (i,i+1)) and min(self.results[i],self.results[i+1])<0:
                state['recoveries'].append(dict(seed=int(self.seeds[i]),deck=self.deck_indices[i],
                    digest=checksum,actions=np.stack(self.traces[:step])[:,i:i+2].tolist()))
        state['recoveries']=state['recoveries'][-48:]
        size=state['pool_size']
        target=next((n for threshold,n in [(75000,100),(30000,60),(10000,30)] if games>=threshold),12)
        if size<target:
            rows=[state['stats'].get(str(i),[0,0]) for i in range(1,size+1)]
            if min(n for w,n in rows)>=30 and sum(n-w for w,n in rows)>=.25*sum(n for w,n in rows):
                state['pool_size']=min(target,{12:30,30:60,60:100}[size])
        state['timing'] = self.counts
        snapshot=games//5000>state['games']//5000
        state.update(games=games,wins=wins,losses=losses,draws=draws,batch=state['batch']+1)
        if snapshot:
            for role,m in zip(('hyper','counter'),self.models):
                export(m,games,self.args.out/f'{role}-{games:08d}.pt')
        atomic_save(dict(state=state,weights=[m.state_dict() for m in self.models],
                    heads=[h.state_dict() for h in self.heads],optim=[o.state_dict() for o in self.optim],
                    pool_hash=self.hash,rng=torch.get_rng_state()),self.path)
        print('Committed dual PPO',games,'[wait,play,ability,full,wait at full]',self.counts,
              'recovery bank',len(state['recoveries']),flush=True)

