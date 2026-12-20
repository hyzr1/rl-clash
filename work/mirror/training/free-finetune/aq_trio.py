"""Single AQ learner, three independent counter policies, one active GPU partner."""
import os,json,random,copy,sys
from pathlib import Path
os.environ['HOGS_CARD_EVENTS']='1'
import torch
import trio_stream as engine
from trio_core import League,atomic_save,export,auxiliary
from hogs_defense import DefensePractice
from trio_search import DefenseSearch

def predict(head,z,labels,cards):
    return auxiliary(head,z,labels,cards,predict=True)

def cpu(obj):
    if torch.is_tensor(obj):return obj.detach().to('cpu',copy=True)
    if isinstance(obj,dict):return {k:cpu(v) for k,v in obj.items()}
    if isinstance(obj,list):return [cpu(v) for v in obj]
    return obj

def learner_rate(games, plan):
    # One review interval only, including any mid-block resumes.
    if (69120 <= games < 74880 and plan.get('review') == 69120
            and plan.get('champion') == 46080):
        return 7.5e-7
    return 5e-7

class Trio(DefensePractice,League):
    precise_frozen=True
    target_champion=True
    evaluation_interval=5760
    def __init__(self,args,models,vector,pool,adapter):
        self.root=args.out
        new=not (self.root/'dual-latest.pt').exists()
        if new:
            models[1].load_state_dict(torch.load(self.root/'initial-counter.pt',map_location='cpu',weights_only=True)['model_ema'])
        League.__init__(self,args,models,vector,pool,adapter)
        self.tower_cols=[adapter.header[f'own_{t}_{s}'][0] for t in ('king','left','right') for s in ('hp','max_hp')]
        self.vector=vector
        self.order=json.loads(args.ranked_opponents.read_text())['order']
        self.indices={d['rank']:i for i,d in enumerate(pool) if i}
        assert all(pool[self.indices[r]]['group']==g for g,ids in self.order.items() for r in ids)
        self.saved['pool_size']=len(pool)-1
        self.saved.setdefault('bank',{})
        self.saved.setdefault('visits',{})
        self.saved.setdefault('recent',{})
        if new:
            warm=self.root/'forecast-seed.pt'
            if warm.exists():
                old=torch.load(warm,map_location='cpu',weights_only=True)
                for head,prev in zip(self.heads,old):
                    # Preserve forecast and value outputs. The 101 deck IDs have new meanings.
                    for key,v in head.state_dict().items():
                        prev[key][-104:-3].copy_(v.detach().cpu()[-104:-3])
                    head.load_state_dict(prev)
                print('Loaded legacy forecast outputs, reset deck labels',flush=True)
            self.saved['initial_head']=cpu(self.heads[1].state_dict())
        plan_file = self.root / 'plan.json'
        plan = json.loads(plan_file.read_text()) if plan_file.exists() else {}
        lr = learner_rate(self.saved.get('games', 0), plan)
        for group in self.optim[0].param_groups:
            group['lr'] = lr
        print('AQ learner LR', lr, 'at', self.saved.get('games', 0), flush=True)
        print('Trio validated',self.indices,'visits',self.saved['visits'],flush=True)
    def load_rotation(self,worker,vector,load):
        # Only use the exact validated manifest. Never load the legacy rotation.
        assert len(self.pool)==45 and len(self.indices)==44
        held={tuple(sorted(d['cards'])) for d in json.loads(Path('work/hogs-holdout.json').read_text())['decks']}
        for ids in self.order.values():
            for r in ids:
                assert tuple(sorted(c['card_key'] for c in self.pool[self.indices[r]]['cards'])) not in held
    def archive(self):
        return [self.root/'initial-counter.pt',*sorted(self.root.glob(f'partner-{self.slug}-????????.pt'))[-4:]]
    def begin(self,seeds):
        state=self.saved
        b=state['batch']
        self.group=list(self.order)[b%3]
        self.slug=self.group.replace(' ','_')
        turn=b//3
        self.turn=turn
        bank=state['bank']
        if self.group in bank:
            data=bank[self.group]
            self.models[1].load_state_dict(data['weights'])
            self.heads[1].load_state_dict(data['head'])
            self.optim[1].load_state_dict(copy.deepcopy(data['optim']))
        else:
            assert turn==0
            self.models[1].load_state_dict(torch.load(self.root/'initial-counter.pt',map_location='cpu',weights_only=True)['model_ema'])
            self.heads[1].load_state_dict(state['initial_head'])
            self.optim[1].state.clear()
        assert state['visits'].get(self.group,0)==turn
        self.phases={b%10:('both','both','old_hyper','both','old_counter')[turn%5]}
        plan=self.root/'plan.json'
        caps=json.loads(plan.read_text())['caps'] if plan.exists() else {}
        cap=caps.get(self.group,3)
        assert cap in (3,5,min(10,len(self.order[self.group]))) and cap<=len(self.order[self.group])
        ids=self.order[self.group][:cap]
        self.active=[self.indices[r] for r in ids]
        rng=random.Random(21170+b)
        n=len(seeds)//2
        uniform=.75
        path=self.root/'night-1216'/'sampling.json'
        if path.exists() and self.phases[b%10]=='both':
            import time
            cfg=json.loads(path.read_text())
            if time.time()<cfg['expires'] and not (path.parent/'STOP').exists():
                uniform=max(.6,min(.85,float(cfg['uniform'].get(self.group,.75))))
        self.selected=[self.active[(turn+i)%len(ids)] for i in range(round(uniform*n))]
        print('Uniform pair fraction',uniform,flush=True)
        weights=[]
        for idx in self.active:
            h=state['recent'].get(str(idx),[])
            rate=(sum(h)+8)/(len(h)+16)
            weights.append(.02+(rate if turn%5==2 else 1-rate)**2)
        self.selected.extend(rng.choices(self.active,weights,k=n-len(self.selected)))
        if self.group=='Beatdown':
            from beatdown_practice import focus_beatdown
            self.selected=focus_beatdown(self.selected,self.active,state['recent'],self.phases[b%10],turn)
            print('Beatdown pair allocation',dict(zip(ids,[self.selected.count(i) for i in self.active])),flush=True)
        rng.shuffle(self.selected)
        self.search=DefenseSearch(self.vector)
        state['defense_pairs']=state.setdefault('partner_replays',{}).setdefault(self.group,[])
        result=super().begin(seeds)
        assert set(self.deck_indices)<=set(self.active)
        print('Trio batch',b,self.group,'active ranks',ids,'mode',self.mode,'replays',len(self.repeated),flush=True)
        return result
    def focused_pair(self,p):return self.selected[p]
    def practice_pairs(self,normal):
        if self.mode!='both' or self.turn%5!=3:return []
        return [r for r in self.saved['defense_pairs'] if r['deck'] in self.active][-min(6,max(1,len(self.selected)//10)):]
    def commit(self,games,wins,losses,draws):
        state=self.saved
        if any(x is None for x in self.results.values()) or len(self.results)!=len(self.seeds):raise RuntimeError('Invalid game in batch')
        self.search.report(self.results)
        if self.search.examples:
            examples=[dict(**d,rank=self.pool[self.deck_indices[i]]['rank'],
                           seed=int(self.seeds[i]),result=int(self.results[i]),
                           repeated=i-i%2 in self.repeated) for i,d in self.search.examples.items()]
            audit=self.root/'defense-audit'
            audit.mkdir(exist_ok=True)
            (audit/f'{games:08d}.json').write_text(json.dumps(sorted(examples,key=lambda d:-d['tower_hp'])[:20],indent=2))
        if self.mode=='both':
            for i in range(0,len(self.seeds),2):
                if i in self.repeated:continue
                h=state['recent'].setdefault(str(self.deck_indices[i]),[])
                h.append(float(2+self.results[i]+self.results[i+1])/4)
                del h[:-128]
        for m in [*self.models,*self.heads]:
            if not torch.stack([p.isfinite().all() for p in m.parameters()]).all():raise FloatingPointError('Nonfinite model')
        state['visits'][self.group]=self.turn+1
        if self.train[1]:
            state['bank'][self.group]=dict(weights=cpu(self.models[1].state_dict()),head=cpu(self.heads[1].state_dict()),optim=cpu(self.optim[1].state_dict()))
        if self.turn%5==3:export(self.models[1],games,self.root/f'partner-{self.slug}-{games:08d}.pt')
        super().commit(games,wins,losses,draws)
        atomic_save_path=self.root/'status.tmp'
        atomic_save_path.write_text(json.dumps(dict(games=games,batch=state['batch'],visits=state['visits'],last=self.group,mode=self.mode,active=[self.pool[i]['rank'] for i in self.active],recent={self.pool[int(k)]['rank']:[sum(h),len(h)] for k,h in state['recent'].items()}),indent=2))
        atomic_save_path.replace(self.root/'status.json')
        if (self.root/'pool.json').exists():
            try:
                from trio_report import render
                render(self.root,json.loads((self.root/'status.json').read_text()))
            except Exception as e:print('Report warning',repr(e),flush=True)

engine.League=Trio
engine.auxiliary=predict
engine.KEYS='fireball royal-hogs-ev1 archer-queen-ev1 knight goblin-hut skeletons ice-spirit barbarian-barrel'.split()
engine.CRFORGE_DECK='Fireball RoyalHogs ArcherQueen Knight GoblinHut Skeletons IceSpirits BarbLog'.split()
engine.FORMS=[0,1,1,0,0,0,0,0]
original=engine.VectorBattle
def checked_vector(*args,**kw):
    vector=original(*args,**kw)
    rows,flags=engine.CRFORGE_DECK,engine.FORMS
    vector.reset([412]*vector.count,rows,rows,flags,flags)
    if vector.dones.any(): raise RuntimeError('Specialist deck rejected')
    print('Specialist validated',engine.KEYS,flush=True)
    return vector
engine.VectorBattle=checked_vector
class Trial:
    mode='evaluation'
    old=''
    group='benchmark'
    repeated=set()
    replaying=set()
    train=(False,False)
    greedy=True
    def __init__(self,args,models,vector,pool,adapter):
        self.saved=dict(games=0,wins=0,losses=0,draws=0)
        self.models=models
        self.pool=pool
        self.offset=0
        models[1].load_state_dict(torch.load(os.environ['TRIO_PILOT'],map_location='cpu',weights_only=True)['model_ema'])
    def begin(self,seeds):
        choices=[]
        for _ in range(len(seeds)//2):
            i=self.offset
            rank=0 if i%4==0 else 1+(i-i//4-1)%(len(self.pool)-1)
            choices.extend([self.pool[rank]]*2)
            self.offset+=1
        return self.models,choices
    def before(self,*args):pass
    def observe(self,*args):pass
    def actions(self,*args):pass
    def finish(self,*args):pass
    def commit(self,*args):pass
if os.getenv('TRIO_PILOT'):engine.League=Trial
if __name__=='__main__':engine.main()

