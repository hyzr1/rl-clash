from pathlib import Path
import os,sys,random,torch,json
os.environ['HOGS_CARD_EVENTS']='1'
if sys.argv.pop(1)=='train':
    import drill_uc_stream as engine
    from dual_league import League,export
    from hogs_defense import DefensePractice
    from uc_matchup_curriculum import START, practice_order, target
    class UC(League):
        phases=dict.fromkeys(range(10),'old_counter')
        precise_frozen=True
        defense_potential=DefensePractice.defense_potential
        def __init__(self,*args):
            super().__init__(*args)
            self.saved['pool_size']=45
            assert len(self.pool)==46
            n=self.saved['games']
            if 8192 <= n < 9216 and not (self.args.out/'STOP-LR-TRIAL').exists():
                import shutil
                backup=self.args.out/'pre-lr-8192.pt'
                if n==8192 and not backup.exists():
                    temp=backup.with_suffix('.partial')
                    shutil.copyfile(self.path,temp)
                    temp.replace(backup)
                if backup.exists():
                    for group in self.optim[0].param_groups:
                        group['lr']=2e-6
                    print('UC learner LR trial',n,2e-6,flush=True)
            else:
                for group in self.optim[0].param_groups:
                    group['lr']=self.args.lr
            d=self.args.out
            if n == START and not (d/'STOP-CURRICULUM').exists():
                import shutil
                backup=d/'pre-curriculum.pt'
                if not backup.exists():
                    temp=backup.with_suffix('.partial')
                    shutil.copyfile(self.path,temp)
                    temp.replace(backup)
                champion=sorted(d.glob('champion-????????.pt'))[-1]
                payload=torch.load(champion,weights_only=True,map_location='cpu')
                self.models[0].load_state_dict(payload['model_ema'],strict=True)
                self.optim[0].state.clear()
                self.heads[0].reset_parameters()
                print('UC curriculum learner initialized from',champion.name,flush=True)
            a=args[-1]
            self.elixir=a.header['elixir'][0]
        def focused_pair(self,p):
            return self.order[p]
        def begin(self,seeds):
            d=self.args.out
            n=self.saved['games']
            size=(10,20,30,45)[min(3,n//2048)]
            rng=random.Random(88135+n)
            self.order=[]
            while len(self.order)<len(seeds)//2:
                self.order+=rng.sample(range(1,size+1),size)


            history=sorted(d.glob('champion-????????.pt'))
            current=history[-1]
            archive=history[:-1] or [d.parent/'hyper-00008320.pt']
            chosen=rng.choice(archive) if self.saved['batch']%5==4 else current
            self.focus_rank = None
            if n >= START and not (d/'STOP-CURRICULUM').exists() and chosen == current:
                if (d/'pre-curriculum.pt').exists():
                    state = self.saved.setdefault('matchup_curricula', {}).setdefault(current.name, {})
                    ranks = [entry['rank'] for entry in self.pool[1:size+1]]
                    self.focus_rank, self.order = practice_order(d, state, current.name, ranks, len(seeds)//2, rng)
                    self.focus_state = state
                    print('UC curriculum focus', n, self.focus_rank, 'cycle', state['cycle'], flush=True)
            if n >= START:
                view=dict(game=n, champion=current.name, opponent=chosen.name)
                if self.focus_rank is not None:
                    state=self.focus_state
                    baseline=state['baseline'][str(self.focus_rank)]
                    view.update(rank=self.focus_rank, baseline=baseline, target=target(baseline),
                                cycle=state['cycle']+1, completed=len(state['decisions']),
                                outcomes=state['values'], last=state['decisions'][-3:])
                temp=d/'curriculum-view.tmp'
                temp.write_text(json.dumps(view))
                temp.replace(d/'curriculum-view.json')
            players,choices=super().begin(seeds)
            assert self.train==[True,False] and players[1] is self.bench
            self.bench.load_state_dict(torch.load(chosen,weights_only=True,map_location='cpu')['model_ema'])
            self.old=chosen.name
            print('UC frozen',n,size,self.old,flush=True)
            return players,choices
        def finish(self,i,outcome,info,trajs):
            super().finish(i,outcome,info,trajs)
            if self.focus_rank is not None and info['fault']=='none' and self.pool[self.deck_indices[i]]['rank']==self.focus_rank:
                self.focus_state['values'].append((outcome+1)/2)

        def commit(self,*args):
            super().commit(*args)
            n=self.saved['games']
            for champion,state in self.saved.get('matchup_curricula',{}).items():
                for cycle in state['pending']:
                    path=self.args.out/f"curriculum-{champion}-{cycle['cycle']}.json"
                    if not path.exists():path.write_text(json.dumps(dict(cycle, checkpoint=n),indent=2))
            if n%1024==0:
                export(self.models[0],n,self.args.out/f'trial-{n:08d}.pt')
    engine.League=UC
else:
    import drill_uc_eval as engine
    import drill3_events
    engine.events=drill3_events
engine.KEYS='giant-snowball-ev1 archer-queen cannon-ev1 skeletons fireball goblin-drill knight electro-spirit'.split()
engine.CRFORGE_DECK='Snowball ArcherQueen Cannon Skeletons Fireball GoblinDrill Knight ElectroSpirit'.split()
engine.FORMS=[1,0,1,0,0,0,0,0]
original=engine.VectorBattle
def checked_vector(*args,**kw):
    vector=original(*args,**kw)
    rows,flags=engine.CRFORGE_DECK,engine.FORMS
    vector.reset([412]*vector.count,rows,rows,flags,flags)
    if vector.dones.any(): raise RuntimeError('Specialist deck rejected')
    print('Specialist validated',engine.KEYS,flush=True)
    return vector
engine.VectorBattle=checked_vector
engine.main()




