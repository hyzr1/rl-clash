from pathlib import Path
import sys,json,os
os.environ["HOGS_CARD_EVENTS"]="1"
import torch
mode=sys.argv.pop(1)
if mode in ('train','wide'):
    import drill3_stream as engine
    class SpecialistLeague(engine.League):
        if mode=='wide':
            phases={1:'old_counter',6:'old_hyper',7:'old_counter',9:'mirror'}
            precise_frozen=True
            target_champion=True
            evaluation_interval=100000000
            extra_counters=()
        def __init__(self,args,models,vector,pool,adapter):
            if not (args.out/'dual-latest.pt').exists():
                source=args.out/'initial-counter.pt' if mode=='wide' else Path('work/runs/dual-60288/counter-00050048.pt')
                data=torch.load(source,weights_only=True,map_location='cpu')
                models[1].load_state_dict(data['model_ema'])
            super().__init__(args,models,vector,pool,adapter)
            if mode=='wide':
                self.probe_env=(vector,adapter)
                from drill3_branch import recover
                recover(self)
                self.saved['pool_size']=len(self.pool)-1
                for group in self.optim[0].param_groups:
                    group['lr']=1e-6
                print('Wide league rates', [o.param_groups[0]['lr'] for o in self.optim],flush=True)
    if mode=='wide':
        from hogs_defense import DefensePractice
        class HogsLeague(DefensePractice,SpecialistLeague):
            def load_rotation(self,worker,vector,load):
                assert len(self.pool)==33, len(self.pool)
            def begin(self, seeds):
                import random
                self.drill_probe=None
                d=self.args.out
                n=self.saved['games']
                if 6400<=n<7680 and d.resolve()==Path("work/runs/drill3").resolve() and not (d/"STOP-SEARCH").exists():
                    from drill3_search import DrillSearch
                    learn=n>=7040 and (d/"SEARCH-VALIDATED").exists()
                    if learn and n==7040:
                        import shutil
                        temp=d/"pre-search.partial"
                        shutil.copyfile(self.path,temp)
                        temp.replace(d/"pre-search-dual.pt")
                    self.drill_probe=DrillSearch(*self.probe_env,learn)
                    print("Drill probes",n,"learn",learn,flush=True)
                rng = random.Random(7789 + self.saved['batch'])
                decks = list(range(1, len(self.pool)))
                rng.shuffle(decks)
                # Give every variant a paired start before assigning extra practice.
                self.practice_order = decks.copy() if len(seeds)>=96 else decks[:24]
                recent = self.saved.setdefault('drill_recent', {})
                def win_rate(index):
                    key = str(index)
                    wins, games = self.saved['stats'].get(key, (0, 0))
                    history = recent.get(key, [])
                    prior = (wins + 5) / (games + 10)
                    return (sum(history) + 12 * prior) / (len(history) + 12)
                weakest = sorted(decks, key=win_rate)
                extras = weakest[:8] * 3 + weakest[8:16] if len(seeds)>=96 else weakest[:8]
                # Ten-batch trial after the first clean 640 games.
                if 640 <= self.saved['games'] < 1920 and len(extras)>=12:
                    hero=[i for i in decks if self.pool[i]['rank'] in (32,51,112)]
                    assert len(hero)==3
                    extras[-9:]=hero*3
                    print('Bowler practice pairs', [self.pool[i]['rank'] for i in hero], flush=True)
                # One 640-game block. Keep broad coverage and the same pair budget.
                if 5120 <= self.saved['games'] < 5760 and len(extras)==32 and self.args.out.resolve()==Path('work/runs/drill3').resolve():
                    if self.saved['games']==5120:
                        import shutil
                        backup=self.args.out/'pre-focus-dual.pt'
                        if not backup.exists():
                            temp=backup.with_suffix('.partial')
                            shutil.copyfile(self.args.out/'dual-latest.pt',temp)
                            temp.replace(backup)
                    extras = weakest[:3]*5 + weakest[3:8]*2 + weakest[8:15]
                    print('Drill focus trial', [self.pool[i]['rank'] for i in extras[:3]], flush=True)
                mixed = (7680 <= n < 8320 and len(seeds)==128 and
                         d.resolve()==Path("work/runs/drill3").resolve() and not (d/"STOP-SAMPLING").exists())
                if mixed:
                    import shutil
                    from drill3_sampling import sample
                    if n==7680 and not (d/"pre-sampling-dual.pt").exists():
                        temp=d/"sampling.partial"
                        shutil.copyfile(self.path,temp)
                        temp.replace(d/"pre-sampling-dual.pt")
                    extras=sample(self.pool,decks,win_rate,rng)
                    print("Drill mixed practice",n,[self.pool[i]["rank"] for i in extras],flush=True)
                rng.shuffle(extras)
                self.practice_order.extend(extras)
                self.fresh_pair = 0
                print('Drill weakest ranks', [self.pool[i]['rank'] for i in weakest[:8]], flush=True)
                # Bounded fixed-opponent trial. The counter optimizer stays untouched.
                if (8960 <= n < 9600 and d.resolve()==Path("work/runs/drill3").resolve()
                        and not (d/"STOP-FROZEN").exists()):
                    import shutil
                    backup=d/"pre-frozen8960-dual.pt"
                    if n==8960 and not backup.exists():
                        temp=backup.with_suffix(".partial")
                        shutil.copyfile(self.path,temp)
                        temp.replace(backup)
                    if backup.exists():
                        self.practice_order=decks.copy()
                        while len(self.practice_order)<len(seeds)//2:
                            self.practice_order.extend(rng.sample(decks,len(decks)))
                        self.fresh_pair=0
                        self.phases=dict.fromkeys(range(10),"old_counter")
                        try:
                            players,choices=super().begin(seeds)
                        finally:
                            del self.phases
                        assert self.train==[True,False] and players[1] is self.bench
                        frozen=torch.load(d/"initial.pt",map_location="cpu",weights_only=True)
                        self.bench.load_state_dict(frozen["model_ema"],strict=True)
                        self.old="fixed-initial-69120"
                        print("Drill frozen trial",n,self.old,flush=True)
                        return players,choices
                return super().begin(seeds)

            def focused_pair(self, pair):
                if self.mode == 'old_hyper':
                    # Keep the Counter learning the entire pool evenly.
                    return self.practice_order[pair % 32]
                index = self.practice_order[self.fresh_pair % len(self.practice_order)]
                self.fresh_pair += 1
                return index

            def finish(self, i, outcome, info, trajs):
                result = super().finish(i, outcome, info, trajs)
                if self.mode == 'both' and self.results[i] is not None and (i - i % 2) not in self.repeated:
                    history = self.saved['drill_recent'].setdefault(str(self.deck_indices[i]), [])
                    history.append((outcome + 1) / 2)
                    del history[:-64]
                return result

            def commit(self,*args):
                if self.drill_probe is not None:
                    from drill3_search import shadow_ok
                    q=self.drill_probe
                    q.summary()
                    d=self.args.out
                    n=self.saved['games']
                    record=dict(positions=q.positions,branches=q.branches,invalid=q.faults,disabled=q.disabled,
                                learn=q.learn,bowler=q.bowler,misses=q.improved)
                    (d/f'probe-{n}.json').write_text(json.dumps(record))
                    if n==6912:
                        paths=[d/f'probe-{k}.json' for k in range(6400,7040,128)]
                        if all(x.exists() for x in paths) and shadow_ok([json.loads(x.read_text()) for x in paths]):
                            (d/'SEARCH-VALIDATED').touch()
                            print('Drill shadow validation passed',flush=True)
                    if q.disabled or q.faults:
                        (d/'STOP-SEARCH').touch()
                from dual_league import export
                super().commit(*args)
                if self.saved['games']%640==0:
                    for role,m in zip(('hyper','counter'),self.models):
                        export(m,self.saved['games'],self.args.out/f"{role}-{self.saved['games']:08d}.pt")
        engine.League=HogsLeague
    else:
        engine.League=SpecialistLeague
else:
    if mode=='bowler':
        import drill3_audit as engine
    else:
        import crforge_timing_rl as engine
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


