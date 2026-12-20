from pathlib import Path
import sys,json,os
os.environ["HOGS_CARD_EVENTS"]="1"
import torch
mode=sys.argv.pop(1)
if mode in ('train','wide'):
    import dual_stream as engine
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
                rng = random.Random(7789 + self.saved['batch'])
                decks = list(range(1, len(self.pool)))
                rng.shuffle(decks)
                # Give every variant a paired start before assigning extra practice.
                self.practice_order = decks.copy()
                recent = self.saved.setdefault('mk_recent', {})
                def win_rate(index):
                    key = str(index)
                    wins, games = self.saved['stats'].get(key, (0, 0))
                    history = recent.get(key, [])
                    prior = (wins + 5) / (games + 10)
                    return (sum(history) + 12 * prior) / (len(history) + 12)
                weakest = sorted(decks, key=win_rate)
                extras = weakest[:8] * 3 + weakest[8:16]
                rng.shuffle(extras)
                self.practice_order.extend(extras)
                self.fresh_pair = 0
                print('MK extra practice ranks', [self.pool[i]['rank'] for i in weakest[:8]], flush=True)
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
                    history = self.saved['mk_recent'].setdefault(str(self.deck_indices[i]), [])
                    history.append((outcome + 1) / 2)
                    del history[:-64]
                return result

            def commit(self,*args):
                from dual_league import export
                super().commit(*args)
                if self.saved['games']%640==0:
                    for role,m in zip(('hyper','counter'),self.models):
                        export(m,self.saved['games'],self.args.out/f"{role}-{self.saved['games']:08d}.pt")
        engine.League=HogsLeague
    else:
        engine.League=SpecialistLeague
else:
    import crforge_timing_rl as engine
engine.KEYS='mega-knight-ev1 archer-queen bats-ev1 goblin-gang prince wall-breakers bandit arrows'.split()
engine.CRFORGE_DECK='MegaKnight ArcherQueen Bats GoblinGang Prince Wallbreakers Assassin Arrows'.split()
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
