from pathlib import Path
import sys,json,os
os.environ["HOGS_CARD_EVENTS"]="1"
import torch
mode=sys.argv.pop(1)
if mode in ('train','wide'):
    import dual_stream as engine
    from aq_search import DefenseSearch
    from dual_league import auxiliary

    def predict_opponent(head, z, labels, cards):
        return auxiliary(head, z, labels, cards, predict=True)

    if mode == 'wide':
        engine.auxiliary = predict_opponent
    class SpecialistLeague(engine.League):
        if mode=='wide':
            phases={1:'old_counter',4:'old_hyper',6:'old_hyper',7:'old_counter',9:'mirror'}
            precise_frozen=True
            target_champion=True
            evaluation_interval=5000
            extra_counters=()
        def __init__(self,args,models,vector,pool,adapter):
            if not (args.out/'dual-latest.pt').exists():
                source=args.out/'initial-counter.pt' if mode=='wide' else Path('work/runs/dual-60288/counter-00050048.pt')
                data=torch.load(source,weights_only=True,map_location='cpu')
                models[1].load_state_dict(data['model_ema'])
            super().__init__(args,models,vector,pool,adapter)
            if mode=='wide':
                self.saved['pool_size']=max(60,self.saved['pool_size'])
                for group in self.optim[0].param_groups:
                    group['lr']=5e-7
                print('Wide league rates', [o.param_groups[0]['lr'] for o in self.optim],flush=True)
    if mode=='wide':
        from hogs_defense import DefensePractice
        class HogsLeague(DefensePractice,SpecialistLeague):
            def load_rotation(self, worker, vector, load):
                self.vector_ref = vector
                super().load_rotation(worker, vector, load)
                import aq_beatdown
                aq_beatdown.install(self,worker,vector,load)
                self.queen_decks = []
                for index, deck in enumerate(self.pool[1:], 1):
                    cards = [card['card_key'] for card in deck['cards']]
                    if any(key.startswith('archer-queen') for key in cards):
                        self.queen_decks.append(index)
                assert self.queen_decks
                print('AQ practice variants', len(self.queen_decks), flush=True)

            def begin(self, seeds):
                self.search = DefenseSearch(self.vector_ref)
                self.recent = self.saved.setdefault('aq_recent', {})
                def score(index):
                    key = str(index)
                    wins, games = self.saved['stats'].get(key, (0, 0))
                    prior = (wins + 5) / (games + 10)
                    history = self.recent.get(key, [])
                    return (sum(history) + 16 * prior) / (len(history) + 16)
                ordered = sorted(self.rotation.core, key=score)
                self.weakest = ordered[:8]
                self.counter_weaknesses = ordered[-8:]
                print('Extra defense ranks', [self.pool[i]['rank'] for i in self.weakest], flush=True)
                return super().begin(seeds)

            def focused_pair(self, pair):
                import aq_beatdown
                focus = aq_beatdown.pick(self)
                if focus is not None:
                    return focus
                # Retain the original adaptive rotation for half of fresh pairs.
                cursor = self.saved.setdefault('aq_focus', {}).setdefault(self.mode, 0)
                self.saved['aq_focus'][self.mode] += 1
                block, slot = divmod(cursor, 10)
                if slot == 0:
                    return self.queen_decks[block % len(self.queen_decks)]
                if slot in (3, 8):
                    # In Counter-only batches train decks that struggle against the champion.
                    targets = self.counter_weaknesses if self.mode == 'old_hyper' else self.weakest
                    return targets[(2 * block + int(slot == 8)) % len(targets)]
                return super().focused_pair(pair)

            def commit(self, *args):
                self.search.report(self.results)
                super().commit(*args)

            def finish(self, i, outcome, info, trajs):
                result = super().finish(i, outcome, info, trajs)
                if self.mode == 'both' and self.results[i] is not None and i - i % 2 not in self.repeated:
                    history = self.recent.setdefault(str(self.deck_indices[i]), [])
                    history.append((outcome + 1) / 2)
                    del history[:-80]
                return result
        engine.League=HogsLeague
    else:
        engine.League=SpecialistLeague
else:
    import crforge_timing_rl as engine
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
engine.main()
