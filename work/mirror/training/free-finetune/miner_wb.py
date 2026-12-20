from pathlib import Path
import os,sys,random,torch,json
os.environ['HOGS_CARD_EVENTS']='1'
if sys.argv.pop(1)=='train':
    import miner_wb_stream as engine
    from dual_league import League,export
    from hogs_defense import DefensePractice
    from miner_replay import MinerReplay
    from uc_matchup_curriculum import practice_order, target
    START = 1024
    STAGED_START = 11264
    class UC(League):
        phases=dict.fromkeys(range(10),'old_counter')
        precise_frozen=True
        defense_potential=DefensePractice.defense_potential
        def __init__(self,*args):
            super().__init__(*args)
            self.saved['pool_size']=45
            assert len(self.pool)==46
            a=args[-1]
            self.elixir=a.header['elixir'][0]
            self.defense_replay = MinerReplay(args[2], a)
            n = self.saved['games']
            trial = 8192 <= n < 9216 and not (self.args.out/'STOP-LR-TRIAL').exists()
            lr = self.args.lr * (1.5 if trial else 1.0)
            for group in self.optim[0].param_groups:
                group['lr'] = lr
            if trial:
                print('Miner learner LR trial', n, lr, flush=True)
        def practice_pairs(self, normal):
            # League.begin consumes replay entries from the end.
            return self.replay_records[::-1]

        def before(self, vector, active, margin):
            super().before(vector, active, margin)
            if self.replay_enabled:
                self.defense_replay.observe(self, vector, active, len(self.traces))

        def focused_pair(self,p):
            return self.order[p]
        def begin(self,seeds):
            d=self.args.out
            n=self.saved['games']
            staged = n >= STAGED_START
            stage_games = n - STAGED_START
            size = 45
            if staged:
                for stop, deck_count in ((1024, 10), (2048, 20), (4096, 30)):
                    if stage_games < stop:
                        size = deck_count
                        break
            self.saved['pool_size'] = size
            rng=random.Random(88135+n)
            self.order=[]
            while len(self.order)<len(seeds)//2:
                self.order+=rng.sample(range(1,size+1),size)


            history=sorted(d.glob('champion-????????.pt'))
            current=history[-1]
            archive=history[:-1] or [d/'base.pt']
            chosen=rng.choice(archive) if self.saved['batch']%5==4 else current
            self.focus_rank = None
            if START <= n < STAGED_START and not (d/'STOP-CURRICULUM').exists() and chosen == current:
                states = self.saved.setdefault('matchup_curricula', {})
                state = states.get(current.name)
                if state and all(value == .5 for value in state['baseline'].values()) and not state['pending']:
                    # The first batch after promotion previously initialized every matchup without data.
                    state = None
                    states.pop(current.name)
                eligible = n - int(current.stem.rsplit('-', 1)[1]) >= 768
                if state or eligible:
                    state = states.setdefault(current.name, {})
                    ranks = [entry['rank'] for entry in self.pool[1:size+1]]
                    self.focus_rank, self.order = practice_order(d, state, current.name, ranks, len(seeds)//2, rng)
                    self.focus_state = state
                    print('UC curriculum focus', n, self.focus_rank, 'cycle', state['cycle'], flush=True)
            if n >= START:
                view=dict(game=n, champion=current.name, opponent=chosen.name)
                if staged:
                    view.update(mode='staged_meta', deck_count=size, stage_games=stage_games)
                    print('Miner staged meta', n, 'decks', size, flush=True)
                if self.focus_rank is not None:
                    state=self.focus_state
                    baseline=state['baseline'][str(self.focus_rank)]
                    view.update(rank=self.focus_rank, baseline=baseline, target=target(baseline),
                                cycle=state['cycle']+1, completed=len(state['decisions']),
                                outcomes=state['values'], last=state['decisions'][-3:])
                temp=d/'curriculum-view.tmp'
                temp.write_text(json.dumps(view))
                temp.replace(d/'curriculum-view.json')
            self.replay_enabled = staged and not (d/'STOP-DEFENSE-REPLAY').exists()
            self.replay_records = (
                self.defense_replay.begin(self.saved, len(seeds)//2, rng)
                if self.replay_enabled else []
            )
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
            if self.replay_enabled:
                self.defense_replay.commit(self)
            super().commit(*args)
            n=self.saved['games']
            for champion,state in self.saved.get('matchup_curricula',{}).items():
                for cycle in state['pending']:
                    path=self.args.out/f"curriculum-{champion}-{cycle['cycle']}.json"
                    if not path.exists():path.write_text(json.dumps(dict(cycle, checkpoint=n),indent=2))
            d=self.args.out
            hits=sum(
                sum(item['reached'] for item in state['decisions'])
                + sum(item['reached'] for cycle in state['pending'] for item in cycle['matchups'])
                for state in self.saved.get('matchup_curricula',{}).values()
            )
            reviewed=d/'matchup-reviewed.json'
            previous=json.loads(reviewed.read_text())['hits'] if reviewed.exists() else 0
            due = hits - previous >= 2
            temp = d/'matchup-review-status.tmp'
            temp.write_text(json.dumps(dict(game=n, hits=hits, due=due)))
            temp.replace(d/'matchup-review-status.json')
            if due:
                self.evaluation_interval = 1
                print('Miner review due after matchup targets', n, hits, flush=True)
            if n%1024==0:
                export(self.models[0],n,self.args.out/f'trial-{n:08d}.pt')
    engine.League=UC
else:
    import drill_uc_eval as engine
    import drill3_events
    engine.events=drill3_events
    engine.report_own_tower_damage = True
engine.KEYS='wall-breakers-ev1 archer-queen skeletons-ev1 miner knight goblin-hut barbarian-barrel poison'.split()
engine.CRFORGE_DECK='Wallbreakers ArcherQueen Skeletons Miner Knight GoblinHut BarbLog Poison'.split()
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




