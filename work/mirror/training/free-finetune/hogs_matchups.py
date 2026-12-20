"""Archetype quotas for fresh pairs only. Keep mirrors and replay seeds intact."""
from collections import defaultdict

TARGETS=('golem','lava-hound','bridge','electro-giant')
def archetype(keys):
    keys=[x['card_key'] if isinstance(x,dict) else x for x in keys]
    cards={x.removesuffix('-ev1').removesuffix('-hero') for x in keys}
    for name in ('golem','lava-hound','electro-giant'):
        if name in cards:
            return name
    if cards & {'battle-ram','ram-rider'}:
        return 'bridge'
    if 'skeletons' in cards and cards & {'ice-spirit','electro-spirit','fire-spirit','heal-spirit'}:
        return 'cycle'
    return 'other'

def groups(pool):
    result=defaultdict(list)
    for i,d in enumerate(pool[1:],1):
        result[archetype(d['cards'])].append(i)
    if any(not result[k] for k in (*TARGETS,'cycle')):
        raise ValueError('Incomplete specialist opponent pool')
    return result

def quota(groups,state,pair):
    # Four of twelve fresh pairs for defense, one for rapid cycle.
    slot=pair%12
    if slot>=5:
        return None
    key=(*TARGETS,'cycle')[slot]
    indices=groups[key]
    cursors=state.setdefault('focus_cursors',{})
    cursor=cursors.get(key,0)
    cursors[key]=cursor+1
    return indices[cursor%len(indices)]

class RankedRotation:
    """Weighted fair rotation. Every entry has positive weight, including older variants."""
    def __init__(self, league,worker,vector,load):
        from pathlib import Path
        import json,hashlib,math
        path=Path('work/uc-refresh')
        new=path/'new.json'
        ranking=path/'rankings.json'
        sig=hashlib.sha256(new.read_bytes()+ranking.read_bytes()).hexdigest()
        if league.saved.setdefault('uc_snapshot',sig)!=sig:
            raise ValueError('UC snapshot changed; stored replays require the original indices')
        rows=json.loads(new.read_text())['decks']
        extra=load(new,worker,vector,limit=len(rows))
        pool=league.pool+extra
        def identity(d):
            return tuple(sorted(x['card_key'] if isinstance(x,dict) else x for x in d['cards']))
        held={identity(d) for d in json.loads(Path('work/hogs-holdout.json').read_text())['decks']}
        frequency={identity(d):d['uses'] for d in json.loads(ranking.read_text())['decks']}
        keys=[identity(d) for d in pool[1:]]
        assert len(set(keys))==len(keys) and not set(keys)&held
        assert set(frequency)-held<=set(keys)
        self.groups=groups(pool)
        self.groups['egolem']=[i for i,key in enumerate(keys,1) if 'elixir-golem' in key and 'golem' not in key]
        selected=json.loads(Path('work/hogs-core.json').read_text())
        ids={d['rank']:i for i,d in enumerate(pool[1:],1)}
        self.core=[ids[d['rank']] for group in selected.values() for d in group]
        assert len(set(self.core))==len(self.core)==24
        assert all(identity(d)==identity(pool[ids[d['rank']]]) for group in selected.values() for d in group)
        self.remaining=[i for i in range(1,len(pool)) if i not in self.core]
        league.pool=pool
        print('Core league',len(self.core),'core',len(self.remaining),'rotation, dedicated mirror',flush=True)

    def pick(self,state,pair):
        import random
        # Separate cursors prevent frozen-Counter batches consuming the learner's quota.
        group='frozen' if state['batch']%10 in (1,7) else 'learning'
        cursors=state.setdefault('core_v1',{}).setdefault(group,dict(total=0,core=0,other=0))
        n=cursors['total']
        cursors['total']+=1
        use_core=((n+1)*17+10)//20 > (n*17+10)//20
        name='core' if use_core else 'other'
        options=self.core if use_core else self.remaining
        epoch,index=divmod(cursors[name],len(options))
        cursors[name]+=1
        order=options.copy()
        random.Random(f'hogs-v1-{group}-{name}-{epoch}').shuffle(order)
        return order[index]
