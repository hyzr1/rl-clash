"""Additional defensive practice. IDs above 2000 are local variants, not ladder ranks."""
from pathlib import Path
import json,hashlib

GROUPS={
    'double':(66,80,1023,2003,2004,2005),
    'egolem':(1083,17,1083,28,2012,1084),
    'golem':(2001,42,2006,68,13,1012),
    'hog':(19,36,11,25,95,60),
    'mixed':(1091,2008,2009,2010,46,1053,8,16),
}
SCHEDULE=('double',None,'egolem',None,'golem',None,'double',None,'mixed','hog')

def install(league,worker,vector,load):
    p=Path('work/aq-beatdown.json')
    signature=hashlib.sha256(p.read_bytes()).hexdigest()
    if league.saved.setdefault('beatdown_v1_hash',signature)!=signature:
        raise ValueError('Beatdown replay deck order changed')
    extra=load(p,worker,vector,limit=len(json.loads(p.read_text())['decks']))
    pool=league.pool+extra
    ids={d['rank']:i for i,d in enumerate(pool[1:],1)}
    identity=lambda d:tuple(sorted(c['card_key'] if isinstance(c,dict) else c for c in d['cards']))
    held={identity(d) for d in json.loads(Path('work/hogs-holdout.json').read_text())['decks']}
    keys={identity(d) for d in pool[1:]}
    assert len(ids)==len(keys)==len(pool)-1 and not keys&held
    assert all({'elixir-golem','golem'}<=set(identity(pool[ids[r]])) for r in GROUPS['double'])
    assert 'lightning' in identity(pool[ids[1083]])
    league.beatdown={k:tuple(ids[r] for r in ranks) for k,ranks in GROUPS.items()}
    league.pool=pool
    print('Beatdown practice active',len(extra),'new decks, Lightning rank 1083, double Golem',GROUPS['double'],flush=True)

def pick(league):
    cursor=league.saved.setdefault('beatdown_v1',{}).setdefault(league.mode,{})
    n=cursor.get('total',0)
    cursor['total']=n+1
    key=SCHEDULE[n%len(SCHEDULE)]
    if key is None:return None
    options=league.beatdown[key]
    j=cursor.get(key,0)
    cursor[key]=j+1
    return options[j%len(options)]

