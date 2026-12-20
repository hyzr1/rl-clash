from pathlib import Path
import json,collections,statistics,re,time
d=Path(__file__).resolve().parent
def rows(name):
    f=d/name
    if not f.exists():
        return []
    result=[]
    for line in f.read_text().splitlines():
        try: result.append(json.loads(line))
        except ValueError: pass
    return result
verified=json.loads((d/'verified.json').read_text()) if (d/'verified.json').exists() else {}
live=rows('ranked.jsonl')
for row in live:
    if row['result'] is None:row['result']=verified.get(str(int(row['time'])))
for stamp in ['all',*sorted({row['model'] for row in live})]:
    c=collections.Counter(row['result'] for row in live if stamp=='all' or row['model']==stamp)
    print('Ranked',stamp,dict(wins=c[True],losses=c[False],unknown=c[None],win_pct=round(100*c[True]/(c[True]+c[False]),1) if c[True]+c[False] else None))
sim=rows('progress.jsonl')
print('Simulation',len(sim),'collected; ranks',len({r['opponent_rank'] for r in sim}),'faults',dict(collections.Counter(r['fault'] for r in sim)))
view=d/'curriculum-view.json'
if view.exists():
    v=json.loads(view.read_text())
    values=v.pop('outcomes',[])
    print('Curriculum',v,'focused games previously observed',len(values))
for f in sorted(d.glob('review-*/decision.json'),key=lambda x:x.stat().st_mtime)[-2:]:
    x=json.loads(f.read_text())
    for section in ('screen','confirmation','secondary'):
        if x.get(section):x[section].pop('by_deck',None)
    print('Review',x)

reviews = sorted(
    (folder for folder in d.glob('review-*-champion') if int(folder.name.split('-')[1]) >= 11264),
    key=lambda folder: int(folder.name.split('-')[1]),
)
for review in reviews[-2:]:
    for phase in ('screen', 'confirm'):
        folder=review/phase
        arms={arm: rows(folder/arm/'progress.jsonl') for arm in ('trial', 'current')}
        if all(data and (folder/arm/'complete').exists() for arm,data in arms.items()):
            damage = {
                arm: {(row['seed'], row['learner_seat'], row['opponent_rank']): row['own_tower_damage']
                      for row in data if 'own_tower_damage' in row}
                for arm, data in arms.items()
            }
            shared = damage['trial'].keys() & damage['current'].keys()
            if shared:
                print('Tower damage', review.name, phase, len(shared), 'matched games per arm', {
                    arm: round(statistics.mean(values[key] for key in shared), 4)
                    for arm, values in damage.items()
                }, 'mean tower-equivalents lost at finish')
