import json,collections
from pathlib import Path
d=Path(__file__).parent
rows=json.loads((d/'all.json').read_text())['decks']
assert len(rows)==len({tuple(sorted(i['cards'])) for i in rows})==45
assert sum('rank2000' in x for x in rows)==sum('rank2400' in x for x in rows)==30
order=[]
for counts in [(5,3,2),(11,5,4),(18,6,6),(29,8,8)]:
    for g,n in zip(['Cycle','Beatdown','Bridge spam'],counts):
        while sum(x['group']==g for x in order)<n:
            def score(x):
                c=set(x['cards'])
                return (max([len(c.intersection(y['cards'])) for y in order] or [0]),min(x.get('rank2000',99),x.get('rank2400',99)))
            order.append(min((x for x in rows if x not in order and x['group']==g),key=score))
    print(len(order),collections.Counter(x['group'] for x in order))
    (d/f'pool{len(order)}.json').write_text(json.dumps(dict(decks=order),indent=2))
