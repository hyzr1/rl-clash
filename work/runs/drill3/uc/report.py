from pathlib import Path
import json,time,collections,re,statistics as st
d=Path(__file__).resolve().parent
p=d.parent
rows=[]
for l in (d/'progress.jsonl').read_text().splitlines():
    try: rows.append(json.loads(l))
    except ValueError:pass
ranks=[x['rank'] for x in json.loads((d/'pool45.json').read_text())['decks']]
for name,g in [('all',rows),('last1024',rows[-1024:])]:
    print(name,len(g),'age',int(time.time()-(d/'progress.jsonl').stat().st_mtime),'faults',sum(r['fault']!='none' for r in g),'ranks',len(set(r['opponent_rank'] for r in g)))
    if name=='last1024':
        for opp in sorted(set(r['old'] for r in g)):
            y=[i['reward'] for i in g if i['old']==opp]
            print(opp,len(y),round(100*y.count(1)/len(y),1),'%')
for i in rows:
    assert i['opponent_rank'] in ranks[:(10,20,30,45)[min(3,(i['game']-1)//2048)]] and i['mode']=='old_counter'
for f in sorted(d.glob('train-*.log'),key=lambda p:p.stat().st_mtime)[-3:]:
    s=f.read_text(errors='replace')
    rates=list(map(float,re.findall(r'([0-9.]+) games/s',s)))
    print(f.name,len(rates),'median GPS',st.median(rates) if rates else None,'age',int(time.time()-f.stat().st_mtime))
for f in sorted(d.glob('review-*/decision.json'),key=lambda p:p.stat().st_mtime)[-3:]:print(f.read_text().replace('\n',''))
print('Medal stop', (d/'medal-stop').read_text() if (d/'medal-stop').exists() else 'no')
print('Medal reads',(d/'guard.log').read_text().splitlines()[-5:])
print('Live stamp',(p/'live.pt').stat().st_mtime_ns)
print('Champions',[f.name for f in d.glob('champion-????????.pt')])
from collections import Counter
live=[]
verified=json.loads((p/'verified.json').read_text())
for l in (p/'ranked.jsonl').read_text().splitlines():
    try:x=json.loads(l)
    except ValueError:continue
    if x['time']<1797644094:continue
    if x['result'] is None:x['result']=verified.get(str(int(x['time'])))
    live.append(x)
for stamp in sorted(set(x['model'] for x in live)):
    c=Counter(x['result'] for x in live if x['model']==stamp)
    print('Live since UC start',stamp,'W/L/?',c[True],c[False],c[None])
records=[json.loads(f.read_text()) for f in sorted(d.glob('review-*/decision.json'),key=lambda p:p.stat().st_mtime)]
if len(records)>=3 and not any(a['promoted'] for a in records[-3:]):
    print('Check progress: no promotion in three consecutive reviews. Inspect paired scores before changing training.')
for f in [d/'supervisor.err',d/'guard.err']:
    if f.exists() and f.stat().st_size:print(f.name,f.read_text(errors='replace')[-350:])
