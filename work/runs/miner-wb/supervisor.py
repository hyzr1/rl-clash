from pathlib import Path
import time,json,math,statistics as st,sys,os,re,subprocess,shutil,ctypes,msvcrt
d=Path('work/runs/miner-wb')
cmd=(d/'args.txt').read_text().split()
ranks={i['rank'] for i in json.loads((d/'pool45.json').read_text())['decks']}
assert len(ranks)==45
def check():
    if (d/'STOP-TRAIN').exists():raise SystemExit
def save(path,value):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)
def copy(src,path):
    tmp=path.with_suffix('.pending')
    shutil.copyfile(src,tmp)
    tmp.replace(path)
def games():
    import torch
    path=d/'dual-latest.pt'
    return torch.load(path,map_location='meta',weights_only=True,mmap=True)['state']['games'] if path.exists() else 0
def run(args,path):
    check()
    with path.open('a') as log:
        p=subprocess.Popen([sys.executable,*args],stdout=log,stderr=subprocess.STDOUT)
        print(time.ctime(),p.pid,path,flush=True)
        code=p.wait()
    check()
    return code
def evaluate(folder,checkpoint,pilot,seed,n):
    folder.mkdir(parents=True,exist_ok=True)
    f=folder/'progress.jsonl'
    if not (folder/'complete').exists():
        if f.exists():f.rename(folder/f'partial-{time.time_ns()}.jsonl')
        args=[*cmd[:2],'eval',*cmd[3:cmd.index('--prep-threads')],'--out',str(folder),'--evaluate-checkpoint',str(checkpoint),'--frozen-checkpoint',str(pilot),'--pairs','48','--games',str(n),'--eval-seed',str(seed),'--ranked-opponents',str(d/'pool45.json'),'--ranked-pool-size','45']
        if run(args,folder/'eval.log'):raise RuntimeError(folder)
    rows=list(map(json.loads,f.read_text().splitlines()))
    assert len(rows)==n and {r['opponent_rank'] for r in rows}==ranks
    assert all(r['fault']=='none' and r['tick']<6400 and r['reward'] in [-1,0,1] for r in rows)
    result={(r['seed'],r['opponent_rank'],r['learner_seat']):(1+r['reward'])/2 for r in rows}
    assert len(result)==n and len({s for s,k,i in result})==n//2
    (folder/'complete').touch()
    return result
def compare(a,b):
    assert a.keys()==b.keys()
    diffs=[st.mean(a[s,k,j]-b[s,k,j] for j in [0,1]) for s,k,i in a if i==0]
    assert len(diffs)*2==len(a)
    by_deck = {}
    for rank in sorted({key[1] for key in a}):
        keys = [key for key in a if key[1] == rank]
        by_deck[rank] = dict(games=len(keys), gain=st.mean(a[key]-b[key] for key in keys))
    return dict(games=len(a),candidate=st.mean(a.values()),incumbent=st.mean(b.values()),
                gain=st.mean(diffs),se=st.stdev(diffs)/math.sqrt(len(diffs)),by_deck=by_deck)
def passes(x):
    return x['gain']>0
def review(n):
    folder=d/f'review-{n}-champion'
    folder.mkdir(exist_ok=True)
    decision=folder/'decision.json'
    trial=d/f'trial-{n:08d}.pt'
    if not trial.exists():
        import torch
        payload=torch.load(d/'base.pt',map_location='cpu',weights_only=True)
        state=torch.load(d/'dual-latest.pt',map_location='cpu',weights_only=True,mmap=True)
        assert state['state']['games']==n
        payload.update(model_ema=state['weights'][0],games=n)
        torch.save(payload,trial)
    if not decision.exists():
        champ=sorted(d.glob('champion-????????.pt'))[-1]
        def pair(label,pilot,count,offset):
            return compare(*(evaluate(folder/label/name,c,pilot,offset+n,count) for name,c in [('trial',trial),('current',champ)]))
        force_confirm=(folder/'force-confirm').exists()
        screen=None if force_confirm else pair('screen',champ,96,830000000)
        record=dict(games=n,champion=champ.name,screen=screen,promoted=False,confirmation_opponent=champ.name)
        if force_confirm or screen['gain']>0:
            confirmation=pair('confirm',champ,192,850000000)
            record.update(confirmation=confirmation,promoted=passes(confirmation))
            if record['promoted']:
                pilot=Path('work/runs/dual-60288/counter-00045056.pt')
                record['secondary']=pair('secondary',pilot,96,870000000)
        check()
        save(decision,record)
        print({k: {i:v for i,v in a.items() if i!='by_deck'} if isinstance(a,dict) else a for k,a in record.items()},flush=True)
    record=json.loads(decision.read_text())
    if record['promoted'] and not (folder/'deployed.json').exists():
        check()
        copy(trial,d/f'champion-{n:08d}.pt')
        copy(trial,d/'live.pt')
        save(folder/'deployed.json',dict(stamp=(d/'live.pt').stat().st_mtime_ns))
def speed():
    rates={64:[],128:[]}
    for f in d.glob('train-*.log'):
        k=128 if '-p128' in f.name else 64
        rates[k].extend(map(float,re.findall(r'([0-9.]+) games/s',f.read_text(errors='replace'))))
    if (d/'small').exists():return 64
    if not rates[128]:return 128
    if not rates[64]:return 64
    return 128 if st.median(rates[128])>st.median(rates[64])*1.05 else 64
def alive(pid):
    h=ctypes.windll.kernel32.OpenProcess(0x100000,False,pid)
    if not h:return False
    try:return ctypes.windll.kernel32.WaitForSingleObject(h,0)==258
    finally:ctypes.windll.kernel32.CloseHandle(h)
def main():
    lock=(d/'league.lock').open('a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    print('Following first trainer',flush=True)
    while alive(int((d/'first.pid').read_text())):
        check()
        time.sleep(4)
    while True:
        check()
        n=games()
        milestone=d/'matchup-review-status.json'
        status=json.loads(milestone.read_text()) if milestone.exists() else {}
        current=status.get('game')==n
        if n and (n%1024==0 or (current and status['due'])):
            review(n)
            if current:
                save(d/'matchup-reviewed.json',dict(hits=status['hits']))
        args=cmd.copy()
        count=1024-n%1024
        pairs=speed() if count%256==0 else 64
        args[args.index('--pairs')+1]=str(pairs)
        args[args.index('--games')+1]=str(count)
        if (d/'strict').exists():args.remove('--tf32')
        path=d/f'train-{n}-p{pairs}.log'
        code=run(args,path)
        if code==73 and '--tf32' in args:
            (d/'strict').touch()
            continue
        if code and pairs==128 and 'out of memory' in path.read_text().lower():
            (d/'small').touch()
            continue
        if code or games()<=n:raise RuntimeError((path,code))
if __name__=='__main__':main()

