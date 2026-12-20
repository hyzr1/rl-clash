"""One-time training-only recovery for the MuMu 3 run."""
import json, math, shutil, time
from pathlib import Path
import torch

def permitted(review,audit):
    return (review['games']==6400 and review['promoted'] is False
            and set(audit)=={'30080','35072'}
            and all(0<=a['se'] and a['ranked_gain'] < -1.96*a['se'] for a in audit.values()))

def recover(league):
    d=league.args.out
    if league.saved['games']!=6400 or d.resolve()!=Path('work/runs/drill3').resolve():
        return
    folder=d/'review-6400'
    if any((d/name).exists() for name in ('STOP','STOP-TRAIN','DISABLE-BRANCH')) or (folder/'slim.json').exists():
        return
    if time.time()>=int((d/'end').read_text())-1800:
        return
    review=folder/'decision.json'
    if not review.exists() or not permitted(json.loads(review.read_text()),json.loads((d/'focus-audit/result.json').read_text())):
        return
    old=torch.load(d/'pre-focus-dual.pt',weights_only=True,map_location='cpu')
    assert old['state']['games']==5120 and old['pool_hash']==league.hash
    backup=d/'pre-branch-6400.pt'
    if not backup.exists():
        temp=backup.with_suffix('.partial')
        shutil.copyfile(league.path,temp)
        temp.replace(backup)
    # Keep opponent, game counters, RNG, and seed schedule. Restore the learner's matching optimizer.
    league.models[0].load_state_dict(old['weights'][0],strict=True)
    league.heads[0].load_state_dict(old['heads'][0],strict=True)
    league.optim[0].load_state_dict(old['optim'][0])
    for key in ('stats','drill_recent','recoveries','defense_pairs'):
        league.saved[key]=old['state'][key]
    league.saved['learner_branch']={'from':5120,'at':6400}
    print('Drill learner recovery 5120 at 6400, counter retained',flush=True)
