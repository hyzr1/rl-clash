import hashlib, itertools, json, os, shutil, subprocess, sys
from pathlib import Path

root = Path.cwd()
run = root / 'work/runs/uc-fp32-overnight'
out = root / 'work/runs/logbait-round-robin'
out.mkdir(exist_ok=True)
trainer = root / 'work/mirror/training/free-finetune/crforge_timing_rl.py'
models = {
    'Bait-16960': root/'work/checkpoints/bait-league-16960.pt',
    'Mirror-14144': root/'work/checkpoints/mirror-14144.pt',
}
for games in (1536, 4992, 14592, 24192):
    (models[f'FP32-{games}'],) = run.glob(f'promotion-0000-{games:09d}-*/candidate.pt')

manifest = {}
for name, path in models.items():
    with path.open('rb') as stream:
        manifest[name] = {'path': str(path), 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
(out/'models.json').write_text(json.dumps(manifest,indent=2))

def fixtures():
    for (left, base), (right, candidate) in itertools.combinations(models.items(), 2):
        yield left, base, right, candidate

def run_fixture(left, base, right, candidate, count, seed):
    folder = out / f'{left}_vs_{right}_{seed}'
    args = [sys.executable,'-u',str(trainer),'--base',str(base),'--evaluate-checkpoint',str(candidate),
            '--install','work/mirror/crforge/env/build/install/env','--tables','work/mirror/tables',
            '--out',str(folder),'--device','cuda','--full-finetune','--pairs',str(count//2),
            '--games',str(count),'--eval-seed',str(seed),'--threads','4','--torch-threads','1','--prep-threads','1']
    print(f'Playing {left} vs {right}: {count} games, seed {seed}',flush=True)
    if not (folder/'progress.jsonl').is_file():
        subprocess.run(args,check=True)
    rows = [json.loads(line) for line in (folder/'progress.jsonl').read_text().splitlines()]
    if len(rows)!=count or any(row['fault'] != 'none' or row['tick'] >= 6400 for row in rows):
        raise ValueError(f'Incomplete or faulted benchmark: {folder}')
    return sum(r['reward']<0 for r in rows),sum(r['reward']>0 for r in rows),sum(r['reward']==0 for r in rows)

scores = {}
for left, base, right, candidate in fixtures():
    scores[left,right] = run_fixture(left,base,right,candidate,20,872401)
    print(f'RESULT {left} vs {right}: {scores[left,right]}',flush=True)

def publish(stage):
    table = [{'left': a, 'right': b, 'left_wins': w, 'right_wins': l, 'draws': d}
             for (a,b),(w,l,d) in scores.items()]
    leaders = [name for name in models if all(
        (w>l if a==name else l>w) for (a,b),(w,l,d) in scores.items() if name in (a,b))]
    (out/'results.json').write_text(json.dumps({'stage':stage,'outright_head_to_head_leaders':leaders,'matches':table},indent=2))
    return leaders

leaders = publish('20 games per pair')
if leaders:
    lead = leaders[0]
    for left, base, right, candidate in fixtures():
        if lead not in (left,right):
            continue
        extra = run_fixture(left,base,right,candidate,40,872501)
        scores[left,right] = tuple(a+b for a,b in zip(scores[left,right],extra))
        print(f'CONFIRM {left} vs {right}: {scores[left,right]}',flush=True)
    publish('60 games per finalist pairing')
