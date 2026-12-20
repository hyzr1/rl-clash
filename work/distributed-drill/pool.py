"""Distribute paired Drill simulator evaluations through a trusted shared folder."""
import argparse
import ctypes
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UC = ROOT / "work/runs/drill3/uc"
SOURCE = ROOT / "work/mirror/training/free-finetune"
MIRROR = ROOT / "work/mirror"
LEASE_SECONDS = 600
cancelled = lambda: False


def publish(path, value):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    try:
        # On Windows, rename fails when another worker already published this shard.
        temporary.rename(path)
    except FileExistsError:
        temporary.unlink()


def create(args):
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    (run / "results").mkdir()
    (run / "claims").mkdir()
    for name, source in (("candidate.pt",args.candidate),("opponent.pt",args.opponent),("pool45.json",UC/"pool45.json")):
        shutil.copyfile(source, run/name)
    publish(run/"job.json", dict(shards=args.shards, pairs=args.pairs, seed=args.seed))
    print(f"Created {args.shards*args.pairs*2} games in {run}")


def idle_seconds():
    class LastInput(ctypes.Structure):
        _fields_ = [("size",ctypes.c_uint), ("tick",ctypes.c_uint)]
    info = LastInput(ctypes.sizeof(LastInput),0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        raise ctypes.WinError()
    return ((ctypes.windll.kernel32.GetTickCount()-info.tick)&0xffffffff)/1000


def validate(rows, first_seed, pairs, ranks):
    found = set()
    pair_rank = {}
    for row in rows:
        seed, seat, rank = row["seed"], row["learner_seat"], row["opponent_rank"]
        if (seed, seat) in found or rank not in ranks or row["fault"]!="none" or row["reward"] not in (-1,0,1):
            raise ValueError("Invalid or duplicate game result")
        found.add((seed,seat))
        if pair_rank.setdefault(seed,rank)!=rank:
            raise ValueError("Seats have different opponents")
    if found != {(seed,seat) for seed in range(first_seed,first_seed+pairs) for seat in (0,1)}:
        raise ValueError("Missing or unexpected game seeds/seats")


def run_shard(run, job, shard, args, claim):
    seed = job["seed"]+shard*job["pairs"]
    started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="drill-worker-") as tmp:
        out=Path(tmp)
        command=[sys.executable,"-u",str(SOURCE/"drill_uc.py"),"eval",
                 "--base",str(run/"candidate.pt"),"--full-finetune","--device",args.device,
                 "--threads",str(args.threads),"--torch-threads","2",
                 "--install",str(MIRROR/"crforge/env/build/install/env"),"--tables",str(MIRROR/"tables"),
                 "--out",str(out/"result"),"--evaluate-checkpoint",str(run/"candidate.pt"),
                 "--frozen-checkpoint",str(run/"opponent.pt"),"--pairs",str(job["pairs"]),
                 "--games",str(job["pairs"]*2),"--eval-seed",str(seed),
                 "--ranked-opponents",str(run/"pool45.json"),"--ranked-pool-size","45"]
        env={**os.environ,"PYTHONPATH":str(MIRROR/"crforge/python")}
        if (ROOT/"jdk").is_dir():
            env["JAVA_HOME"]=str(ROOT/"jdk")
        with (out/"worker.log").open("w",encoding="utf-8") as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                while proc.poll() is None:
                    if cancelled() or (args.idle and idle_seconds()<args.idle):
                        print("Input detected. Returning this shard for retry.",flush=True)
                        return False
                    claim.touch()
                    time.sleep(2)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=15)
        if proc.returncode:
            print((out/"worker.log").read_text(errors="replace")[-6000:],flush=True)
            raise RuntimeError(f"Evaluator failed with exit code {proc.returncode}")
        rows=[json.loads(line) for line in (out/"result/progress.jsonl").read_text().splitlines()]
    validate(rows,seed,job["pairs"],deck_ranks(run))
    publish(run/"results"/f"{shard}.json",dict(worker=socket.gethostname(), seconds=time.monotonic()-started,finished=time.time(),rows=rows))
    return True


def deck_ranks(run):
    return {d["rank"] for d in json.loads((run/"pool45.json").read_text())["decks"]}


def work(args):
    run=args.run.resolve()
    job=json.loads((run/"job.json").read_text())
    if not 4<=job["pairs"]<=64 or job["pairs"]%4 or not 1<=job["shards"]<=4096:
        raise ValueError("Unsupported evaluation size")
    while True:
        remaining=[i for i in range(job["shards"]) if not (run/"results"/f"{i}.json").exists()]
        if not remaining:
            print("All evaluation shards finished.")
            return
        if cancelled() or (args.idle and idle_seconds()<args.idle):
            time.sleep(5)
            continue
        for i in remaining:
            claim=run/"claims"/f"{i}.lease"
            try:
                with claim.open("x") as f:
                    f.write(socket.gethostname())
            except FileExistsError:
                # Owner may have gone offline. Redundant retry results are deduplicated.
                if not claim.exists() or time.time()-claim.stat().st_mtime<LEASE_SECONDS:
                    continue
                claim=run/"claims"/f"{i}-{uuid.uuid4().hex}.retry"
                claim.touch()
            try:
                print(f"Working on shard {i+1}/{job['shards']}",flush=True)
                run_shard(run,job,i,args,claim)
            finally:
                claim.unlink(missing_ok=True)
            break
        else:
            time.sleep(5)


def status(args):
    run=args.run.resolve()
    job=json.loads((run/"job.json").read_text())
    ranks=deck_ranks(run)
    by_worker={}
    all_rows=[]
    for i in range(job["shards"]):
        path=run/"results"/f"{i}.json"
        if not path.exists():
            continue
        data=json.loads(path.read_text())
        validate(data["rows"],job["seed"]+i*job["pairs"],job["pairs"],ranks)
        all_rows.extend(data["rows"])
        by_worker.setdefault(data["worker"],[]).append(data)
    print(f"{len(all_rows)}/{job['shards']*job['pairs']*2} validated games")
    times=[d for reports in by_worker.values() for d in reports]
    for name,reports in by_worker.items():
        games=sum(len(d["rows"]) for d in reports)
        print(f"{name}: {games} games, {games/sum(d['seconds'] for d in reports):.2f} games/s")
    if times:
        span=max(d["finished"] for d in times)-min(d["finished"]-d["seconds"] for d in times)
        print(f"Combined wall-clock rate: {len(all_rows)/span:.2f} games/s")
        print(f"Win rate: {statistics.mean(r['reward']==1 for r in all_rows):.1%}")
    if args.export:
        args.export.write_text("".join(json.dumps(r)+"\n" for r in all_rows),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    for name,handler in (("create",create),("work",work),("status",status)):
        p=sub.add_parser(name)
        p.add_argument("run",type=Path)
        p.set_defaults(handler=handler)
        if name=="create":
            p.add_argument("--candidate",type=Path,default=UC.parent/"live.pt")
            p.add_argument("--opponent",type=Path,default=UC.parent/"live.pt")
            p.add_argument("--shards",type=int,default=12)
            p.add_argument("--pairs",type=int,default=8)
            p.add_argument("--seed",type=int,default=721000000)
        elif name=="work":
            p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
            p.add_argument("--threads",type=int,default=4)
            p.add_argument("--idle",type=int,default=180)
        else:
            p.add_argument("--export",type=Path)
    args=parser.parse_args()
    if args.mode=="create" and (args.pairs not in range(4,65,4) or not 1<=args.shards<=4096):
        parser.error("Use 4 to 64 pairs, in multiples of four, and 1 to 4096 shards")
    if args.mode=="work" and (not 1<=args.threads<=64 or args.idle<0):
        parser.error("Use 1 to 64 simulator threads and a nonnegative idle time")
    try:
        args.handler(args)
    except KeyboardInterrupt:
        print("Worker stopped.")


if __name__=="__main__":
    main()

