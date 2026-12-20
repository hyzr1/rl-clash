"""View and control remote workers from the host computer."""
import argparse
import json
import time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("run",type=Path)
p.add_argument("action",choices=["list","pause","resume","limit"])
p.add_argument("--worker")
p.add_argument("--threads",type=int)
args=p.parse_args()
if not (args.run/"job.json").is_file():
    p.error("Select an existing job folder")
if args.action=="list":
    f=args.run/"workers.json"
    active=json.loads(f.read_text()) if f.exists() else {}
    if not active:
        print("No helper PCs have checked in.")
    for name, info in sorted(active.items()):
        age=int(time.time()-info["last"])
        state=info["state"] if age<45 else "offline"
        print(f"{name:24} {state:22} {info['device']:5} {info['threads']:2} threads   {age}s ago")
else:
    f=args.run/"control.json"
    data=json.loads(f.read_text()) if f.exists() else {}
    target=data.setdefault("workers",{}).setdefault(args.worker,{}) if args.worker else data
    if args.action=="limit":
        if not args.worker or not args.threads or not 1<=args.threads<=64:
            p.error("Supply --worker and --threads (1 to 64)")
        target["threads"]=args.threads
    else:
        target["paused"]=args.action=="pause"
    tmp=f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(f)
    print("Host allocation updated.")
