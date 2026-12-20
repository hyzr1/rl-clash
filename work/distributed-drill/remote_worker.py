"""Connect the bundled evaluator to a remote Drill broker."""
import argparse
import json
import os
import shutil
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pool

parser = argparse.ArgumentParser()
parser.add_argument("--url",required=True)
parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
parser.add_argument("--threads",type=int,default=min(os.cpu_count() or 4,64))
parser.add_argument("--idle",type=int,default=180)
args=parser.parse_args()
if not args.url.startswith("https://"):
    parser.error("The remote worker requires HTTPS")
token=os.environ.pop("DRILL_INVITE")
worker=socket.gethostname().replace(".","-")
folder=pool.ROOT/"remote-job"
folder.mkdir(exist_ok=True)
(folder/"results").mkdir(exist_ok=True)


def request(path,data=None):
    headers={"Authorization":"Bearer "+token}
    if data is not None:
        headers["Content-Type"]="application/json"
        data=json.dumps(dict(worker=worker,device=args.device,threads=args.threads,**data)).encode()
    return urllib.request.urlopen(urllib.request.Request(args.url.rstrip("/")+path,data=data,headers=headers),timeout=45)


def post(path,**data):
    with request(path,data) as response:
        return json.load(response)


def download(name):
    temporary=folder/(name+".part")
    with request("/files/"+name) as source, temporary.open("wb") as out:
        shutil.copyfileobj(source,out)
    temporary.replace(folder/name)


with request("/job") as response:
    job=json.load(response)
for name in ("candidate.pt","opponent.pt","pool45.json"):
    download(name)
local_limit=args.threads
while True:
    ready=not args.idle or pool.idle_seconds()>=args.idle
    try:
        assignment=post("/lease",state="ready" if ready else "waiting for idle")
        if assignment.get("complete"):
            print("Host benchmark complete.",flush=True)
            break
        if assignment.get("shard") is None:
            time.sleep(5)
            continue
        shard,key=assignment["shard"],assignment["key"]
        args.threads=max(1,min(local_limit,int(assignment["policy"].get("threads",local_limit))))
        stopped=threading.Event()
        finished=threading.Event()

        def keep_alive():
            while not finished.wait(8):
                try:
                    answer=post("/ping",state=f"working on {shard+1}",shard=shard,key=key)
                    if answer["policy"]["paused"]:
                        stopped.set()
                except urllib.error.HTTPError as error:
                    if error.code==409:
                        stopped.set()
                except OSError:
                    pass

        thread=threading.Thread(target=keep_alive,daemon=True)
        thread.start()
        pool.cancelled=stopped.is_set
        result=folder/"results"/f"{shard}.json"
        result.unlink(missing_ok=True)
        claim=folder/"local-claim"
        try:
            print(f"Host assigned shard {shard+1} using {args.threads} simulator threads.",flush=True)
            complete=pool.run_shard(folder,job,shard,args,claim)
            if complete:
                payload=json.loads(result.read_text())
                post("/result",state="submitted",shard=shard,key=key,rows=payload["rows"],seconds=payload["seconds"])
            else:
                post("/release",state="idle or paused",shard=shard,key=key)
        finally:
            finished.set()
            thread.join(timeout=1)
    except (urllib.error.URLError,TimeoutError,ConnectionError) as error:
        print("Host temporarily unavailable:",error,flush=True)
        time.sleep(8)
