"""Invite-only HTTP broker. Expose loopback using the HTTPS tunnel."""
import argparse
import hmac
import json
import re
import shutil
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pool import deck_ranks, publish, validate

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--port", type=int, default=18742)
parser.add_argument("--token-file", type=Path, required=True)
args = parser.parse_args()
run = args.run.resolve()
token = args.token_file.read_text().strip()
if len(token) < 32:
    raise ValueError("Invite token must have at least 32 characters")
job = json.loads((run/"job.json").read_text())
ranks = deck_ranks(run)
lock = threading.RLock()
clients = {}
leases = {}
allowed = {"candidate.pt", "opponent.pt", "pool45.json"}
control = run/"control.json"


def settings(worker):
    data = json.loads(control.read_text()) if control.exists() else {}
    return {"paused": data.get("paused", False), **data.get("workers", {}).get(worker, {})}


class Broker(BaseHTTPRequestHandler):
    def log_message(self, format, *values):
        return

    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authenticate(self):
        supplied = self.headers.get("Authorization", "")
        if hmac.compare_digest(supplied, "Bearer " + token):
            return True
        self.reply(401, {"error": "Invite required"})
        return False

    def do_GET(self):
        if not self.authenticate():
            return
        if self.path == "/runtime":
            return self.runtime_chunk()
        name = self.path.removeprefix("/files/")
        if self.path == "/job":
            return self.reply(200, job)
        if name not in allowed:
            return self.reply(404, {"error": "Unknown resource"})
        path = run/name
        with path.open("rb") as stream:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            shutil.copyfileobj(stream, self.wfile)

    def runtime_chunk(self):
        archive = Path(__file__).with_name("runtime-pack.zip")
        if not archive.is_file():
            return self.reply(503, {"error": "Runtime package is still preparing"})
        match = re.fullmatch(r"bytes=([0-9]+)-([0-9]+)", self.headers.get("Range", ""))
        if not match:
            return self.reply(416, {"error": "Byte range required"})
        start, end = map(int, match.groups())
        size = archive.stat().st_size
        if start >= size or end < start or end-start+1 > 16*1024**2:
            return self.reply(416, {"error": "Invalid range"})
        end = min(end, size-1)
        with archive.open("rb") as stream:
            stream.seek(start)
            block = stream.read(end-start+1)
        self.send_response(206)
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(len(block)))
        self.end_headers()
        self.wfile.write(block)

    def do_POST(self):
        if not self.authenticate():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 262144:
                return self.reply(413, {"error": "Request too large"})
            body = json.loads(self.rfile.read(length))
            worker = body["worker"]
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", worker):
                raise ValueError("Invalid worker ID")
            with lock:
                self.handle_job(worker, body)
        except (KeyError, ValueError, TypeError, OSError) as error:
            self.reply(400, {"error": str(error)})

    def handle_job(self, worker, body):
        if self.path not in ("/lease", "/ping", "/release", "/result"):
            return self.reply(404, {"error": "Unknown resource"})
        now = time.time()
        for shard, lease in list(leases.items()):
            if lease["expires"] < now:
                del leases[shard]
        policy = settings(worker)
        clients[worker] = dict(last=now, state=str(body.get("state",""))[:40],
                               threads=int(body.get("threads",0)), device=str(body.get("device",""))[:12])
        temporary = run/"workers.tmp"
        temporary.write_text(json.dumps(clients,indent=2))
        temporary.replace(run/"workers.json")
        if self.path == "/lease":
            if not policy["paused"] and body.get("state") == "ready":
                for shard in range(job["shards"]):
                    if shard not in leases and not (run/"results"/f"{shard}.json").exists():
                        key = uuid.uuid4().hex
                        leases[shard] = dict(key=key, worker=worker, expires=now+180)
                        return self.reply(200, dict(shard=shard, key=key, policy=policy))
            return self.reply(200, dict(policy=policy, shard=None, complete=all(
                (run/"results"/f"{index}.json").exists() for index in range(job["shards"]))))
        shard = body["shard"]
        lease = leases.get(shard)
        if not lease or lease["worker"] != worker or lease["key"] != body["key"]:
            return self.reply(409, {"error": "Lease expired"})
        if self.path == "/ping":
            lease["expires"] = now+180
        elif self.path == "/result":
            rows = body["rows"]
            validate(rows,job["seed"]+shard*job["pairs"],job["pairs"],ranks)
            publish(run/"results"/f"{shard}.json",dict(worker=worker,seconds=max(.01,float(body["seconds"])),finished=now,rows=rows))
            del leases[shard]
        else:
            del leases[shard]
        self.reply(200, dict(policy=policy))


ThreadingHTTPServer(("127.0.0.1",args.port),Broker).serve_forever()
