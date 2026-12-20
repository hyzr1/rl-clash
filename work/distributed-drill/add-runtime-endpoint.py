from pathlib import Path
base=Path("work/distributed-drill")
f=base/"broker.py"
s=f.read_text()
s=s.replace('        name = self.path.removeprefix("/files/")','''        if self.path == "/runtime":
            return self.runtime_chunk()
        name = self.path.removeprefix("/files/")''')
a=s.index('    def do_POST(self):')
s=s[:a]+'''    def runtime_chunk(self):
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

'''+s[a:]
compile(s,str(f),"exec")
f.write_text(s)
