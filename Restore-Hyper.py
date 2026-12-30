import hashlib
import json
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
backup = root / "recovery"
manifest = json.loads((backup / "manifest.json").read_text())
verify = "--verify" in sys.argv
for name, (expected, parts) in manifest.items():
    target = root / name
    if verify:
        target = root.parent / name
    if target.exists():
        with target.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() == expected:
                if verify:
                    continue
                continue
        raise SystemExit(f"Existing file differs: {name}")
    if verify:
        raise SystemExit(f"Missing original: {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".partial")
    with temp.open("wb") as dst:
        for part in parts:
            with (backup / part).open("rb") as src:
                shutil.copyfileobj(src, dst)
    with temp.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise SystemExit(f"Corrupt backup: {name}")
    temp.replace(target)
print(f"Verified {len(manifest)} files")
