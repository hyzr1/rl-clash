from __future__ import annotations
try:
    import fcntl
except ImportError:
    fcntl = None
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
import numpy as np

def load_arrays(path: Path, sha256: str):
    cache = path.parent / f'{path.stem}_arrays_{sha256[:16]}'
    lock = path.parent / f'.{path.stem}_arrays.lock'
    with lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        marker = cache / 'source.json'
        if not marker.exists():
            with tempfile.TemporaryDirectory(prefix=f'.{path.stem}-arrays-', dir=path.parent) as tmp:
                folder = Path(tmp)
                sizes = {}
                with zipfile.ZipFile(path) as archive:
                    for member in archive.infolist():
                        name = member.filename
                        if not name.endswith('.npy') or Path(name).name != name:
                            raise ValueError(f'{path}: unexpected NPZ member {name!r}')
                        with archive.open(member) as source, (folder / name).open('wb') as target:
                            shutil.copyfileobj(source, target, 1 << 20)
                        sizes[name] = member.file_size
                (folder / 'source.json').write_text(json.dumps({'npz_sha256': sha256, 'sizes': sizes}))
                folder.rename(cache)
        doc = json.loads(marker.read_text())
        if doc['npz_sha256'] != sha256:
            raise ValueError(f'{cache}: source hash differs')
        arrays = {}
        for name, size in doc['sizes'].items():
            member = cache / name
            if member.stat().st_size != size:
                raise ValueError(f'{member}: cached array size differs')
            arrays[name[:-4]] = np.load(member, mmap_mode='r', allow_pickle=False)
    return arrays
