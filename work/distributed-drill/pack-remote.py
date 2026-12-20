from pathlib import Path
import zipfile
here=Path(__file__).resolve().parent
root=here/"Drill Worker Bundle"
temp=here/"runtime-pack.partial"
with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED) as z:
    for name in ("runtime","jdk","work"):
        for f in (root/name).rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f,f.relative_to(root).as_posix())
temp.replace(here/"runtime-pack.zip")
