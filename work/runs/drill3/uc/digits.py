import sys
from pathlib import Path
u=Path(__file__).resolve().parent
sys.path.insert(0,str(u/'vision'))
import numpy as np
from PIL import Image
d=u.parent
def segments(im):
    a=np.array(im.convert('RGB').crop((365,330,492,366))).min(2)>145
    cols=a.any(0)
    edges=np.flatnonzero(np.diff(np.r_[False,cols,False])).reshape(-1,2)
    return [(l,r) for l,r in edges if r-l>=4]
if __name__=='__main__':
    fs=sorted(d.glob('lobby-*.png'))[-66:]
    grid=Image.new('RGB',(600,((len(fs)+4)//5)*42))
    for i,f in enumerate(fs):
        im=Image.open(f)
        grid.paste(im.crop((365,327,485,369)),(i%5*120,i//5*42))
        if i>49:print(i,f.name,segments(im))
    grid.save(u/'ratings.png')
