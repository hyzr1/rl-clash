from digits import *
import time,io,subprocess,json,msvcrt
def glyphs(im):
    bounds=segments(im)
    if len(bounds)!=4:return []
    out=[]
    for l,r in bounds:
        m=np.array(im.convert('RGB').crop((365+l,330,365+r,366))).min(2)>145
        ys=np.nonzero(m.any(1))[0]
        if len(ys)<22 or len(ys)>31:return []
        out.append(np.array(Image.fromarray(m[ys[0]:ys[-1]+1]).resize((24,28))))
    return out
def build():
    samples={}
    for id,score in [('17976439100','1799'),('17976397088','1831'),('17976400265','1860'),('17976437188','1828'),('17976427229','1859'),(sorted(d.glob('lobby-*.png'))[54*3].stem[6:],'1794')]:
        a=glyphs(Image.open(d/f'lobby-{id}.png'))
        assert len(a)==4,id
        samples.update(zip(score,a))
    assert len(samples)==10
    np.save(u/'glyphs.npy',np.stack([samples[str(i)] for i in range(10)]))
def read(im):
    g=glyphs(im)
    if not g:return
    err=(np.stack(g)[:,None]!=templates).mean((2,3))
    if err.min(1).max()>.115:return
    return int(''.join(map(str,err.argmin(1))))
if not (u/'glyphs.npy').exists():build()
templates=np.load(u/'glyphs.npy')
if __name__=='__main__':
    if 'test' in sys.argv:
        for f in sorted(d.glob('lobby-*.png'))[-18:]:print(f.name,read(Image.open(f)))
        for num in (1999,2000,2001,2014,2029,2037,2056,2088):
            test=Image.new('RGB',(900,2000))
            for i,k in enumerate(str(num)):
                test.paste(Image.fromarray(templates[int(k)]).resize((19,27)),(380+i*22,336))
            assert read(test)==num,(num,read(test))
        sys.exit()
    lock=(u/'guard.lock').open('a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    adb=r'C:\Program Files\Netease\MuMuPlayer\nx_main\adb.exe'
    log=Path(json.loads((d/'session.json').read_text())['prefix']+'.out')
    last=None
    until=time.time()+10
    with log.open('rb') as f:
        f.seek(0,2)
        while not (d/'STOP').exists():
            s=f.read()
            if any(x in s for x in (b'Battle result:',b'Battle ended.',b'leaving the results',b'Waiting for a live')):until=time.time()+45
            if b'Battle detected' in s:until=0
            if time.time()<until:
                try:
                    img=Image.open(io.BytesIO(subprocess.check_output([adb,'-s','127.0.0.1:16480','exec-out','screencap','-p'],timeout=3)))
                    val=read(img)
                    if val and val!=last and 1000<=val<=2300:
                        last=val
                        print(time.time(),val,flush=True)
                        if val>2000:
                            (d/'STOP').touch()
                            (u/'medal-stop').write_text(str(val))
                            img.save(u/'medal-stop.png')
                            break
                except (OSError,subprocess.SubprocessError,ValueError):pass
            time.sleep(.12)
