from digits import *
fs=sorted(d.glob('lobby-*.png'))[:220:3]
grid=Image.new('RGB',(600,((len(fs)+4)//5)*42))
for i,f in enumerate(fs):
    grid.paste(Image.open(f).crop((365,327,485,369)),(i%5*120,i//5*42))
grid.save(u/'past.png')
