"""Persistent CPU workers own their seat adapters across decisions."""
import os
import sim_card_events as events
import sys
import pickle
import subprocess
from pathlib import Path
from multiprocessing.shared_memory import SharedMemory
import numpy as np

def send(stream, value):
    pickle.dump(value,stream,protocol=5)
    stream.flush()

class Preparation:
    def __init__(self,n,vector):
        self.processes=[]
        self.pending={}
        self.shape=vector.observations.shape
        self.shm=SharedMemory(create=True,size=vector.observations.nbytes)
        self.obs=np.ndarray(self.shape,vector.observations.dtype,buffer=self.shm.buf)
        self.parts=[list(range(j,self.shape[0],n)) for j in range(n)]
        try:
            for indices in self.parts:
                p=subprocess.Popen([sys.executable,'-B',__file__],stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
                self.processes.append(p)
                send(p.stdin,(self.shm.name,self.shape,self.obs.dtype,vector.metadata,indices))
        except BaseException:
            self.close()
            raise

    def reset(self,obs,seeds,cards,opponents,pop):
        self.obs[:]=obs
        self.pending.clear()
        for p,indices in zip(self.processes,self.parts):
            send(p.stdin,('reset',[(i,seeds[i],opponents[i]['cards']) for i in indices],cards,pop))
        for p in self.processes:
            if p.stdout.read(1)!=b'R':
                raise RuntimeError("Observation worker failed to initialize")

    def schedule(self,i,side,cmd):
        self.pending[i,side]=cmd

    def prepare(self,obs,active,legal,buttons,replaying):
        self.obs[:]=obs
        active=set(active)
        for p,indices in zip(self.processes,self.parts):
            jobs=[(i,legal[i],buttons[i],i in replaying,self.pending.get((i,0)),self.pending.get((i,1))) for i in indices if i in active]
            send(p.stdin,('step',jobs))
        self.pending.clear()
        results={}
        for p in self.processes:
            results.update(pickle.load(p.stdout))
        return sorted(results.items())

    def close(self):
        for p in self.processes:
            p.stdin.close()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()
        self.obs=None
        self.shm.close()
        self.shm.unlink()

def main():
    output=sys.stdout.buffer
    sys.stdout=sys.stderr
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'local-model/code/latest/tools'))
    import env_adapter as ea
    from crforge_free_adapter import Adapter,ConversionError
    source=sys.stdin.buffer
    name,shape,dtype,metadata,indices=pickle.load(source)
    shm=SharedMemory(name=name)
    obs=np.ndarray(shape,dtype,buffer=shm.buf)
    adapter=Adapter(metadata)
    tables=ea.AdapterTables(ea.ROOT)
    seats={}
    reported=False
    while True:
        try:
            request=pickle.load(source)
        except EOFError:
            return
        if request[0]=='reset':
            if seats and not reported and events.enabled():
                events.report([(seats[i,0],seats[i,1]) for i in indices])
                reported=True
            _,specs,deck,pop=request
            for i,seed,opponent in specs:
                for s in (0,1):
                    cards=deck if s==i%2 else opponent
                    sa=ea.SeatAdapter(s,cards,tables,population=pop,level=11,variant='emu',seed=seed,
                                      name=f'e{i}s{s}',client_rules={})
                    sa.start(*adapter.raw_board(obs[i,s]))
                    seats[i,s]=sa
            output.write(b'R')
            output.flush()
            continue
        results={}
        for i,legal,buttons,replay,*commands in request[1]:
            results[i]=[]
            pair=(seats[i,0],seats[i,1])
            for side,cmd in enumerate(commands):
                if cmd is not None:
                    events.schedule(pair[side],dict(cmd,source_index=len(pair[side].own_cmds)))
            events.settle(pair,obs[i],adapter)
            for s in (0,1):
                sa=seats[i,s]
                view=obs[i,s]
                tick=adapter.field(view,'tick')
                try:
                    raw,_=adapter.raw_board(view)
                except ConversionError:
                    continue
                sa.observe(tick,raw)
                if replay or not legal[s]:
                    continue
                threat=bool(ea.WS.threat(raw,s,tables.card_cast))
                row=sa.make_row(kind=ea.FAMILY_WAIT,stratum=ea.S.STRATUM_THREAT if threat else ea.S.STRATUM_BASE,
                       weight=ea.WS.WEIGHT['threat' if threat else 'base'],threat=threat)
                sa.rows.clear()
                tokens=row['tokens']
                tr=tokens['row']
                ready=np.zeros_like(tr['ability_ready'])
                ids=tr['ent_uid'][0,:ready.shape[1]]
                pointers=np.full(len(buttons[s]),-1,dtype=np.int64)
                for button,unit in enumerate(adapter.field(view,'ability_unit')):
                    if unit<0:
                        continue
                    found=np.flatnonzero(ids==unit+5000000)
                    if not found.size:
                        continue
                    k=int(found[0])
                    feat=tokens['groups']['ENTITY']['feat']
                    feat[0,k,ea.S.ENTITY.column('ability_capable')]=1
                    feat[0,k,ea.S.ENTITY.column('ability_ready')]=buttons[s,button]
                    if buttons[s,button]:
                        pointers[button]=k
                        ready[0,k]=True
                fields={k:tr[k] for k in ('slot_legal','cell_mask_id','pos')}
                fields['ability_ready']=ready
                r=dict(tokens=dict(groups=tokens['groups'],row=fields),
                       row=dict(hand_deck=row['row']['hand_deck']),ability_ptrs=pointers)
                results[i].append((s,tick,r,int(threat),True))
        send(output,results)

if __name__=='__main__':
    main()
