"""One-row policy execution for dual PPO training."""
import math
import numpy as np
import torch
from torch.nn import functional as F
from model_core.nn.sf_net import apply_gate_bias, apply_cell_mask

def temporal_one(self,z,pos,tq,row_valid):
    # With exactly one key the attention softmax is identically one.
    if z.shape[1]!=1 or self.training:
        return self.original_forward(z,pos,tq,row_valid)
    x=z
    for block in self.blocks:
        a=block.attn
        d=x.shape[-1]
        value=F.linear(block.ln1(x),a.kv.weight[d:],a.kv.bias[d:])
        x=x+a.o(value)
        x=x+block.ffn(block.ln2(x))
    return self.ln_out(x)

def enable_one_row(model):
    import types
    time=model.temporal
    if not hasattr(time,'original_forward'):
        time.original_forward=time.forward
        time.forward=types.MethodType(temporal_one,time)

def choose(logits,legal,draw,greedy=False):
    masked=np.where(legal,logits,-np.inf)
    weights=np.exp(masked-masked.max(axis=1,keepdims=True),dtype=np.float64)
    cdf=weights.cumsum(axis=1)
    index=masked.argmax(axis=1) if greedy else (cdf<=draw[:,None]*cdf[:,-1:]).sum(axis=1)
    return index,np.log(np.maximum(weights[np.arange(len(index)),index]/cdf[:,-1],1e-8))

@torch.inference_mode()
def infer(model,rows,threats,seats,device,dtype,stack,build,masks,rng,dt,greedy=False):
    keys=[(i,int(s)) for i,s in enumerate(seats) if (i,s) in rows]
    if not keys:
        return {}
    tokens,pos=stack([rows[key]['tokens'] for key in keys],device,dtype,packed=True,host_index=True)
    batch=build(tokens,pos,torch.tensor([threats[k] for k in keys],device=device))
    row=batch['row']
    st=model.step_encoder(tokens['groups'],tokens['step_index'])
    z=model.temporal(st.z_step[:,None],row['pos'],row['tq'],row['row_valid'])[:,0]
    output=model.policy_heads(z,st,row['slot_legal'][:,0],row['ability_ready'][:,0])
    gate=output['family']
    bias=model.gate_bias_tensor(gate)
    if bias is not None:
        gate=apply_gate_bias(gate,batch['labels']['threat'][:,0],bias)
    value=model.value_heads(z,None,None)['value']
    data=torch.cat((gate,output['slot'],value[:,None],output['ability']),dim=1).float().cpu().numpy()
    ii,ss=zip(*keys)
    play_masks=masks[ii,ss]
    slots=play_masks.any(axis=2)&np.concatenate([rows[k]['tokens']['row']['slot_legal'] for k in keys]).astype(bool)
    pointers=np.stack([rows[k]['ability_ptrs'] for k in keys])
    legal=np.stack((slots.any(axis=1),(pointers>=0).any(axis=1)),axis=1)
    rates=np.exp(np.clip(data[:,1:3]-data[:,:1],-20,6))*legal
    total=rates.sum(axis=1,dtype=np.float64)
    act=-np.expm1(-total*dt)
    probs=np.column_stack((1-act,rates*(act/np.maximum(total,1e-30))[:,None]))
    draws=rng.random((3,len(keys)))
    family=(probs[:,:2].cumsum(axis=1)<=draws[0,:,None]).sum(axis=1)
    lp=np.log(np.maximum(probs[np.arange(len(keys)),family],1e-7))
    use=np.flatnonzero(family==2)
    play=np.flatnonzero(family==1)
    ability=np.zeros(len(keys),dtype=int)
    card=np.zeros_like(ability)
    cell=np.zeros_like(ability)
    if len(use):
        ptr=pointers[use]
        logits=np.take_along_axis(data[use,8:],ptr.clip(min=0),axis=1)
        ability[use],added=choose(logits,ptr>=0,draws[1,use],greedy)
        lp[use]+=added
    if len(play):
        card[play],added=choose(data[play,3:7],slots[play],draws[1,play],greedy)
        lp[play]+=added
        idx,sel=torch.as_tensor(np.stack((play,card[play])),device=device).unbind()
        mem,valid=st.mem[idx],st.mem_mask[idx]
        shared=model.cells.run_s(z[idx],mem,valid)
        logits=model.cells.run_p(shared,st.hand[idx,sel][:,None],mem,valid).squeeze(1)
        if model.cfg.cell_mask:
            logits=apply_cell_mask(logits,row['cell_mask_id'][idx,0,sel].long(),model.cell_bank)
        cell[play],added=choose(logits.float().cpu().numpy(),play_masks[play,card[play]],draws[2,play],greedy)
        lp[play]+=added
    return {keys[j]:(int(family[j]),int(card[j]),int(cell[j]),int(ability[j]),float(lp[j]),float(data[j,7]),slots[j],pointers[j])
            for j in np.flatnonzero(legal.any(axis=1))}

