"""Stage PPO minibatches in pinned host memory with one transfer per dtype."""
from collections import defaultdict
import torch

class HostBatch:
    def __init__(self, batch):
        groups=defaultdict(list)
        self.layout=[]
        def visit(item,path):
            if isinstance(item,dict):
                for key,val in item.items():
                    visit(val,path+(key,))
            elif isinstance(item,torch.Tensor):
                groups[item.dtype].append((path,item))
            else:
                self.layout.append((path,item))
        visit(batch,())
        self.buffers=[]
        for entries in groups.values():
            data=torch.cat([v.reshape(-1) for _,v in entries])
            self.buffers.append((data.pin_memory(),[(path,v.shape,v.numel()) for path,v in entries]))

    def upload(self,device):
        batch={}
        def put(path,val):
            node=batch
            for key in path[:-1]:
                node=node.setdefault(key,{})
            node[path[-1]]=val
        for path,val in self.layout:
            put(path,val)
        for buf,views in self.buffers:
            block=buf.to(device,non_blocking=True)
            offset=0
            for path,shape,size in views:
                put(path,block[offset:offset+size].view(shape))
                offset+=size
        return batch
