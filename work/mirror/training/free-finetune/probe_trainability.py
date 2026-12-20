"""Check Free-network gradients on a synthetic observation; does not train or save weights."""
import os
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'local-model'
os.environ['SF_ROOT'] = str(PACKAGE)
sys.path.insert(0, str(PACKAGE / 'console'))
import sf_worker

def main():
    torch.set_num_threads(2)
    model_file = next((ROOT / 'appdata' / 'local-model' / 'model').glob('517176ed7949297c798b8bb8.bin'))
    worker = sf_worker.Worker()
    info = worker.load(str(model_file))
    positions = ((9000, 3000), (3500, 6500), (14500, 6500), (9000, 29000), (3500, 25500), (14500, 25500))
    towers = []
    for index, (x, y) in enumerate(positions):
        king = index % 3 == 0
        towers.append(dict(id=5000000 + index, owner=index // 3, asset_id=0,
            name='KingTower' if king else 'PrincessTower', hp=4800 if king else 3052,
            max_hp=4800 if king else 3052, x=x, y=y, px=x, py=y, z=0, pz=0, level=11,
            play_index=-1, state=0, deploy_left_ms=0, heading=[0, 256 if index < 3 else -256],
            ab_busy=0, ab_lock=0, uflags=0))
    players = [dict(owner=i, hand=[0, 1, 2, 3], queue=[4, 5, 6, 7], elixir_fixed=60000,
                    ab_slots=[], ab_block_mask=0) for i in range(2)]
    raw = dict(tick=100, entities=towers, players=players)
    deck = ['knight', 'archers', 'giant', 'goblins', 'fireball', 'cannon', 'minions', 'ice-spirit']
    worker.start(0, deck, 11, 1, raw, 42)
    seat = worker.seat
    seat.observe(100, sf_worker.EA.client_raw(raw, tracker=False))
    tokens = seat.make_row()['tokens']
    def t(v): return torch.from_numpy(np.ascontiguousarray(v)).unsqueeze(1)
    groups = {name: {k: t(v) for k, v in group.items()} for name, group in tokens['groups'].items()}
    row = {k: t(v) for k, v in tokens['row'].items()}
    row['row_valid'] = torch.ones((1, 1), dtype=torch.bool)
    row['tq'] = torch.tensor([[100]], dtype=torch.long)
    model = worker.model
    model.train()
    out = model({'groups': groups, 'row': row}, with_aux=False)
    # An artificial PLAY label verifies backpropagation only; no training claim.
    loss = torch.nn.functional.cross_entropy(out['family'], torch.tensor([1]))
    loss.backward()
    count = sum(p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().max() > 0)
                for p in model.parameters())
    if not count or not torch.isfinite(loss):
        raise RuntimeError('Backward pass produced no usable gradients')
    print(f"Synthetic backward pass succeeded: {info['parameters']:,} parameters, {count} tensors with gradients, loss {loss.item():.4f}")
    print('No optimizer step was made and no model file was modified.')

if __name__ == '__main__': main()
