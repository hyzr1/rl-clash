"""Drill only. Reward signals are never fed to the policy."""
import math

def potential(hp, crowns, bank):
    # Only a temporary lead. Bound even in three-crown or recovery positions.
    return .16*math.tanh(hp) + .10*math.tanh(crowns) + max(-.03,min(.03,bank))

def settle(seq, outcome):
    if not seq:
        return
    if outcome not in (-1,0,1):
        raise ValueError(outcome)
    initial=seq[0]['phi']
    following=0.
    for item in reversed(seq):
        current=item.pop('phi')
        item['reward']=following-current
        following=current
    seq[-1]['reward']+=outcome
    total=math.fsum(x['reward'] for x in seq)
    if not math.isclose(total+initial,outcome,abs_tol=1e-8):
        raise ArithmeticError((total,initial,outcome))
