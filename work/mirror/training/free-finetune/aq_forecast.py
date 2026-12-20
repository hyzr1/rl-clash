"""Pre-update auxiliary diagnostics. Read only the first shuffled microbatch."""
import torch


@torch.no_grad()
def forecast_metrics(head, hidden, labels, cards, prior=None):
    hand, upcoming, _, scalar = head(hidden.float()).split([cards, cards+1, 101, 3], dim=1)
    target = labels[:, 4].long()
    has_next = target < cards
    top_four = hand.topk(4, dim=1).indices
    hits = (top_four[:, :, None] == labels[:, None, :4]).any(dim=2)
    controls = {}
    if prior:
        # Highest deck frequencies in the original 100-deck training pool.
        ids = labels.new_tensor(prior)
        controls = dict(pool_next_correct=int(((target == prior[0]) & has_next).sum()),
                        pool_hand_hits=int((ids[None,:,None] == labels[:,None,:4]).any(dim=2).sum()),
                        five_abs_sum=round(float(10 * (0.5-labels[:,6]).abs().sum()),4))
    return dict(**controls, rows=len(labels), next_rows=int(has_next.sum()),
                next_correct=int(((upcoming.argmax(1) == target) & has_next).sum()),
                hand_hits=int(hits.sum()),
                elixir_abs_sum=round(float(10 * (scalar[:, 0].sigmoid()-labels[:, 6]).abs().sum()), 4))
