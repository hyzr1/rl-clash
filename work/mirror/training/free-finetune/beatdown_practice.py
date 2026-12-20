"""Bounded practice for a persistent Beatdown weakness, in paired games."""
def focus_beatdown(selected, active, recent, mode, turn):
    if mode not in ('both','old_counter') or len(active)<5 or len(selected)<2*len(active):
        return selected
    # One block ending at 63,360. Keep extra practice against frozen
    # opponents only, retaining normal adaptive weights in joint training.
    if mode == 'both' and 150 <= turn < 165:
        return selected
    rates={}
    for idx in active:
        h=recent.get(str(idx),[])
        if len(h)>=96:
            rates[idx]=sum(h)/len(h)
    if not rates:return selected
    target=min(rates,key=rates.get)
    if rates[target]>=.30 or max(rates.values())-rates[target]<.15:return selected
    # Extra practice mainly against a frozen opponent so only AQ learns from it.
    share=.50 if mode=='old_counter' else .33
    if rates[target]>=.20:share=.38 if mode=='old_counter' else .27
    count=round(len(selected)*share)
    if selected.count(target)>=count:return selected
    others=[idx for idx in active if idx!=target]
    # Remove the most frequent non-target first. Rotate ties between batches.
    result=list(selected)
    for step in range(count-result.count(target)):
        j=(turn+step)%len(others)
        source=max(others[j:]+others[:j],key=result.count)
        if result.count(source)<=1:break
        result[result.index(source)]=target
    return result
