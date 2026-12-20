"""Late defense for MuMu 2 AQ Z. No additional model calls."""
def protect(seat,t,raw,row,tok,out,act,blocked):
    from model_core.nn import schema_sfnet_v1 as S
    from model_core.nn.sf_net import MASK_FILL
    end=3600 if t<=3600 else 6000
    if not 25<=end-t<=200 or getattr(seat,'protected_end',None)==end:
        return
    if seat.halted or int(act['family'][0])!=S.FAMILY_WAIT or blocked or seat.hist.own_pending(t):
        seat.pressure_wait=None
        return
    if not raw or len(seat.tower_ids)!=6:
        return
    units=[u for u in raw['entities'] if (u.get('hp') or 0)>0]
    towers=[u for u in units if u['id'] in seat.tower_ids]
    own=[u for u in towers if u['owner']==seat.side]
    opp=[u for u in towers if u['owner']==1-seat.side]
    if not own or not opp or len(own)<len(opp):return
    if len(own)==len(opp) and (end==3600 or min(u['hp'] for u in own)<=min(u['hp'] for u in opp)):return
    risks=[]
    for u in units:
        if u['owner']!=1-seat.side or u['id'] in seat.tower_ids or u.get('deploy_left_ms',0)>0:continue
        if u['id']//1000000!=5:continue
        for tower in own:
            d=(tower['x']-u['x'])**2+(tower['y']-u['y'])**2
            if d<=6500**2:risks.append((d,u['id'],tower['id'],u))
    if not risks:
        seat.pressure_wait=None
        return
    _,uid,tid,u=min(risks,key=lambda obj:obj[:3])
    prev=getattr(seat,'pressure_wait',None)
    seat.pressure_wait=(t,uid,tid)
    if not prev or prev[1:]!=(uid,tid) or not 0<t-prev[0]<=20:return
    # Only advance a defense the policy itself selected conditionally on playing.
    slot=int(act['slot'][0])
    if not tok['row']['slot_legal'][0,slot] or not seat.client_play_ok(row,slot,t):return
    idx=int(row['row']['hand_deck'][0][slot])
    if not 0<=idx<len(seat.deck_cards):return
    if seat.deck_cards[idx]['card_key'] not in ('knight','goblin-hut','archer-queen-ev1','skeletons','ice-spirit','barbarian-barrel'):return
    cell=int(act['cell'][0])
    if not 0<=cell<S.N_CELLS or not float(out['cells'][0,slot,cell])>MASK_FILL/2:return
    if not S.cell_mask_bank()[int(tok['row']['cell_mask_id'][0,slot]),cell]:return
    x,y=(cell%18)*1000+500,(cell//18)*1000+500
    if y>=16000:return
    if seat.side:x,y=18000-x,32000-y
    if (x-u['x'])**2+(y-u['y'])**2>6500**2:return
    act['family'][0]=S.FAMILY_PLAY
    seat.protected_end=end
    seat.counts['aq_late_defense']+=1
