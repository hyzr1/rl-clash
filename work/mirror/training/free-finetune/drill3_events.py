"""Deliver confirmed simulated card plays through the live policy event API."""
import os
import sys

def enabled():
    return os.environ.get('HOGS_CARD_EVENTS')=='1'

def ability(view,adapter,side,tick,slot):
    uid=adapter.field(view,'ability_unit')[slot]
    return dict(owner=int(side),tap=int(tick),D=int(tick)+20,kind='ability',
                x=0,y=0,cgid=5000000+uid,button=int(slot),
                previous_cd=adapter.field(view,'ability_cooldown_ms')[slot],
                previous_charges=adapter.field(view,'ability_charges')[slot])

def schedule(seat, rec):
    if not enabled():
        seat.on_own_scheduled(rec)
        return
    cmd=dict(rec)
    if seat.side==1 and rec['kind']=='play':
        cmd.update(x=18000-cmd['x'], y=32000-cmd['y'])
    seat.on_own_scheduled(cmd)
    if not hasattr(seat,'pending_sim_cards'):
        seat.pending_sim_cards=[]
    seat.pending_sim_cards.append(cmd)

def settle(pair, views, adapter):
    if not enabled():
        return
    for s,seat in enumerate(pair):
        pending=getattr(seat,'pending_sim_cards',None)
        if not pending:
            continue
        obs=views[s]
        tick=adapter.field(obs,'tick')
        for cmd in list(pending):
            if cmd['kind']=='ability':
                slot=cmd['button']
                same=adapter.field(obs,'ability_unit')[slot]+5000000==cmd['cgid']
                cooldown=adapter.field(obs,'ability_cooldown_ms')[slot]
                charges=adapter.field(obs,'ability_charges')[slot]
                confirmed=same and (cooldown>cmd['previous_cd'] or 0<=charges<cmd['previous_charges'])
                if not confirmed and tick-cmd['tap']<35:
                    continue
                pending.remove(cmd)
                seat.on_outcome(dict(cmd,status='accepted' if confirmed else 'rejected'))
                seat.counts['ability_confirmed' if confirmed else 'ability_unconfirmed']+=1
                if confirmed:
                    public={k:cmd[k] for k in ('owner','source_index','tap','D','kind','cgid','x','y')}
                    public.update(card_gid=None,pd=None)
                    # Derive caster identity only from the receiving seat's visible units.
                    caster = visible_caster(views[1-s],adapter,cmd['cgid']-5000000,1)
                    if caster:
                        public['caster_name']=caster
                    if caster=='BowlerHero':
                        pair[1-s].counts['bowler_received']+=1
                        print('Confirmed BowlerHero ability', seat.side, tick, file=sys.stderr, flush=True)
                    # Never backdate a confirmed public spend beyond the recipient's advanced clock.
                    public['D']=max(public['D'],getattr(getattr(pair[1-s],'hist',None),'t',-1))
                    pair[1-s].on_opp_command(public)
                    pair[1-s].on_outcome(dict(public,status='accepted'))
                    pair[1-s].counts['ability_received']+=1
                continue
            if tick <= cmd['D']:
                continue
            deck=adapter.field(obs,'deck')
            hand=adapter.field(obs,'hand_card')
            idx=cmd['deck_index']
            # Only publish a completed play. No hand, queue or unplayed card
            # information is passed to the opposing policy.
            accepted=deck[idx] not in hand
            if not accepted and tick-cmd['tap']<45:
                continue
            pending.remove(cmd)
            status='accepted' if accepted else 'rejected'
            seat.on_outcome(dict(cmd,status=status))
            seat.counts['sim_'+status]+=1
            if accepted:
                public={k:cmd[k] for k in ('owner','source_index','tap','D','kind','x','y')}
                public.update(card_gid=seat.deck_cards[idx]['native_gid'],pd=None)
                other=pair[1-s]
                # Never backdate a confirmed public spend beyond the recipient's advanced clock.
                public['D']=max(public['D'],getattr(getattr(other,'hist',None),'t',-1))
                other.on_opp_command(public)
                other.on_outcome(dict(public,status=status))
                other.counts['sim_public']+=1

def report(pairs):
    if not enabled():
        return
    seats=[s for pair in pairs for s in pair]
    stats={k:sum(s.counts[k] for s in seats) for k in ('sim_accepted','sim_public','sim_rejected','ability_confirmed','ability_unconfirmed','ability_received','self_check_ok','self_check_unverified')}
    stats['halted']=sum(bool(s.halted) for s in seats)
    print('Card events',stats,file=sys.stderr,flush=True)


def visible_caster(view, adapter, uid, relative):
    rows=view[adapter.schema['header_ints']:].reshape(-1,adapter.schema['entity_ints'])
    col=adapter.ent
    for row in rows[:adapter.field(view,'entity_count')]:
        if row[col['id']]==uid and row[col['side']]==relative and row[col['kind']]==1:
            idx=int(row[col['row']])
            return adapter.vocab[idx] if 0<=idx<len(adapter.vocab) else None

def siege_ids(view,adapter):
    rows=view[adapter.schema['header_ints']:].reshape(-1,adapter.schema['entity_ints'])
    col=adapter.ent
    for row in rows[:adapter.field(view,'entity_count')]:
        if row[col['side']]==1 and row[col['kind']]==3:
            idx=int(row[col['row']])
            if 0<=idx<len(adapter.vocab) and adapter.vocab[idx] in ('BowlerHero_SiegeProjectile','BowlerHero_SiegeProjectile_CloseRange'):
                yield int(row[col['id']])

def ready_bowler(view,adapter,buttons):
    for slot,uid in enumerate(adapter.field(view,'ability_unit')):
        if uid>=0 and buttons[slot] and visible_caster(view,adapter,uid,0)=='BowlerHero':
            return slot
