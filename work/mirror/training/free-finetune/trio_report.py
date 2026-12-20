"""Read-only local report, regenerated on each committed batch."""
import json,time,html
def render(root,status):
    def load(name,default):
        p=root/name
        return json.loads(p.read_text()) if p.exists() else default
    manifest=load('pool.json',{})
    order=manifest['order']
    rows={d['rank']:d for d in manifest['decks']}
    plan=load('plan.json',{'caps':{},'champion':0,'passes':{}})
    pick=load('selection.json',{})
    baseline=pick.get('winner','pending').replace('hyper-','').replace('.pt','').lstrip('0')
    champion=plan['champion'] or 'Starting policy'
    games=status.get('games',0)
    out=['''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="90">
<title>AQ Piggies | League training</title>
<style>body{margin:0;background:#0c1724;color:#f3f5f8;font:16px/1.55 system-ui}main{max-width:1020px;padding:32px 5%;margin:auto}header{display:flex;justify-content:space-between;flex-wrap:wrap;color:#84dfca;font-size:13px;letter-spacing:.09em}h1{margin:20px 0 4px;font-size:clamp(32px,6vw,60px);line-height:1.1;letter-spacing:-.05em}p,small,summary{color:#b4c4d4}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin:26px 0}article{padding:16px;background:#17283b;border-radius:8px}strong{display:block;font-size:24px;color:#91e5ce}h2{margin:30px 0 8px;font-size:22px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px 6px;border-bottom:1px solid #273748}td:first-child,td:last-child{white-space:nowrap}th{font-size:13px;color:#a7c0d8}a{color:#8ed2ff}details{margin-top:16px}summary{cursor:pointer}b{color:#f3c576}@media(max-width:580px){table{font-size:13px}td{padding:8px 3px}main{padding:18px 4%}}</style><main>''']
    out.append(f'<header><span>ROYAL HOGS &nbsp; / &nbsp; TRAINING</span><span>Updated {time.strftime("%d %b %Y  %H:%M")}</span></header><h1>AQ Piggies Fireball</h1>')
    out.append('<p>Evo Royal Hogs · Evo Archer Queen · Knight · Goblin Hut · Skeletons · Ice Spirit · Barbarian Barrel · Fireball</p>')
    total=sum(len(ids[:plan['caps'].get(g,3)]) for g,ids in order.items())
    out.append(f'<section><article>Committed games<strong>{games:,}</strong></article><article>Active decks<strong>{total} / 26</strong></article><article>Starting checkpoint<strong>{baseline}</strong></article><article>League champion<strong>{champion}</strong></article></section>')
    out.append(f'<p>Next scheduled review at {(games//5760+1)*5760:,} games. Scores below track recent joint training, with two seats per seed and half credit for draws. These scores do not measure performance against fixed opponents.</p>')
    def table(ids):
        out.append('<table><tr><th>2,400+ / 2,000+</th><th>Cards</th><th>Pairs</th><th>AQ score</th></tr>')
        for r in ids:
            d=rows[r]
            name=' · '.join(('Evo ' if c.endswith('-ev1') else 'Hero ' if c.endswith('-hero') else '')+c.removesuffix('-hero').removesuffix('-ev1').replace('-',' ').title() for c in d['cards'])
            score,n=status.get('recent',{}).get(str(r),[0,0])
            pct=f'{score/n:.1%}' if n else '—'
            out.append(f"""<tr><td><a href="https://royaleapi.com/decks/stats/{','.join(d['cards'])}">{d.get('rank2400','—')} / {d.get('rank2000','—')}</a></td><td>{html.escape(name)}</td><td>{n}</td><td>{pct}</td></tr>""")
        out.append('</table>')
    for g,ids in order.items():
        cap=plan['caps'].get(g,3)
        out.append(f'<h2>{g} &nbsp; <small>{status.get("visits",{}).get(g,0)} batches</small></h2>')
        table(ids[:cap])
        if len(ids)>cap:
            out.append('<details><summary>Later stages</summary>')
            table(ids[cap:])
            out.append('</details>')
    out.append('<details><summary>18 reserve decks, including two evaluation decks</summary>')
    table([r for r in rows if r not in sum(order.values(),[])])
    out.append('</details><p>45 unique decks from two snapshots, including the learner mirror. The columns show original RoyaleAPI rating ranks. A dash means the deck was absent from that snapshot.</p></main></html>')
    tmp=root/'report.tmp'
    tmp.write_text(''.join(out),encoding='utf8')
    tmp.replace(root/'report.html')
