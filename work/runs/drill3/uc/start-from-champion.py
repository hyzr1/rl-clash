from pathlib import Path
p=Path("work/mirror/training/free-finetune/drill_uc.py")
s=p.read_text()
s=s.replace("from hogs_defense import DefensePractice","from hogs_defense import DefensePractice\n    from uc_matchup_curriculum import START, practice_order, target")
s=s.replace("            a=args[-1]",'''            d=self.args.out
            if n == START and not (d/'STOP-CURRICULUM').exists():
                import shutil
                backup=d/'pre-curriculum.pt'
                if not backup.exists():
                    temp=backup.with_suffix('.partial')
                    shutil.copyfile(self.path,temp)
                    temp.replace(backup)
                champion=sorted(d.glob('champion-????????.pt'))[-1]
                payload=torch.load(champion,weights_only=True,map_location='cpu')
                self.models[0].load_state_dict(payload['model_ema'],strict=True)
                self.optim[0].state.clear()
                self.heads[0].reset_parameters()
                print('UC curriculum learner initialized from',champion.name,flush=True)
            a=args[-1]''')
s=s.replace('            from uc_matchup_curriculum import START, practice_order\n','')
a=s.index('                if n == START and not (d/')
b=s.index("                if (d/'pre-curriculum.pt').exists():",a)
s=s[:a]+s[b:]
s=s.replace("            players,choices=super().begin(seeds)",'''            if n >= START:
                view=dict(game=n, champion=current.name, opponent=chosen.name)
                if self.focus_rank is not None:
                    state=self.focus_state
                    baseline=state['baseline'][str(self.focus_rank)]
                    view.update(rank=self.focus_rank, baseline=baseline, target=target(baseline),
                                cycle=state['cycle']+1, completed=len(state['decisions']),
                                outcomes=state['values'], last=state['decisions'][-3:])
                temp=d/'curriculum-view.tmp'
                temp.write_text(json.dumps(view))
                temp.replace(d/'curriculum-view.json')
            players,choices=super().begin(seeds)''')
compile(s,str(p),'exec')
tmp=p.with_suffix('.pending')
tmp.write_text(s)
tmp.replace(p)
