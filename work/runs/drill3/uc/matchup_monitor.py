"""Read-only terminal view for AQ Drill training. Ctrl+C closes the view."""
import json, os, time
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
pool = {d["rank"]: d for d in json.loads((root/"pool45.json").read_text())["decks"]}


def rows(file):
    if not file.exists():
        return
    for line in file.read_text().splitlines():
        try:
            yield json.loads(line)
        except ValueError:
            continue


def matchup_name(rank):
    return " / ".join(pool[rank]["cards"])


def display():
    progress = list(rows(root/"progress.jsonl"))
    total = max((row["game"] for row in progress), default=0)
    print(f"AQ DRILL TRAINING   |   {total:,} games collected")
    print("Ctrl+C closes this view. Training continues.\n")
    view = root/"curriculum-view.json"
    if not view.exists():
        print("Matchup training starts after the 19,456-game review.")
        print("The learner starts from the then-current promoted champion.")
    else:
        state = json.loads(view.read_text())
        print(f"Frozen opponent: {state['opponent']}")
        if "rank" not in state:
            print("Historical opponent batch. Focused practice resumes after this batch.")
        else:
            rank = state["rank"]
            values = state["outcomes"] + [
                (r["reward"]+1)/2 for r in progress
                if r["game"] > state["game"] and r["old"] == state["opponent"]
                and r["opponent_rank"] == rank and r["fault"] == "none"]
            current = (sum(values)+4)/(len(values)+8)
            print(f"Rotation {state['cycle']}   |   {state['completed']}/45 matchups attempted")
            print("AQ Drill vs " + matchup_name(rank))
            print(f"Starting estimate {state['baseline']:.1%}   Target {state['target']:.1%}")
            print(f"Current estimate {current:.1%}   |   {len(values)} games   |   {values.count(1)} wins")
            print("Review target after 96 games. Rotate by 256 if still below target.")
            for item in state["last"]:
                status="target reached" if item["reached"] else "retry in next rotation"
                print(f"Deck {item['rank']}  {item['score']:.1%} / {item['target']:.1%}  {status}")
    reviews=sorted(root.glob("review-*/decision.json"),key=lambda f:(int(f.parent.name.split("-")[1]),f.stat().st_mtime))
    if reviews:
        result=json.loads(reviews[-1].read_text())
        test=result.get("confirmation",result["screen"])
        print(f"\nLatest matched review at {result['games']:,} games: {test['gain']:+.1%}")
        stage="confirm" if "confirmation" in result else "screen"
        scores=[]
        for role in ("trial","current"):
            by=defaultdict(list)
            for row in rows(reviews[-1].parent/stage/role/"progress.jsonl"):
                if row["fault"]=="none":
                    by[row["opponent_rank"]].append((row["reward"]+1)/2)
            scores.append(by)
        if scores[0] and scores[0].keys()==scores[1].keys():
            deltas=[(sum(v)/len(v)-sum(scores[1][r])/len(scores[1][r]),r) for r,v in scores[0].items()]
            print(f"Matched deck results: {sum(a>0 for a,_ in deltas)} improved, "
                  f"{sum(a==0 for a,_ in deltas)} tied, {sum(a<0 for a,_ in deltas)} lower")
            print("Per-deck samples are small. The promotion gate uses the full paired set.")


if __name__=="__main__":
    try:
        while True:
            if "--once" not in __import__("sys").argv:
                os.system("cls")
            display()
            if "--once" in __import__("sys").argv:
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
