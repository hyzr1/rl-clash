from __future__ import annotations
import argparse
import json
from .cards import CardRegistry
from .sc_data import registry_from_logic_tables
from .timeline import BattleTimeline
from .dataset import export_jsonl
from .engine import BattleEngine
from .model import Team
from .observation import encode_state
from .replay import Replay

def main() -> None:
    parser = argparse.ArgumentParser(description='Run a deterministic offline replay')
    parser.add_argument('replay', help='path to replay JSONL')
    parser.add_argument('--team', type=int, choices=[0, 1], default=0)
    parser.add_argument('--observation', action='store_true')
    parser.add_argument('--dataset-out', help='also export pre-action Transformer transitions to JSONL')
    parser.add_argument('--dataset-manifest', help='optional transition manifest sidecar path')
    parser.add_argument('--cards', help='versioned card JSON registry')
    parser.add_argument('--logic-dir', help='decoded assets/csv_logic directory')
    parser.add_argument('--timeline', help='decoded battle_timelines.csv')
    args = parser.parse_args()
    replay = Replay.load(args.replay)
    if args.cards and args.logic_dir:
        parser.error('use only one of --cards and --logic-dir')
    registry = CardRegistry.from_json(args.cards) if args.cards else registry_from_logic_tables(args.logic_dir) if args.logic_dir else None
    decks = None
    if replay.header.decks:
        decks = {Team.BLUE: replay.header.decks['0'], Team.RED: replay.header.decks['1']}
    timeline = BattleTimeline.from_csv(args.timeline, ticks_per_second=replay.header.tick_rate) if args.timeline else None
    engine = BattleEngine(registry, seed=replay.header.seed, decks=decks, ticks_per_second=replay.header.tick_rate, timeline=timeline, time_limit=timeline.duration_ticks if timeline else 3600)
    events = replay.run(engine)
    result = {'tick': engine.state.tick, 'winner': None if engine.state.winner is None else int(engine.state.winner), 'reason': engine.state.terminal_reason, 'events': len(events)}
    if args.observation:
        result['observation'] = encode_state(engine.state, Team(args.team), registry=registry)
    if args.dataset_out:
        result['dataset_rows'] = export_jsonl(args.replay, args.dataset_out, registry=registry, manifest_path=args.dataset_manifest)
    print(json.dumps(result, ensure_ascii=False))
if __name__ == '__main__':
    main()
