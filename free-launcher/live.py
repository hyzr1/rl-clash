"""Feed the vendor's read-only MuMu battle frames into the recovered Free policy."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
import zipfile

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "local-model"
CACHE = ROOT / "appdata" / "local-model"
MODEL_HASH = "517176ed7949297c798b8bb8"
FIRST_TAP_TICK = 95
# The hand normally updates before the deployed unit lands.
CARD_RETRY_SECONDS = 0.35
HAND_DEAL_SECONDS = 0.12
CARD_RECEIPT_TICKS = 35
TRAINING = ROOT / "training"
GAMEPLAY_PRESETS = {
    "ultimate": ("Ultimate Champion", TRAINING / "ultimate-champion" / "gameplay-policy.pt"),
    "ultimate20": ("Ultimate Champion Colab 20 min", TRAINING / "ultimate-champion" / "colab-checkpoint-000001" / "gameplay-policy.pt"),
    "ultimate40": ("Ultimate Champion Colab 40 min", TRAINING / "ultimate-champion" / "colab-checkpoint-000002" / "gameplay-policy.pt"),
    "ultimate140": ("Ultimate Champion Colab 140 min", TRAINING / "ultimate-champion" / "colab-checkpoint-000007" / "gameplay-policy.pt"),
    "ultimate160": ("Ultimate Champion Colab 160 min", TRAINING / "ultimate-champion" / "colab-checkpoint-000008" / "gameplay-policy.pt"),
    "logbait": ("Log Bait original", TRAINING / "goblin-barrel" / "gameplay-policy.pt"),
    "specialist": ("Log Bait fine-tuned", TRAINING / "goblin-barrel" / "all-decks-pretrained" / "gameplay-policy.pt"),
    "extended": ("Log Bait extended", TRAINING / "goblin-barrel" / "extended-training" / "gameplay-policy.pt"),
    "colab": ("Log Bait Colab", TRAINING / "goblin-barrel" / "self-play" / "colab-epoch83.pt"),
    "replayplus": ("Log Bait Replay Plus", TRAINING / "goblin-barrel" / "self-play" / "colab-epoch83.pt"),
    "hyzr3": ("Hyzr-3", TRAINING / "goblin-barrel" / "hyzr-3" / "gameplay-policy.pt"),
    "hyzr": ("Hyzr-2 Max", TRAINING / "goblin-barrel" / "full-state" / "entity-policy" / "hyzr-2-max.pt"),
}

def ask(worker, op, **args):
    worker.stdin.write(json.dumps(dict(op=op, **args)) + "\n")
    worker.stdin.flush()
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f"Model worker exited during {op}.")
    answer = json.loads(line)
    if not answer.get("ok"):
        raise RuntimeError(f"{op}: {answer['error']}")
    return answer

def bundled_programs(names):
    spec = json.loads((ROOT / "core" / "free.json").read_text(encoding="utf-8"))["tools"]["x86_64"]
    local = ROOT / "core" / "build" / "winport" / "x86_64"
    if all((local / name).is_file() for name in names):
        programs = {name: (local / name).read_bytes() for name in names}
        for name, data in programs.items():
            if hashlib.sha256(data).hexdigest() != spec["programs"][name]:
                raise ValueError(f"{name} failed its bundled checksum.")
        return programs
    request = urllib.request.Request(spec["url"], headers={"User-Agent": "ClashAI/free"})
    with urllib.request.urlopen(request, timeout=15) as response:
        data = response.read(spec["size"] + 1)
    if len(data) != spec["size"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("The Free tools archive failed its checksum.")
    binaries = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in names:
            binary = archive.read(name)
            if hashlib.sha256(binary).hexdigest() != spec["programs"][name]:
                raise ValueError(f"{name} failed its checksum.")
            binaries[name] = binary
    return binaries

def warm_policy(runner):
    # Prime tokenizer and network kernels before opening the live frame stream.
    positions = ((9000, 3000), (3500, 6500), (14500, 6500),
                 (9000, 29000), (3500, 25500), (14500, 25500))
    towers = []
    for index, (x, y) in enumerate(positions):
        king = index % 3 == 0
        towers.append(dict(id=5000000 + index, owner=index // 3, asset_id=0,
                           name="KingTower" if king else "PrincessTower",
                           hp=4800 if king else 3052, max_hp=4800 if king else 3052,
                           x=x, y=y, px=x, py=y, z=0, pz=0, level=11, play_index=-1,
                           state=0, deploy_left_ms=0, heading=[0, 256 if index < 3 else -256],
                           ab_busy=0, ab_lock=0, uflags=0))
    sides = [dict(owner=side, hand=[0, 1, 2, 3], queue=[4, 5, 6, 7], elixir_fixed=60000,
                  ab_slots=[], ab_block_mask=0) for side in range(2)]
    raw = dict(tick=100, entities=towers, players=sides)
    deck = ["knight", "archers", "giant", "goblins", "fireball", "cannon", "minions", "ice-spirit"]
    runner._call("start", side=0, deck=deck, level=11, population=1, raw=raw, seed=42)
    try:
        count = 0
        for tick in range(100, 140):
            answer = runner._call("tick", t=tick, raw=dict(raw, tick=tick))
            if answer.get("asked"):
                count += 1
                if count == 2:
                    break
    finally:
        runner._call("end")


def local_runner(barrel_placement=False, gameplay=None, training_checkpoint=None, graveyard_checkpoint=None, full_checkpoint=None):
    os.environ["SF_NAMES"] = str(PACKAGE / "engine_names.json")
    sys.path.insert(0, str(PACKAGE / "console"))
    from sf import FreeRunner

    name, weights = GAMEPLAY_PRESETS[gameplay] if gameplay else ("Standard Free", None)
    if training_checkpoint:
        if not re.fullmatch(r"early|final|chunk-[0-9]{3,}", training_checkpoint, flags=re.ASCII):
            raise ValueError("Invalid training checkpoint name.")
        snapshot = TRAINING / "goblin-barrel" / "long-training" / "checkpoints" / training_checkpoint
        name = f"Log Bait checkpoint {training_checkpoint}"
        weights = snapshot / "gameplay-policy.pt"
        if not (snapshot / "stats.json").is_file():
            raise FileNotFoundError(f"No published stats for {name}.")
    if graveyard_checkpoint:
        if not re.fullmatch(r"early|final|chunk-[0-9]{3,}", graveyard_checkpoint, flags=re.ASCII):
            raise ValueError("Invalid Graveyard checkpoint name.")
        snapshot = TRAINING / "graveyard" / "local-checkpoint8" / "checkpoints" / graveyard_checkpoint
        name = f"Graveyard checkpoint {graveyard_checkpoint}"
        weights = snapshot / "gameplay-policy.pt"
        if not (snapshot / "stats.json").is_file():
            raise FileNotFoundError(f"No published stats for {name}.")

    class LiveRunner(FreeRunner):
        def __init__(self):
            self.model_name = name
            self.messages = []
            self.process = None
            self.result = None
            self.send = False
            self.blocked_slots = ()
            self.start_battle(None, None, 0)

        def _call(self, op, **params):
            if op == "tick":
                params["tap"] = self.send
                params["blocked_slots"] = self.blocked_slots
            answer = ask(self.process, op, **params)
            if op == "tick":
                self.result = answer
            return answer

    checkpoint = CACHE / "model" / f"{MODEL_HASH}.bin"
    if not full_checkpoint:
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = (ROOT / "core" / "free.json").read_text(encoding="utf-8")
        if not digest.startswith(MODEL_HASH) or digest not in manifest:
            raise ValueError("The checkpoint failed its Free manifest verification.")
    crforge_rl = None
    if full_checkpoint:
        if full_checkpoint in ('crforge-rl', 'kaggle-rl', 'kaggle-g3', 'uc-rl-1344', 'bait-rl-1472', 'bait-rl-2496', 'bait-rl-3904', 'bait-rl-5312', 'bait-rl-10240', 'bait-rl-12736', 'bait-rl-13760', 'bait-rl-14592', 'bait-rl-16000', 'uc-fp32-1536', 'bait-rl-16960', 'mirror-rl-8128', 'mirror-rl-10048', 'mirror-rl-14144'):
            base_file, rl_file, name = {
                'crforge-rl': ('free-full-000040806.pt', 'latest.pt', 'Log Bait CRForge RL'),
                'kaggle-rl': ('free-full-000040806.pt', 'kaggle_latest.pt', 'Log Bait Kaggle G1'),
                'kaggle-g3': ('free-full-000040806.pt', 'kaggle_g3.pt', 'Log Bait Kaggle G3'),
                'uc-rl-1344': ('free-full-000135523.pt', 'crforge-00001344.pt', '100-Deck RL G4 (1,344 games)'),
                'bait-rl-1472': ('free-full-000040806.pt', 'bait-league-1472.pt', 'Bait League RL (1,472 games)'),
                'bait-rl-2496': ('free-full-000040806.pt', 'bait-league-2496.pt', 'Bait League RL (2,496 games)'),
                'bait-rl-3904': ('free-full-000040806.pt', 'bait-league-3904.pt', 'Bait League RL (3,904 games)'),
                'bait-rl-5312': ('free-full-000040806.pt', 'bait-league-5312.pt', 'Bait League RL (5,312 games)'),
                'bait-rl-10240': ('free-full-000040806.pt', 'bait-league-10240.pt', 'Bait League RL (10,240 games)'),
                'bait-rl-12736': ('free-full-000040806.pt', 'bait-league-12736.pt', 'Bait League RL (12,736 games)'),
                'bait-rl-13760': ('free-full-000040806.pt', 'bait-league-13760.pt', 'Bait League RL (13,760 games)'),
                'bait-rl-14592': ('free-full-000040806.pt', 'bait-league-14592.pt', 'Bait League RL (14,592 games)'),
                'bait-rl-16000': ('free-full-000040806.pt', 'bait-league-16000.pt', 'Bait League RL (16,000 games)'),
                'bait-rl-16960': ('free-full-000040806.pt', 'bait-league-16960.pt', 'Bait League RL (16,960 games)'),
                'uc-fp32-1536': ('free-full-000040806.pt', 'uc-fp32-1536.pt', 'UC FP32 (1,536 games)'),
                'mirror-rl-14144': ('free-full-000040806.pt', 'mirror-14144.pt', 'Mirror RL (14,144 games)'),
                'mirror-rl-8128': ('free-full-000040806.pt', 'mirror-8128.pt', 'Mirror RL (8,128 games)'),
                'mirror-rl-10048': ('free-full-000040806.pt', 'mirror-10048.pt', 'Mirror RL (10,048 games)'),
            }[full_checkpoint]
            checkpoint = TRAINING / 'free-finetune' / 'launcher-models' / base_file
            crforge_rl = TRAINING / 'free-finetune' / 'crforge-timing-rl' / rl_file
            if not checkpoint.is_file():
                raise FileNotFoundError(f'Base checkpoint missing: {checkpoint}')
            if not crforge_rl.is_file():
                raise FileNotFoundError(f'CRForge RL checkpoint missing: {crforge_rl}')
        elif full_checkpoint not in ('25796', '34428', '9091', '16233', '24412', '32650', '40806', '18517', '83742', '135523'):
            raise ValueError('Unknown full model checkpoint.')
        else:
            checkpoint = TRAINING / 'free-finetune' / 'launcher-models' / f'free-full-{int(full_checkpoint):09d}.pt'
            if not checkpoint.is_file():
                raise FileNotFoundError(f'Full model checkpoint missing: {checkpoint}')
            name = f'Log Bait Full {full_checkpoint}' if full_checkpoint in ('16233', '24412', '32650', '40806') else f'Sparky Giant Full {full_checkpoint}'
            if full_checkpoint == '135523':
                name = 'Generalist 135,523'
    runner = LiveRunner()
    environment = {**os.environ, "SF_ROOT": str(PACKAGE), "SF_BARREL_PLACEMENT": str(int(barrel_placement)),
                   "SF_LIVE_BATTLE_CLOCK": "1",
                   "SF_GAMEPLAY_CHECKPOINT": "", "SF_GAMEPLAY_ALL_DECKS": "0", "SF_HYZR": str(int(gameplay == "hyzr")),
                   "SF_REPLAY_PLUS": str(int(gameplay == "replayplus")),
                   "SF_GAMEPLAY_TARGET_CARD": "graveyard" if graveyard_checkpoint else "",
                   "SF_CRFORGE_RL": str(crforge_rl) if crforge_rl else ""}
    if weights:
        if not weights.is_file():
            raise FileNotFoundError(f"{name} checkpoint is missing from {weights.parent}.")
        environment.update(SF_GAMEPLAY_CHECKPOINT=str(weights), SF_GAMEPLAY_ALL_DECKS=str(int(gameplay in ("ultimate", "ultimate20", "ultimate40", "ultimate140", "ultimate160"))))
    runner.process = subprocess.Popen(
        [sys.executable, "-I", "-B", str(PACKAGE / "console" / "sf_worker.py")],
        env=environment, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        info = runner._call("load", checkpoint=str(checkpoint))
        warm_policy(runner)
        print(f"{name} model loaded | {info['parameters']:,} parameters")
        if barrel_placement:
            print("Replay-trained Goblin Barrel placement enabled.")
        if weights:
            scope = "Graveyard decks" if graveyard_checkpoint else "all decks" if gameplay in ("ultimate", "ultimate20", "ultimate40", "ultimate140", "ultimate160") else "Goblin Barrel decks"
            print(f"{name} gameplay checkpoint loaded | {scope}")
        return runner
    except BaseException:
        runner.close()
        raise

def mumu_command(*args):
    manager = Path(os.environ.get("CR_MUMU_MANAGER") or
                   (Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
                    / "Netease" / "MuMuPlayer" / "nx_main" / "MuMuManager.exe"))
    result = subprocess.run([str(manager), *args], check=True, capture_output=True,
                            timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
    return json.loads(result.stdout.decode("utf-8-sig", errors="replace"))

def device_profile(args, stop):
    candidates = [
        os.environ.get("CR_MUMU_ADB"),
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) /
        "Netease" / "MuMuPlayer" / "nx_main" / "adb.exe",
    ]
    adb = next((Path(p) for p in candidates if p and Path(p).is_file()), None)
    if adb is None:
        raise FileNotFoundError("MuMu ADB was not found. Set CR_MUMU_ADB to its adb.exe path.")
    if args.device is not None:
        index = str(args.device)
        row = mumu_command("info", "-v", index)
        if "index" not in row:
            row = row.get(index, {})
        if not row.get("is_process_started"):
            mumu_command("control", "-v", index, "launch")
        deadline = time.monotonic() + 55
        while not row.get("is_android_started") and time.monotonic() < deadline:
            if stop.wait(1):
                raise RuntimeError("MuMu startup stopped.")
            row = mumu_command("info", "-v", index)
            if "index" not in row:
                row = row.get(index, {})
        port = int(row.get("adb_port") or 0)
        if not row.get("is_android_started") or not 0 < port <= 65535:
            raise RuntimeError("The selected MuMu instance did not finish starting.")
        os.environ["CR_MUMU_SERIAL"] = f"127.0.0.1:{port}"
    os.environ["CR_MUMU_ADB"] = str(adb)
    sys.path.insert(0, str(ROOT / "core" / "mac012"))
    import mac_profile as profile
    serial = profile.SERIAL
    protocol = profile.protocol
    for attempt in range(8):
        if protocol.adb_run(adb, serial, "get-state", timeout=5, check=False) == "device":
            break
        if stop.is_set():
            raise RuntimeError("MuMu connection stopped.")
        try:
            subprocess.run([str(adb), "connect", serial], capture_output=True,
                           timeout=6, creationflags=subprocess.CREATE_NO_WINDOW)
        except subprocess.TimeoutExpired:
            pass
        stop.wait(1)
    else:
        raise RuntimeError("MuMu is offline. Open the Android Device instance and wait for Android to start.")
    if "uid=0" not in protocol.adb_run(adb, serial, "shell", "id"):
        protocol.adb_run(adb, serial, "root", timeout=8)
        for _ in range(8):
            if "uid=0" in protocol.adb_run(adb, serial, "shell", "id", timeout=3, check=False):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("MuMu did not grant root to the Android debug shell.")
    why = profile.select_build(profile.installed_version(), profile.installed_abi())
    if why:
        raise RuntimeError(why)
    profile.apply()
    runtime = protocol.verify_runtime(adb, serial)
    print(f"Verified MuMu battle client | build {runtime['version_code']} | {runtime['abi']}")
    return protocol, adb, serial, runtime

def live(args, stop, repeat_control):
    protocol, adb, serial, runtime = device_profile(args, stop)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from play_again import ResultTracker, play_again
    from match_history import MatchHistory
    from live_io import LatestFrames, TouchChannel
    from tap_points import ability_tap, card_taps
    dims = protocol.adb_run(adb, serial, "shell", "wm", "size")
    sizes = re.findall(r"(\d+)x(\d+)", dims)
    if not sizes or sizes[-1] != ("900", "2000"):
        raise RuntimeError("MuMu must use the recovered 900 x 2000 touch layout.")
    runner = local_runner(args.barrel_placement, args.gameplay, args.training_checkpoint, args.graveyard_checkpoint, args.full_checkpoint)
    history = None
    names = {}
    if not args.watch:
        try:
            names = json.loads((PACKAGE / "engine_names.json").read_text(encoding="utf-8"))["names"]
        except (OSError, ValueError, KeyError) as error:
            print(f"Match history will use card IDs: {error}")
    try:
        guard = protocol.BattleClockGuard()
        deadline = time.monotonic() + args.seconds if args.seconds else float("inf")
        with tempfile.TemporaryDirectory() as workspace:
            path = Path(workspace) / "live_sampler_tbi"
            suffix = uuid.uuid4().hex
            names = ("live_sampler_tbi",) if args.repeat == "off" else ("live_sampler_tbi", "ui_dump", "popup_probe")
            programs = bundled_programs(names)
            path.write_bytes(programs["live_sampler_tbi"])
            protocol.REMOTE_READER = "/data/local/tmp/arena-lab-" + suffix
            reader = stream = touch = None
            try:
                protocol.install_reader(adb, serial, path)
                reader = protocol.start_reader(adb, serial, runtime["pid"], interval_ms=40 if args.reaction == "fast" else 100, max_frames=0)
                stream = LatestFrames(reader.stdout)
                threading.Thread(target=lambda: reader.stderr.read(), daemon=True).start()
                if not args.watch:
                    touch_binary = ROOT / "core" / "build" / "winport" / "x86_64" / "fast_tap"
                    touch = TouchChannel(protocol, adb, serial, touch_binary,
                                         "/data/local/tmp/arena-touch-" + suffix)
                    print("Touch channel: " + ("native" if touch.native else "Android fallback"))
                with play_again(args, protocol, adb, serial, runtime["pid"], programs,
                                Path(workspace), stop, suffix, repeat_control) as active:
                    print("Waiting for a live 1v1 battle.")
                    frames = queries = 0
                    battle = tracker = None
                    last_gate_status = None
                    pending = {}
                    hand_ready_at = {}
                    last_perf = 0.0
                    touch_ms = confirm_ms = -1.0
                    decision_ms = 0.0
                    for received, line in stream.until(stop, deadline):
                        frame_wait_ms = (time.perf_counter() - received) * 1000
                        frame = json.loads(line)
                        frames += 1
                        if not frame.get("battle_active"):
                            if args.diagnostics and last_gate_status != "no_active_battle":
                                print("Battle control: waiting for an active 1v1 battle.", flush=True)
                                last_gate_status = "no_active_battle"
                            if battle is not None:
                                if history is not None:
                                    history.finish("unknown", "battle ended without a confirmed result")
                                    history = None
                                tracker = None
                                runner.end_battle()
                                battle = None
                                pending.clear()
                                print("Battle ended. Waiting for another battle.")
                            continue
                        health = guard.observe(frame)
                        local = health["local_side"]
                        if args.diagnostics and health["status"] != last_gate_status:
                            last_gate_status = health["status"]
                            print(f"Battle control: {last_gate_status} | tick {frame.get('game_tick')}", flush=True)
                        if history is not None and health["epoch"] == battle:
                            history.observe(frame)
                        if tracker and health["epoch"] == battle and frame.get("coherent"):
                            outcome = tracker.update(frame)
                            if outcome:
                                won, reason = outcome
                                print(f"Battle result: {'won' if won else 'lost' if won is False else 'undecided'} ({reason}).")
                                if history is not None:
                                    history.finish("win" if won is True else "loss" if won is False else "unknown", reason)
                                if active and args.repeat == "wins":
                                    active.on_result(won)
                        if not health["can_control"]:
                            continue
                        player = next((p for p in frame["players"] if p.get("side") == local), {})
                        if len(frame["players"]) != 2 or len(player.get("deck_card_ids") or []) != 8:
                            continue
                        if health["epoch"] != battle:
                            if history is not None:
                                history.finish("unknown", "next battle started without a confirmed result")
                            runner.end_battle()
                            runner.start_battle(None, None, local)
                            battle = health["epoch"]
                            pending.clear()
                            hand_ready_at.clear()
                            tracker = ResultTracker(local, frame["game_tick"]) if not args.watch else None
                            if not args.watch:
                                history = MatchHistory(local, runner.model_name, "Hyper", names)
                                history.observe(frame)
                            print(f"Battle detected | side {local}")
                        tick = frame["game_tick"]
                        runner.result = None
                        hand = player.get("hand_deck_indices") or []
                        if len(hand) == 4:
                            first_hand = not hand_ready_at
                            for slot, card_index in enumerate(hand):
                                prior = hand_ready_at.get(slot)
                                if prior is None or prior[0] != card_index:
                                    hand_ready_at[slot] = (
                                        card_index, received if first_hand else received + HAND_DEAL_SECONDS
                                    )
                        # A queued play is accepted before its card cycles out of the hand.
                        issued_cards = {}
                        if pending:
                            for command in frame.get("queue") or ():
                                if command.get("side") == local and command.get("kind", 1) == 1:
                                    card = command.get("card")
                                    issued_cards[card] = max(issued_cards.get(card, -1), command["t"])
                        retried_this_frame = False
                        for slot, play in list(pending.items()):
                            if tick <= play["tick"]:
                                continue
                            issue_tick = issued_cards.get(play["card"], -1)
                            if not play["issued"] and issue_tick > play["original_tick"]:
                                play["issued"] = True
                                if args.diagnostics:
                                    print(f"Card {play['card']} queued at tick {issue_tick} "
                                          f"({(received - play['original_sent_at']) * 1000:.0f} ms).")
                            if slot < len(hand) and hand[slot] != play["card_in_slot"]:
                                confirm_ms = max(0, (received - play["sent_at"]) * 1000)
                                if args.diagnostics:
                                    print(f"Card {play['card']} cycled out at tick {tick} ({confirm_ms:.0f} ms).")
                                del pending[slot]
                            elif play["issued"]:
                                if tick - play["original_tick"] >= 2 * CARD_RECEIPT_TICKS:
                                    del pending[slot]
                            elif play["retried"]:
                                if tick - play["tick"] >= CARD_RECEIPT_TICKS:
                                    print(f"Card {play['card']} did not leave the hand after one retry "
                                          f"(slot {slot + 1}, tile {play['cell']}, "
                                          f"tick {play['tick']} to {tick}, touch {play['touch_ms']:.0f} ms).")
                                    del pending[slot]
                            elif slot >= len(hand) and tick - play["tick"] >= CARD_RECEIPT_TICKS:
                                del pending[slot]
                            elif (received - play["sent_at"] >= CARD_RETRY_SECONDS
                                  and slot < len(hand) and hand[slot] == play["card_in_slot"]
                                  and not args.watch and not stop.is_set() and not retried_this_frame):
                                if args.diagnostics:
                                    print(f"Retrying card {play['card']} once at tick {tick}.")
                                sent_at = time.perf_counter()
                                touch_ms = touch.send(card_taps(slot, *play["cell"], local), retry=True)
                                play.update(tick=tick, sent_at=sent_at, touch_ms=touch_ms, retried=True)
                                retried_this_frame = True
                        # Match the original player's deal grace period. The reader can
                        # report a replacement card before the UI accepts a tap on it.
                        blocked = set(pending)
                        blocked.update(slot for slot, (_, ready_at) in hand_ready_at.items()
                                       if received < ready_at)
                        runner.blocked_slots = tuple(sorted(blocked))
                        runner.send = not args.watch and tick >= FIRST_TAP_TICK and not retried_this_frame
                        runner.see(frame, [])
                        inference_start = time.perf_counter()
                        moves = runner.decide(frame)
                        decision_ms = (time.perf_counter() - inference_start) * 1000
                        queried = bool(runner.result and runner.result.get("asked"))
                        for message in runner.messages:
                            print(message)
                        runner.messages.clear()
                        if queried:
                            queries += 1
                            if args.watch and runner.result.get("decision"):
                                decision = runner.result["decision"]
                                print(f"Suggested {decision['family']} at tick {tick}.")
                        for kind, slot, card, cell, _ in moves:
                            if stop.is_set():
                                break
                            points = (card_taps(slot, *cell, local) if kind == "play_card"
                                      else ability_tap(slot, sum(bool(a.get("character_id")) and
                                                                 any(int(u) >= 0 for u in (a.get("units") or ()))
                                                                 for a in (player.get("abilities") or ()))))
                            if any(not (0 <= x < 900 and 0 <= y < 2000) for x, y in points):
                                raise RuntimeError("A predicted tap was outside the emulator display.")
                            sent_at = time.perf_counter()
                            touch_ms = touch.send(points)
                            if kind == "play_card":
                                earlier_plays = len(pending)
                                pending[slot] = dict(tick=tick, card=card, sent_at=sent_at,
                                                     card_in_slot=hand[slot], cell=tuple(cell),
                                                     touch_ms=touch_ms, retried=False, issued=False,
                                                     original_tick=tick, original_sent_at=sent_at)
                                if args.diagnostics:
                                    print(f"Tapped card {card} at tick {tick} ({touch_ms:.0f} ms, "
                                          f"{earlier_plays} earlier pending).")
                            elif args.diagnostics:
                                print(f"Tapped ability at tick {tick}.")
                        now = time.monotonic()
                        if args.diagnostics and queried and (moves or now - last_perf >= 1):
                            last_perf = now
                            print(f"Timing ms | frame wait {frame_wait_ms:.0f} | decision {decision_ms:.0f} | touch {touch_ms:.0f} | last confirmation {confirm_ms:.0f}")
                    runner.end_battle()
                    print(f"Finished | {frames:,} live frames | {queries:,} decisions | {stream.dropped:,} superseded frames")
                    if not stop.is_set() and time.monotonic() < deadline:
                        raise RuntimeError("The MuMu reader stopped.")
            finally:
                if reader is not None:
                    if reader.poll() is None:
                        reader.kill()
                    reader.wait(timeout=5)
                    if stream is not None:
                        stream.thread.join(timeout=1)
                    reader.stdout.close()
                if touch is not None:
                    touch.close()
                protocol.adb_run(adb, serial, "shell", "rm", "-f", protocol.REMOTE_READER,
                                 timeout=5, check=False)
    finally:
        if history is not None:
            history.finish("unknown", "launcher stopped without a confirmed result")
        runner.close()

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seconds", type=float)
    cli.add_argument("--device", type=int)
    cli.add_argument("--list-devices", action="store_true")
    cli.add_argument("--reaction", choices=("fast", "standard"), default="fast")
    cli.add_argument("--repeat", choices=("off", "games", "wins", "nonstop"), default="off")
    cli.add_argument("--target", type=int, default=1)
    cli.add_argument("--challenge", choices=("stop", "unlimited", "limit"), default="stop")
    cli.add_argument("--gems", type=int, default=100)
    cli.add_argument("--diagnostics", action="store_true")
    cli.add_argument("--watch", action="store_true")
    model_options = cli.add_mutually_exclusive_group()
    model_options.add_argument("--barrel-placement", action="store_true")
    model_options.add_argument("--gameplay", choices=tuple(GAMEPLAY_PRESETS))
    model_options.add_argument("--training-checkpoint")
    model_options.add_argument("--graveyard-checkpoint")
    model_options.add_argument("--full-checkpoint", choices=('25796', '34428', '9091', '16233', '24412', '32650', '40806', '18517', '83742', '135523', 'crforge-rl', 'kaggle-rl', 'kaggle-g3', 'uc-rl-1344', 'bait-rl-1472', 'bait-rl-2496', 'bait-rl-3904', 'bait-rl-5312', 'bait-rl-10240', 'bait-rl-12736', 'bait-rl-13760', 'bait-rl-14592', 'bait-rl-16000', 'uc-fp32-1536', 'bait-rl-16960', 'mirror-rl-8128', 'mirror-rl-10048', 'mirror-rl-14144'))
    args = cli.parse_args()
    if args.list_devices:
        try:
            for index, row in sorted(mumu_command("info", "-v", "all").items(), key=lambda row: int(row[0])):
                name = str(row.get("name") or "Android Device").replace("\t", " ").replace("\n", " ")
                print(f"{index}\t{name}\t{int(bool(row.get('is_android_started')))}")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            cli.exit(1, f"Could not list MuMu devices: {error}\n")
        cli.exit()
    if args.watch and args.repeat != "off":
        cli.error("Watch mode cannot queue games.")
    if args.target < 1 or args.gems < 1:
        cli.error("Game and gem limits must be positive.")
    stop = threading.Event()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from play_again import RepeatControl
    repeat_control = RepeatControl()

    def watch_input():
        for line in sys.stdin:
            if line.strip() == "stop-repeat":
                repeat_control.disable()
                print("Play again: disabled; finishing current battle.", flush=True)
        stop.set()

    if args.seconds is None:
        threading.Thread(target=watch_input, daemon=True).start()
    webhook = os.environ.pop("ARENA_LAB_DISCORD_WEBHOOK", "")
    if webhook:
        sys.path.insert(0, str(ROOT / "core"))
        from alerts import valid
        if not valid(webhook):
            cli.error("Use a Discord HTTPS webhook URL or clear Discord alerts.")
    try:
        live(args, stop, repeat_control)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"Live mode stopped: {error}", file=sys.stderr)
        if webhook and not stop.is_set():
            body = json.dumps({"username": "Arena Lab", "content": "The MuMu live session stopped unexpectedly."}).encode()
            request = urllib.request.Request(webhook, data=body,
                                             headers={"Content-Type": "application/json", "User-Agent": "Arena Lab"})
            try:
                with urllib.request.urlopen(request, timeout=8):
                    print("Discord alert sent.")
            except OSError as alert_error:
                print(f"Discord alert failed ({type(alert_error).__name__}).", file=sys.stderr)
        sys.exit(1)



