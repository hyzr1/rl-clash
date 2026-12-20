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
PACKAGE = Path(__file__).resolve().parent / "local-model"
CACHE = ROOT / "appdata" / "local-model"
MODEL_HASH = "517176ed7949297c798b8bb8"
FIRST_TAP_TICK = 95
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
    package = ROOT / "classic-launcher/local-model" if full_checkpoint in ("aq-9856","aq-trio", "drill3","mk-night","hogs-best","hogs-45056","hogs-dec16") else PACKAGE
    os.environ["SF_NAMES"] = str(package / "engine_names.json")
    sys.path.insert(0, str(package / "console"))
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
            if op == "start" and full_checkpoint in ("hogs-20096","hogs-45056","hogs-dec16","hogs-15104","aq-9856","aq-trio", "drill3","hogs-best","hogs-3200","hogs-5120","hogs-10112") and isinstance(params.get("deck",[None])[0],dict):
                if full_checkpoint == "drill3":
                    expected = set("giant-snowball-ev1 archer-queen cannon-ev1 skeletons fireball goblin-drill knight electro-spirit".split())
                    missing = sorted(expected.difference(answer["deck"]))
                    warning = "AQ Drill deck mismatch. Missing " + ", ".join(missing) if missing else None
                else:
                    warning = specialist_warning(answer["deck"])
                if warning:
                    self.messages.append(warning)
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
        if full_checkpoint in ('hogs-20096', 'hogs-45056', 'hogs-dec16', 'hogs-15104', 'hogs-10112', 'hogs-5120', 'aq-9856', 'aq-trio', 'drill3', 'mk-night', 'hogs-best', 'hogs-3200', 'dual-50048', 'dual-40064', 'dual-10112', 'dual-champion', 'uc-60288', 'crforge-rl', 'kaggle-rl', 'kaggle-g3', 'uc-rl-1344', 'bait-rl-1472', 'bait-rl-2496', 'bait-rl-3904', 'mirror-rl-8128', 'mirror-rl-10048', 'mirror-rl-14144', 'uc-fp32-1536', 'uc-fp32-14592', 'bait-rl-16960'):
            base_file, rl_file, name = {
                'crforge-rl': ('free-full-000040806.pt', 'latest.pt', 'Log Bait CRForge RL'),
                'kaggle-rl': ('free-full-000040806.pt', 'kaggle_latest.pt', 'Log Bait Kaggle G1'),
                'kaggle-g3': ('free-full-000040806.pt', 'kaggle_g3.pt', 'Log Bait Kaggle G3'),
                'uc-rl-1344': ('free-full-000135523.pt', 'crforge-00001344.pt', '100-Deck RL G4 (1,344 games)'),
                'bait-rl-1472': ('free-full-000040806.pt', 'bait-league-1472.pt', 'Bait League RL (1,472 games)'),
                'bait-rl-2496': ('free-full-000040806.pt', 'bait-league-2496.pt', 'Bait League RL (2,496 games)'),
                'bait-rl-3904': ('free-full-000040806.pt', 'bait-league-3904.pt', 'Bait League RL (3,904 games)'),
                'uc-60288': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'dual-60288' / 'hyper-00000000.pt', 'UC FP32 60,288'),
                'hogs-20096': ('free-full-000040806.pt', ROOT / 'work/runs/hogs-wide/hyper-00020096.pt', 'Royal Hogs AQ 20,096'),
                'hogs-15104': ('free-full-000040806.pt', ROOT / 'work/runs/hogs-wide/hyper-00015104.pt', 'Royal Hogs AQ 15,104'),
                'hogs-45056': ('free-full-000040806.pt', ROOT / 'work/runs/hogs-wide/hyper-00045056.pt', 'Royal Hogs AQ 45,056'),
                'hogs-dec16': ('free-full-000040806.pt', ROOT / 'work/runs/hogs-wide/aq-dec16-56832.pt', 'Royal Hogs AQ Dec 16 56,832'),
                'hogs-10112': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'hogs-wide' / 'hyper-00010112.pt', 'Royal Hogs AQ 10,112'),
                'hogs-5120': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'hogs-wide' / 'hyper-00005120.pt', 'Royal Hogs AQ 5,120'),
                'aq-9856': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'aq-trio' / 'manual-9856' / 'learner.pt', 'AQ Piggies Fireball Trio 9,856'),
                'aq-trio': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'aq-trio' / 'hyper-champion.pt', 'AQ Piggies Fireball Trio champion'),
                'mk-night': ('free-full-000040806.pt', ROOT / 'work/runs/mk-night/live.pt', 'MK Bait Champion'),
                'drill3': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'drill3' / 'live.pt', 'AQ Drill Champion'),
                'hogs-best': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'hogs-wide' / 'hyper-champion.pt', 'Royal Hogs AQ best tested'),
                'hogs-3200': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'hogs-50048' / 'early-3200' / 'specialist.pt', 'Royal Hogs AQ 3,200'),
                'dual-50048': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'dual-60288' / 'hyper-00050048.pt', 'Hyper Dual League 50,048'),
                'dual-40064': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'dual-60288' / 'hyper-00040064.pt', 'Hyper Dual League 40,064'),
                'dual-10112': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'dual-60288' / 'hyper-00010112.pt', 'Hyper Dual League 10,112'),
                'dual-champion': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'dual-60288' / 'hyper-champion.pt', 'Hyper Dual League champion'),
                'bait-rl-16960': ('free-full-000040806.pt', 'bait-league-16960.pt', 'Bait League RL (16,960 games)'),
                'uc-fp32-1536': ('free-full-000040806.pt', 'uc-fp32-1536.pt', 'UC FP32 (1,536 games)'),
                'uc-fp32-14592': ('free-full-000040806.pt', 'uc-fp32-14592.pt', 'UC FP32 (14,592 games)'),
                'mirror-rl-14144': ('free-full-000040806.pt', 'mirror-14144.pt', 'Mirror RL (14,144 games)'),
                'mirror-rl-10048': ('free-full-000040806.pt', 'mirror-10048.pt', 'Mirror RL (10,048 games)'),
                'mirror-rl-8128': ('free-full-000040806.pt', 'mirror-8128.pt', 'Mirror RL (8,128 games)'),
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
    environment = {**os.environ, "SF_ROOT": str(package), "SF_BARREL_PLACEMENT": str(int(barrel_placement)),
                   "SF_LIVE_BATTLE_CLOCK": "1", "SF_AQ_LATE": str(int(full_checkpoint == "hogs-dec16")),
                   "SF_GAMEPLAY_CHECKPOINT": "", "SF_GAMEPLAY_ALL_DECKS": "0", "SF_HYZR": str(int(gameplay == "hyzr")),
                   "SF_REPLAY_PLUS": str(int(gameplay == "replayplus")),
                   "SF_GAMEPLAY_TARGET_CARD": "graveyard" if graveyard_checkpoint else "",
                   "SF_CRFORGE_RL": str(crforge_rl) if crforge_rl else ""}
    if weights:
        if not weights.is_file():
            raise FileNotFoundError(f"{name} checkpoint is missing from {weights.parent}.")
        environment.update(SF_GAMEPLAY_CHECKPOINT=str(weights), SF_GAMEPLAY_ALL_DECKS=str(int(gameplay in ("ultimate", "ultimate20", "ultimate40", "ultimate140", "ultimate160"))))
    runner.process = subprocess.Popen(
        [sys.executable, "-I", "-B", str(package / "console" / "sf_worker.py")],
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
        if not row or str(row.get("index", index)) != index:
            raise RuntimeError(f"MuMu ID {index} is unavailable. Press D to list installed devices.")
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
    import msvcrt
    lease_dir = ROOT / "appdata" / "sessions"
    lease_dir.mkdir(parents=True, exist_ok=True)
    lease = (lease_dir / ("mumu-" + serial.rsplit(":", 1)[-1] + ".lock")).open("a+b")
    try:
        lease.seek(0)
        msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        lease.close()
        raise RuntimeError(f"Another Hyper window is connected to {serial}. Press D to select another player.")
    args.device_lease = lease
    print(f"MuMu {args.device if args.device is not None else 'default'} | {serial}",flush=True)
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

HOGS_DECK = frozenset("fireball royal-hogs-ev1 archer-queen-ev1 knight goblin-hut skeletons ice-spirit barbarian-barrel".split())

def specialist_warning(cards):
    missing = HOGS_DECK.difference(cards)
    if missing:
        return "Royal Hogs AQ deck mismatch. Missing " + ", ".join(sorted(missing)) + ". Continuing with the equipped deck."

class ChampionRefresh:
    """Keep the current worker until a replacement loads successfully between games."""
    def __init__(self, path, factory):
        self.path = path
        self.factory = factory
        self.version = self.stamp()

    def stamp(self):
        stat = self.path.stat()
        return stat.st_mtime_ns, stat.st_ino

    def between_games(self, runner):
        try:
            version = self.stamp()
            if version == self.version:
                return runner
            replacement = self.factory()
        except Exception as exc:
            print(f"Champion refresh failed ({exc}). Keeping current model.")
            return runner
        self.version = version
        runner.close()
        print("Royal Hogs AQ champion updated for next battle.")
        return replacement

def live(args, stop, repeat_control):
    protocol, adb, serial, runtime = device_profile(args, stop)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from play_again import ResultTracker, play_again
    from live_io import LatestFrames, TouchChannel
    from tap_points import LAYOUT, ability_tap, card_taps
    from random import Random
    preview_rng = Random()
    dims = protocol.adb_run(adb, serial, "shell", "wm", "size")
    sizes = re.findall(r"(\d+)x(\d+)", dims)
    if not sizes or sizes[-1] != ("900", "2000"):
        raise RuntimeError("MuMu must use the recovered 900 x 2000 touch layout.")
    def make_runner():
        return local_runner(args.barrel_placement, args.gameplay, args.training_checkpoint, args.graveyard_checkpoint, args.full_checkpoint)
    refresh = ChampionRefresh(ROOT / "work/runs/aq-trio/hyper-champion.pt", make_runner) if args.full_checkpoint == "aq-trio" else None
    runner = make_runner()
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
                    pending = {}
                    last_perf = 0.0
                    last_model_tap = 0.0
                    next_hand_tap = float('inf')
                    touch_ms = confirm_ms = -1.0
                    for received, line in stream.until(stop, deadline):
                        frame_wait_ms = (time.perf_counter() - received) * 1000
                        frame = json.loads(line)
                        frames += 1
                        if not frame.get("battle_active"):
                            if battle is not None:
                                runner.end_battle()
                                battle = None
                                pending.clear()
                                print("Battle ended. Waiting for another battle.")
                                if refresh and not stop.is_set():
                                    runner = refresh.between_games(runner)
                            continue
                        health = guard.observe(frame)
                        local = health["local_side"]
                        if tracker and frame.get("coherent"):
                            outcome = tracker.update(frame)
                            if outcome:
                                won, reason = outcome
                                print(f"Battle result: {'won' if won else 'lost' if won is False else 'undecided'} ({reason}).")
                                active.on_result(won)
                        if not health["can_control"]:
                            continue
                        player = next((p for p in frame["players"] if p.get("side") == local), {})
                        if len(frame["players"]) != 2 or len(player.get("deck_card_ids") or []) != 8:
                            continue
                        if health["epoch"] != battle:
                            runner.end_battle()
                            runner.start_battle(None, None, local)
                            battle = health["epoch"]
                            pending.clear()
                            if active and args.repeat == "wins":
                                tracker = ResultTracker(local, frame["game_tick"])
                            next_hand_tap = time.monotonic() + preview_rng.uniform(1.2, 3.0)
                            last_model_tap = time.monotonic()
                            print(f"Battle detected | side {local}")
                        tick = frame["game_tick"]
                        runner.result = None
                        hand = player.get("hand_deck_indices") or []
                        for slot, play in list(pending.items()):
                            if tick <= play["tick"]:
                                continue
                            if (len(set(hand[:4])) == 4 and all(0 <= int(i) < 8 for i in hand[:4])
                                    and play["card_in_slot"] not in hand[:4]):
                                confirm_ms = max(0, (received - play["sent_at"]) * 1000)
                                if args.diagnostics:
                                    print(f"Card {play['card']} accepted at tick {tick} ({confirm_ms:.0f} ms).")
                                del pending[slot]
                            elif tick - play["tick"] >= CARD_RECEIPT_TICKS:
                                print(f"Card {play['card']} did not leave the hand after tapping.")
                                del pending[slot]
                        # The V7 policy reserves elixir for issued actions. Only
                        # the occupied hand slots need an extra local lock.
                        runner.diagnostics = args.diagnostics
                        runner.blocked_slots = tuple(pending)
                        runner.send = not args.watch and tick >= FIRST_TAP_TICK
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
                            last_model_tap = time.monotonic()
                            if kind == "play_card":
                                earlier_plays = len(pending)
                                pending[slot] = dict(tick=tick, card=card, sent_at=sent_at,
                                                     card_in_slot=hand[slot])
                                if args.diagnostics:
                                    print(f"Tapped card {card} at tick {tick} ({touch_ms:.0f} ms, "
                                          f"{earlier_plays} earlier pending).")
                            elif args.diagnostics:
                                print(f"Tapped ability at tick {tick}.")
                        now = time.monotonic()
                        if (args.hand_tap_test and args.device == 3 and runner.send and touch.native
                                and queried and not moves and not pending and not stop.is_set()
                                and frame.get("coherent") and len(hand) == 4
                                and len(set(hand)) == 4 and all(0 <= int(card) < 8 for card in hand)
                                and time.perf_counter() - received < 0.20
                                and now >= next_hand_tap and now - last_model_tap >= 2.0):
                            slot = preview_rng.randrange(4)
                            touch.send([list(LAYOUT.hand_point(slot))])
                            next_hand_tap = time.monotonic() + preview_rng.uniform(1.2, 3.0)
                            print(f"Test hand selection: slot {slot + 1}, tick {tick}.", flush=True)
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
    cli.add_argument("--hand-tap-test", action="store_true", help="Occasional hand-only selections during manual MuMu 3 test games")
    cli.add_argument("--watch", action="store_true")
    model_options = cli.add_mutually_exclusive_group()
    model_options.add_argument("--barrel-placement", action="store_true")
    model_options.add_argument("--gameplay", choices=tuple(GAMEPLAY_PRESETS))
    model_options.add_argument("--training-checkpoint")
    model_options.add_argument("--graveyard-checkpoint")
    model_options.add_argument("--full-checkpoint", choices=('hogs-20096', 'hogs-45056', 'hogs-dec16', 'hogs-15104', 'hogs-10112', 'hogs-5120', 'aq-9856', 'aq-trio', 'drill3', 'mk-night', 'hogs-best', 'hogs-3200', 'dual-50048', 'dual-40064', 'dual-10112', 'dual-champion', 'uc-60288', '25796', '34428', '9091', '16233', '24412', '32650', '40806', '18517', '83742', '135523', 'crforge-rl', 'kaggle-rl', 'kaggle-g3', 'uc-rl-1344', 'bait-rl-1472', 'bait-rl-2496', 'bait-rl-3904', 'mirror-rl-8128', 'mirror-rl-10048', 'mirror-rl-14144', 'uc-fp32-1536', 'uc-fp32-14592', 'bait-rl-16960'))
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




