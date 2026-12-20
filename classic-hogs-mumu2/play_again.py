"""Connect the recovered Play Again controller to verified on-device tools."""
import contextlib
import subprocess
import sys
from pathlib import Path
import threading

class RepeatControl:
    def __init__(self):
        self.cancelled = threading.Event()
        self.lock = threading.Lock()

    def disable(self):
        self.cancelled.set()
        # Wait for any navigation tap already in flight before acknowledging.
        with self.lock:
            pass

    def tap(self, action):
        with self.lock:
            if not self.cancelled.is_set():
                action()

class NavigationTools:
    def __init__(self, protocol, adb, serial, pid, paths, stop):
        self.protocol = protocol
        self.adb = adb
        self.serial = serial
        self.pid = pid
        self.paths = paths
        self.stop = stop

    def active(self):
        return True

    def run(self, adb, serial, name, args, timeout=15, env=""):
        if self.stop.is_set():
            raise RuntimeError("Play again stopped.")
        if name == "ui_dump":
            command = f"FLOATS=1 {self.paths[name]} {self.pid} 60"
        elif name == "popup_probe":
            command = f"{self.paths[name]} {self.pid} 1"
        else:
            raise ValueError(f"Unsupported navigation tool: {name}")
        result = subprocess.run(
            [str(self.adb), "-s", self.serial, "shell", "-n", self.protocol.root_command(command)],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=min(timeout, 8),
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode or not result.stdout.strip():
            raise RuntimeError(f"{name} did not return game UI data.")
        return result.stdout

class ResultTracker:
    def __init__(self, side, tick):
        code = Path(__file__).resolve().parents[1] / "local-model" / "code" / "latest" / "src"
        if str(code) not in sys.path:
            sys.path.insert(0, str(code))
        from model_core.v7.features import BATTLE_END_TICK, OVERTIME_TICK, WORLD_TOWER_XY

        self.tower_positions = WORLD_TOWER_XY
        self.overtime_tick = OVERTIME_TICK
        self.end_tick = BATTLE_END_TICK
        self.start_tick = tick
        self.side = side
        self.seen = set()
        self.previous = None
        self.reported = False

    def update(self, frame):
        if self.reported or not frame.get("coherent") or frame["game_tick"] <= self.start_tick:
            return None
        tick = frame["game_tick"]
        live = set()
        for entity in frame["entities"]:
            owner = entity.get("side")
            if (owner not in (0, 1) or entity.get("card_id") != -1 or
                    entity.get("kind", 12) == 0 or entity.get("hp", -1) <= 0):
                continue
            index = min(range(3 * owner, 3 * owner + 3), key=lambda i:
                        (self.tower_positions[i][0] - entity["x"]) ** 2 +
                        (self.tower_positions[i][1] - entity["y"]) ** 2)
            live.add(index)
        self.seen.update(live)
        down = self.seen - live
        result = None
        if 0 in down and 3 in down:
            result = (None, "both king towers destroyed")
        elif 0 in down or 3 in down:
            result = (int(0 in down), "king tower destroyed")
        elif tick >= self.overtime_tick:
            left = sum(i >= 3 for i in down)
            right = sum(i < 3 for i in down)
            if left != right:
                result = (int(right > left), f"{max(left,right)}-{min(left,right)} on crowns")
            elif tick >= self.end_tick:
                result = (None, "tied on crowns after overtime")
        stable = result is not None and self.previous == result
        self.previous = result
        if not stable:
            return None
        self.reported = True
        winner, reason = result
        return (winner == self.side if winner is not None else None, reason)


@contextlib.contextmanager
def play_again(args, protocol, adb, serial, pid, programs, workspace, stop, suffix, repeat_control):
    if args.repeat == "off" and (args.device != 2 or args.watch):
        yield None
        return
    from autoplay import AutoPlay

    class LocalAutoPlay(AutoPlay):
        def _server_says(self, key, ask_s):
            return False
    import ui_catalog
    import ui_nav
    paths = {name: f"/data/local/tmp/arena-lab-{suffix}-{name}" for name in ("ui_dump", "popup_probe")}
    done = threading.Event()
    active = None
    thread = None
    installed = []

    def tap(device, x, y):
        if not done.is_set() and not stop.is_set():
            repeat_control.tap(lambda: protocol.adb_run(adb, device, "shell", "-n", "input", "tap",
                                str(round(x)), str(round(y)), timeout=5))

    from event_close import probe
    def event_loop():
        # The event can remain on top while normal navigation waits for the lobby.
        while not done.wait(2.5):
            if stop.is_set() or repeat_control.cancelled.is_set() or active.mode == "off":
                return
            position = probe(adb, serial)
            if position and active.mode != "off":
                try:
                    tap(serial, *position)
                    print("Play again: dismissed Naughty or Nice results.", flush=True)
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    print(f"Event close failed: {error}", flush=True)

    event_thread = None
    def step_loop():
        last_state = ""
        while active.mode != "off" and not stop.is_set() and not done.is_set() and not repeat_control.cancelled.is_set():
            try:
                delay = active._step(ui_nav, ui_catalog)
                active.read_failures = 0
                state = active.state
                if state and state != last_state:
                    print(f"Play again: {state}.")
                    last_state = state
            except (Exception, SystemExit) as error:
                active.read_failures += 1
                print(f"Play again attempt {active.read_failures} failed: {type(error).__name__}: {error}")
                if active.read_failures >= 3:
                    active._stop(f"Play again stopped: {error}")
                    return
                delay = 2
            done.wait(delay if isinstance(delay, (float, int)) else 1)

    try:
        for name, path in paths.items():
            local = workspace / name
            local.write_bytes(programs[name])
            protocol.adb_run(adb, serial, "push", str(local), path)
            installed.append(path)
            protocol.adb_run(adb, serial, "shell", "chmod", "755", path)
        ui_nav.ADB = str(adb)
        ui_nav.DT = NavigationTools(protocol, adb, serial, pid, paths, done)
        if args.repeat == "off":
            yield None
            return
        ui_nav.tap_xy = tap
        active = LocalAutoPlay(serial, print)
        # Drive the recovered step function in this session's stoppable thread.
        active.mode, active.target = args.repeat, args.target
        active.gem_restart = args.challenge != "stop"
        active.gem_limit = args.gems if args.challenge == "limit" else 0
        print(f"Play again enabled ({args.repeat}).")
        thread = threading.Thread(target=step_loop, name="play-again", daemon=True)
        thread.start()
        event_thread = threading.Thread(target=event_loop, name="event-close", daemon=True)
        event_thread.start()
        yield active
    finally:
        done.set()
        if active:
            active.mode = "off"
        if event_thread and event_thread.ident is not None:
            event_thread.join(timeout=5)
        if thread:
            thread.join(timeout=7)
        for path in installed:
            protocol.adb_run(adb, serial, "shell", "rm", "-f", path, check=False)

