"""Keep live frame delivery and MuMu touch I/O off the policy's critical path."""
import json
import queue
import subprocess
import threading
import time

class LatestFrames:
    def __init__(self, source):
        self.cv = threading.Condition()
        self.latest = None
        self.closed = False
        self.dropped = 0
        self.thread = threading.Thread(target=self.read, args=(source,), daemon=True)
        self.thread.start()

    def read(self, source):
        try:
            for line in source:
                if '"mumu_live_frame"' not in line:
                    continue
                captured = time.perf_counter()
                with self.cv:
                    if self.latest is not None:
                        self.dropped += 1
                    self.latest = (captured, line)
                    self.cv.notify()
        finally:
            with self.cv:
                self.closed = True
                self.cv.notify_all()

    def until(self, stop, deadline):
        while not stop.is_set() and time.monotonic() < deadline:
            with self.cv:
                self.cv.wait_for(lambda: self.latest is not None or self.closed,
                                 timeout=min(0.1, max(0, deadline - time.monotonic())))
                item, self.latest = self.latest, None
                if item is None and self.closed:
                    return
            if item is not None and not stop.is_set():
                yield item


class TouchChannel:
    def __init__(self, protocol, adb, serial, fast_tap, remote):
        self.protocol, self.adb, self.serial = protocol, adb, serial
        self.remote = remote
        self.process = None
        self.installed = False
        self.native = False
        try:
            from tapper import touch_device
            device, max_x, max_y = touch_device(adb, serial)
            if max_x is None or max_y is None:
                raise RuntimeError("MuMu touchscreen detection returned no coordinate range.")
            self.scale = ((max_x + 1) / 900, (max_y + 1) / 2000)
            self.protocol.adb_run(adb, serial, "push", str(fast_tap), remote)
            self.installed = True
            self.protocol.adb_run(adb, serial, "shell", "chmod", "755", remote)
            self.start_shell(self.protocol.root_command(f"{remote} {device}"))
            ready = self.readline(3)
            if '"ready"' not in ready:
                raise RuntimeError("fast_tap did not report ready.")
            self.write("version")
            if int(json.loads(self.readline(2))["version"]) < 2:
                raise RuntimeError("fast_tap has an unsupported protocol.")
            self.native = True
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
            self.close_process()
            print(f"Native touch unavailable ({error}). Using Android touch.")
            try:
                self.start_shell()
                self.write("echo ARENA_READY")
                if self.readline(3) != "ARENA_READY":
                    raise RuntimeError("The Android touch shell did not start.")
            except BaseException:
                self.close()
                raise

    def start_shell(self, command=None):
        args = [str(self.adb), "-s", self.serial, "shell", "-T"]
        if command:
            args.append(command)
        self.replies = queue.Queue()
        self.process = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW,
        )

        def collect(pipe, replies):
            for line in pipe:
                replies.put(line.strip())
            replies.put(None)

        threading.Thread(target=collect, args=(self.process.stdout, self.replies), daemon=True).start()

    def readline(self, seconds):
        try:
            reply = self.replies.get(timeout=seconds)
        except queue.Empty:
            raise RuntimeError("MuMu did not acknowledge the touch command.") from None
        if reply is None:
            raise RuntimeError("The MuMu touch channel closed.")
        return reply

    def write(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def send(self, points, *, retry=False):
        start = time.perf_counter()
        if self.native:
            sx, sy = self.scale
            coordinates = [str(round(coord * scale)) for x, y in points
                           for coord, scale in ((x, sx), (y, sy))]
            if len(points) == 2:
                # Leave time for the client to select the card before the tile tap.
                gesture, timing = ("drag", "6 12") if retry else ("placeh", "60 24")
                self.write(f"{gesture} {' '.join(coordinates)} {timing}")
            else:
                self.write("taph " + " ".join(coordinates) + " 16")
            reply = json.loads(self.readline(2))
            if reply.get("ok") is False or reply.get("error"):
                raise RuntimeError(f"MuMu rejected a touch: {reply}")
        else:
            if len(points) == 2:
                if retry:
                    coordinates = " ".join(str(coord) for point in points for coord in point)
                    command = f"cmd input swipe {coordinates} 100"
                else:
                    command = " && sleep 0.06 && ".join(f"cmd input tap {x} {y}" for x, y in points)
            else:
                (x, y), = points
                command = f"cmd input tap {x} {y}"
            self.write(command + "; echo ARENA_TAP_$?")
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                reply = self.readline(max(0.05, deadline - time.monotonic()))
                if reply == "ARENA_TAP_0":
                    break
                if reply.startswith("ARENA_TAP_"):
                    raise RuntimeError("Android's input command failed.")
            else:
                raise RuntimeError("Android did not acknowledge the touch.")
        return (time.perf_counter() - start) * 1000

    def close_process(self):
        if self.process is not None:
            proc, self.process = self.process, None
            try:
                if proc.poll() is None:
                    proc.stdin.close()
                    try:
                        proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3)
            finally:
                proc.stdin.close()
                proc.stdout.close()

    def close(self):
        try:
            self.close_process()
        finally:
            if self.installed:
                self.protocol.adb_run(self.adb, self.serial, "shell", "rm", "-f", self.remote,
                                      timeout=5, check=False)

