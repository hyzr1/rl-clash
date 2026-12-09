from __future__ import annotations
import json
import os
import re
import subprocess
import threading
import time
from collections import deque
REMOTE = '/data/local/tmp/fast_tap'

def touch_device(adb, serial) -> tuple[str, int | None, int | None]:
    out = subprocess.run([str(adb), '-s', serial, 'shell', 'getevent -pl'], capture_output=True, text=True, timeout=10).stdout
    for block in re.split('\\nadd device \\d+: ', '\n' + out):
        path = block.split('\n', 1)[0].strip()
        x = re.search('ABS_MT_POSITION_X\\s*:.*?max (\\d+)', block)
        y = re.search('ABS_MT_POSITION_Y\\s*:.*?max (\\d+)', block)
        if path.startswith('/dev/input/') and x and y:
            return (path, int(x.group(1)), int(y.group(1)))
    return ('/dev/input/event1', None, None)

class Tapper:

    def __init__(self, adb, serial, width: int, height: int):
        self.mode = os.environ.get('CR_TAP_MODE', 'place')
        drag = self.mode == 'drag'
        self.gap = int(os.environ.get('CR_TAP_GAP_MS', '3' if drag else '8'))
        self.hold = int(os.environ.get('CR_TAP_HOLD_MS', '10' if drag else '16'))
        self.spacing = int(os.environ.get('CR_TAP_SPACING_MS', '20'))
        self.free_at = 0.0
        self.width, self.height = (width, height)
        self.human = None
        self.virtual = False
        self.busy_hover_until = 0.0
        self.delayed_by_hover: list[float] = []
        self.write_lock = threading.Lock()
        path, max_x, max_y = touch_device(adb, serial)
        self.scale = ((max_x + 1) / width if max_x else 1.0, (max_y + 1) / height if max_y else 1.0)
        self.path = path
        from mac_profile import root_shell
        self.process = subprocess.Popen([str(adb), '-s', serial, 'shell', root_shell(f'{REMOTE} {path}', adb, serial)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        ready = self.process.stdout.readline()
        if '"ready"' not in ready:
            self.process.kill()
            raise RuntimeError(f'fast_tap did not start on {path}: {ready.strip()!r}')
        self.process.stdin.write('version\n')
        self.process.stdin.flush()
        version = self.process.stdout.readline()
        if '"version"' not in version:
            self.process.kill()
            raise RuntimeError('fast_tap on the device is out of date (rebuild: start-consoles.sh)')
        try:
            self.version = int(json.loads(version).get('version', 2))
        except ValueError:
            self.version = 2
        self.sent: deque[float] = deque()
        self.timings: deque[dict] = deque(maxlen=200)
        self.count = 0
        self.lock = threading.Lock()
        threading.Thread(target=self._acks, daemon=True).start()

    def describe(self) -> str:
        return f'fast_tap v{self.version} on {self.path}, {self.mode} gap {self.gap} ms hold {self.hold} ms, {self.spacing} ms between gestures' + (", human touches (pressure, size, direction on fast_tap's touchscreen)" if self.human else '')

    def set_human(self, on: bool) -> str:
        if not on:
            self.human = None
            return ''
        if self.version < 6:
            return f'fast_tap v{self.version} on the device has no strokes (6 needed: press Start to rebuild it)'
        if not self.virtual:
            with self.write_lock:
                self.process.stdin.write(f'size {self.width} {self.height}\nvirtual {self.width} {self.height}\n')
                self.process.stdin.flush()
            with self.lock:
                self.sent.extend([time.time(), time.time()])
                self.count += 2
            self.virtual = True
            self.scale = (1.0, 1.0)
        import human_touch
        self.human = human_touch.Finger(self.width, self.height)
        return ''

    def tile_size(self) -> tuple[float, float] | None:
        try:
            from native_core.mumu_live_actions import ScreenLayout
            import layout_fix
            layout = ScreenLayout.from_size(int(self.width), int(self.height))
            return ((layout.arena_right - layout.arena_left) / 18, (layout.arena_bottom - layout.arena_top) / 32)
        except Exception:
            return None

    def card_size(self) -> tuple[float, float]:
        width, height = (self.width, self.height)
        viewport = min(float(width), height * 9 / 16) if width / height > 0.8 else float(width)
        return (viewport * 0.15, height * 0.065)

    def _acks(self) -> None:
        answered = 0
        for line in self.process.stdout:
            if not line.startswith('{'):
                continue
            with self.lock:
                sent = self.sent.popleft() if self.sent else None
            answered += 1
            try:
                body = json.loads(line)
            except ValueError:
                continue
            self.timings.append({'gesture_ms': body.get('us', 0) / 1000.0, 'ack_ms': (time.time() - sent) * 1000.0 if sent else None, 'n': answered})

    def timing_of(self, n: int) -> dict | None:
        return next((t for t in reversed(tuple(self.timings)) if t.get('n') == n), None)

    def alive(self) -> bool:
        return self.process.poll() is None

    def play(self, hand_point, target_point, at_us: int | None=None, wait_ms: float=0.0) -> float:
        if self.human is not None:
            import human_touch
            strokes = self.human.play(hand_point, target_point, self.card_size(), self.tile_size())
            line = human_touch.line(strokes)
            if at_us is not None:
                line = f'at {int(at_us)} {line}'
            return self._send(line, human_touch.PLAY_MS + max(0.0, wait_ms), play=True)
        (x0, y0), (x1, y1) = (hand_point, target_point)
        sx, sy = self.scale
        x0, x1 = (round(x0 * sx), round(x1 * sx))
        y0, y1 = (round(y0 * sy), round(y1 * sy))
        verb = 'drag' if self.mode == 'drag' else 'placeh'
        line = f'{verb} {x0} {y0} {x1} {y1} {self.gap} {self.hold}\n'
        if at_us is not None and self.version >= 3:
            line = f'at {int(at_us)} {line}'
        duration = (self.gap + 1) * self.hold if self.mode == 'drag' else 2 * self.hold + self.gap
        return self._send(line, duration + max(0.0, wait_ms), play=True)

    def _write(self, line: str) -> None:
        with self.write_lock:
            try:
                self.process.stdin.write(line)
                self.process.stdin.flush()
            except (OSError, ValueError):
                pass

    def _send(self, line: str, duration_ms: float, play: bool=False) -> float:
        with self.lock:
            now = time.time()
            at = max(now, self.free_at)
            if play and self.busy_hover_until > now and (at > now):
                self.delayed_by_hover.append((at - now) * 1000.0)
            self.free_at = at + (duration_ms + self.spacing) / 1000.0
            self.sent.append(at)
            self.count += 1
        if at <= now:
            self._write(line)
        else:
            threading.Timer(at - now, self._write, (line,)).start()
        return at

    def select(self, hand_point) -> float:
        if self.human is not None:
            import human_touch
            strokes = self.human.hover(hand_point, self.card_size(), 30.0)
            return self._send(human_touch.line(strokes), human_touch.duration_ms(strokes), play=True)
        x, y = hand_point
        sx, sy = self.scale
        return self._send(f'taph {round(x * sx)} {round(y * sy)} {self.hold}\n', self.hold, play=True)

    def place(self, target_point, at_us: int | None=None, wait_ms: float=0.0) -> float:
        import human_touch
        whole = human_touch.PLAY_MS if self.human is not None else 2 * self.hold + self.gap
        if self.human is not None:
            tile = self.human.tile_point(target_point, self.tile_size())
            hold = 16
            line = human_touch.line([self.human.stroke(tile[0], tile[1], hold)])
        else:
            hold = self.hold
            x, y = target_point
            sx, sy = self.scale
            line = f'taph {round(x * sx)} {round(y * sy)} {hold}\n'
        lead_us = int((whole - hold) * 1000)
        if at_us is not None and self.version >= 3:
            return self._send(f'at {int(at_us) + lead_us} {line}', hold + max(0.0, wait_ms) + lead_us / 1000, play=True)
        with self.lock:
            self.free_at = max(self.free_at, time.time() + lead_us / 1000000.0)
        return self._send(line, hold, play=True)

    def tap(self, point) -> float:
        if self.human is not None:
            import human_touch
            return self._send(human_touch.line(self.human.button(point)), 34, play=True)
        x, y = point
        sx, sy = self.scale
        line = f'tap {round(x * sx)} {round(y * sy)}\n'
        return self._send(line, 34)

    def hover(self, hand_point, max_ms: float=200.0) -> float | None:
        if self.human is None or self.free_at > time.time() or time.time() < getattr(self, 'selected_until', 0.0):
            return None
        import human_touch
        strokes = self.human.hover(hand_point, self.card_size(), max_ms)
        took = human_touch.duration_ms(strokes)
        sent = self._send(human_touch.line(strokes), took)
        self.busy_hover_until = sent + (took + self.spacing) / 1000.0
        return sent

    def close(self) -> None:
        try:
            self.process.stdin.write('quit\n')
            self.process.stdin.flush()
        except (OSError, ValueError):
            pass
        self.process.kill()
