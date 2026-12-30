from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Iterable, Mapping
MASK64 = (1 << 64) - 1

class MissingRandomRecord(RuntimeError):
    pass

class UnsupportedRandomSemantics(RuntimeError):
    pass

class RecordedRandomOracle:

    def __init__(self, records: Iterable[Mapping[str, Any]]) -> None:
        self._values: dict[tuple[int, str], list[Any]] = {}
        for row in records:
            tick, stream = (row['tick'], row['stream'])
            if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
                raise ValueError('random record tick must be a non-negative integer')
            if not isinstance(stream, str) or not stream:
                raise ValueError('random record stream must be a nonempty string')
            self._values.setdefault((tick, stream), []).append(row['value'])
        self.reset()

    def reset(self) -> None:
        self._positions: dict[tuple[int, str], int] = {}

    def __call__(self, tick: int, stream: str) -> Any:
        key = (tick, stream)
        values = self._values.get(key, ())
        position = self._positions.get(key, 0)
        if position >= len(values):
            raise MissingRandomRecord(f'missing random record: tick={tick} stream={stream!r} draw={position}')
        self._positions[key] = position + 1
        return values[position]

@dataclass
class DeterministicRng:
    seed: int

    def __post_init__(self) -> None:
        self.state = int(self.seed) & MASK64

    def next_u64(self) -> int:
        self.state = self.state + 11400714819323198485 & MASK64
        z = self.state
        z = (z ^ z >> 30) * 13787848793156543929 & MASK64
        z = (z ^ z >> 27) * 10723151780598845931 & MASK64
        return (z ^ z >> 31) & MASK64

    def randint(self, upper_exclusive: int) -> int:
        if upper_exclusive <= 0:
            raise ValueError('upper_exclusive must be positive')
        return self.next_u64() % int(upper_exclusive)

    def fork(self, stream_id: int) -> 'DeterministicRng':
        return DeterministicRng(self.next_u64() ^ int(stream_id) & MASK64)
__all__ = ['DeterministicRng', 'MissingRandomRecord', 'RecordedRandomOracle', 'UnsupportedRandomSemantics']
