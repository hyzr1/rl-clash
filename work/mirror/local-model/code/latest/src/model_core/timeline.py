from __future__ import annotations
from dataclasses import dataclass
import csv
from pathlib import Path

@dataclass(frozen=True)
class ElixirPhase:
    duration_ticks: int
    full_bar_ms: int

@dataclass(frozen=True)
class BattleTimeline:
    starting_elixir: float = 6.0
    phases: tuple[ElixirPhase, ...] = (ElixirPhase(120 * 20, 28000), ElixirPhase(120 * 20, 14000), ElixirPhase(60 * 20, 9300))

    @classmethod
    def from_csv(cls, path: str | Path, *, name: str='Default', ticks_per_second: int=20) -> 'BattleTimeline':
        rows = []
        active = False
        with Path(path).open(encoding='utf-8', newline='') as handle:
            for row in csv.DictReader(handle):
                if row.get('Name') == 'string':
                    continue
                row_name = row.get('Name') or ''
                if row_name == name:
                    active = True
                    rows.append(row)
                    continue
                if active and (not row_name):
                    rows.append(row)
                    continue
                if active and row_name:
                    break
        if not rows:
            raise ValueError(f'timeline {name!r} not found in {path}')
        first = rows[0]
        phases = []
        for row in rows:
            try:
                seconds = int(row.get('SectionLength') or 0)
                full_bar_ms = int(row.get('ElixirFullBarMS') or 0)
            except ValueError as exc:
                raise ValueError(f'invalid timeline row for {name!r}') from exc
            if seconds <= 0 or full_bar_ms <= 0:
                continue
            phases.append(ElixirPhase(seconds * ticks_per_second, full_bar_ms))
        if not phases:
            raise ValueError(f'timeline {name!r} has no valid phases')
        try:
            starting = float(first.get('StartingElixir') or 0)
        except ValueError as exc:
            raise ValueError(f'invalid starting elixir for {name!r}') from exc
        return cls(starting_elixir=starting, phases=tuple(phases))

    @property
    def duration_ticks(self) -> int:
        return sum((phase.duration_ticks for phase in self.phases))

    def gain_for_tick(self, tick: int, ticks_per_second: int) -> float:
        elapsed = tick
        phase = self.phases[-1]
        for candidate in self.phases:
            if elapsed < candidate.duration_ticks:
                phase = candidate
                break
            elapsed -= candidate.duration_ticks
        tick_ms = 1000.0 / ticks_per_second
        return 10.0 * tick_ms / phase.full_bar_ms

    def phase_index(self, tick: int) -> int:
        remaining = max(0, int(tick))
        for index, phase in enumerate(self.phases):
            if remaining < phase.duration_ticks:
                return index
            remaining -= phase.duration_ticks
        return len(self.phases) - 1

    def phase_name(self, tick: int) -> str:
        index = self.phase_index(tick)
        if index == 0:
            return 'normal'
        if index == 1:
            return 'overtime'
        return 'tiebreak'
