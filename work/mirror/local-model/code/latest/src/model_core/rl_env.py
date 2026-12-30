from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
import multiprocessing as mp
from pathlib import Path
import random
import sys
import traceback
from typing import Any, Mapping, Protocol, Sequence
from .cards import CardRegistry, default_registry
from .engine import BattleEngine
from .headless import require_training_backend
from .model import Action, Team, UnitKind
from .observation import encode_state
from .sc_data import registry_from_logic_tables
GRID_X = 18
GRID_Y = 32
CARD_SLOTS = 4
WAIT_ACTION = 0
CELLS_PER_SLOT = GRID_X * GRID_Y
ACTION_COUNT = 1 + CARD_SLOTS * CELLS_PER_SLOT
ENVIRONMENTS_CONSTRUCTED = 0
TRAINING_USE_UNSUPPORTED = "CoreEnv z30160a Python z038588/z1ad244 model_core.headless.select_backend('native-libg', require_admissible=True)ze6613f native libgz87525fPython zed384b"

def reject_training_use() -> None:
    require_training_backend()
    raise RuntimeError(TRAINING_USE_UNSUPPORTED)
DEFAULT_TIME_LIMIT = 3600

class RewardMode(str, Enum):
    SPARSE = 'sparse'
    TOWER_HP = 'tower_hp'
    CROWNS = 'crowns'

@dataclass(frozen=True)
class ActionParts:
    slot: int
    x: float
    y: float
    cell: int

def decode_action_id(action_id: int, team: Team=Team.BLUE) -> ActionParts | None:
    if isinstance(action_id, bool) or not isinstance(action_id, int):
        raise ValueError('action_id must be an integer')
    if action_id == WAIT_ACTION:
        return None
    if not 0 < action_id < ACTION_COUNT:
        raise ValueError(f'action_id must be in [0, {ACTION_COUNT})')
    team = Team(int(team))
    index = action_id - 1
    slot, cell = divmod(index, CELLS_PER_SLOT)
    x = cell % GRID_X + 0.5
    y = cell // GRID_X + 0.5
    return ActionParts(slot=slot, x=float(x), y=float(y), cell=cell)

def encode_action_parts(slot: int, x: float, y: float) -> int:
    if isinstance(slot, bool) or not isinstance(slot, int) or (not 0 <= slot < CARD_SLOTS):
        raise ValueError(f'slot must be in [0, {CARD_SLOTS})')
    if not math.isfinite(float(x)) or not math.isfinite(float(y)):
        raise ValueError('x/y must be finite')
    cell_x = int(math.floor(float(x)))
    cell_y = int(math.floor(float(y)))
    if not 0 <= cell_x < GRID_X or not 0 <= cell_y < GRID_Y:
        raise ValueError('position is outside the arena')
    return 1 + slot * CELLS_PER_SLOT + cell_y * GRID_X + cell_x

def _team_key(value: Any) -> Team:
    if isinstance(value, Team):
        return value
    if isinstance(value, bool):
        raise ValueError('team cannot be a boolean')
    if isinstance(value, int):
        return Team(value)
    if isinstance(value, str):
        normalized = value.strip().upper()
        if normalized in {'0', 'BLUE'}:
            return Team.BLUE
        if normalized in {'1', 'RED'}:
            return Team.RED
    raise ValueError(f'invalid team: {value!r}')

def _normalise_decks(decks: Mapping[Any, Sequence[str]] | None) -> dict[Team, list[str]] | None:
    if decks is None:
        return None
    result: dict[Team, list[str]] = {}
    for side, cards in decks.items():
        result[_team_key(side)] = [str(card) for card in cards]
    return result

class Policy(Protocol):

    def act(self, env: 'CoreEnv', team: Team) -> int:
        ...

class WaitPolicy:

    def act(self, env: 'CoreEnv', team: Team) -> int:
        return WAIT_ACTION

class RandomPolicy:

    def __init__(self, seed: int=0, *, wait_probability: float=0.15) -> None:
        if not 0.0 <= wait_probability <= 1.0:
            raise ValueError('wait_probability must be in [0, 1]')
        self.rng = random.Random(int(seed))
        self.wait_probability = float(wait_probability)

    def act(self, env: 'CoreEnv', team: Team) -> int:
        legal = env.legal_action_ids(team)
        if len(legal) == 1 or self.rng.random() < self.wait_probability:
            return WAIT_ACTION
        return int(self.rng.choice(legal[1:]))

class CoreEnv:

    def __init__(self, registry: CardRegistry | None=None, *, seed: int=0, decks: Mapping[Any, Sequence[str]] | None=None, time_limit: int=DEFAULT_TIME_LIMIT, reward_mode: RewardMode | str=RewardMode.SPARSE, controlled_team: Team | int | str=Team.BLUE, auto_opponent: bool=False, opponent: Policy | str | None=None, include_action_mask: bool=True, emit_events: bool=True, max_entities: int=64, ticks_per_second: int=20, for_training: bool=False) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError('seed must be an integer')
        if isinstance(time_limit, bool) or not isinstance(time_limit, int) or time_limit <= 0:
            raise ValueError('time_limit must be a positive integer')
        global ENVIRONMENTS_CONSTRUCTED
        if for_training:
            reject_training_use()
        self.for_training = bool(for_training)
        self.registry = registry or default_registry()
        self.seed = int(seed)
        self.decks = _normalise_decks(decks)
        self.time_limit = int(time_limit)
        self.reward_mode = RewardMode(reward_mode)
        self.controlled_team = _team_key(controlled_team)
        self.include_action_mask = bool(include_action_mask)
        self.emit_events = bool(emit_events)
        self.max_entities = int(max_entities)
        self.ticks_per_second = int(ticks_per_second)
        if self.ticks_per_second <= 0:
            raise ValueError('ticks_per_second must be positive')
        self.auto_opponent = bool(auto_opponent)
        self.opponent_policy: Policy | None = self._make_opponent(opponent)
        self._rng = random.Random(self.seed ^ 1592614637)
        self.engine = self._new_engine()
        ENVIRONMENTS_CONSTRUCTED += 1
        self._episode_steps = 0
        self._last_tower_potential = self._tower_potential()
        self._last_crowns = {team: self.engine.state.players[team].crowns for team in Team}
        self._last_info: dict[str, Any] = {}

    @staticmethod
    def _make_opponent(opponent: Policy | str | None) -> Policy | None:
        if opponent is None:
            return None
        if isinstance(opponent, str):
            normalized = opponent.strip().lower()
            if normalized in {'wait', 'none', 'noop'}:
                return WaitPolicy()
            if normalized == 'random':
                return RandomPolicy(seed=0)
            raise ValueError(f'unknown opponent policy: {opponent!r}')
        if callable(getattr(opponent, 'act', None)):
            return opponent
        raise ValueError("opponent must be 'wait', 'random', a Policy, or None")

    def _new_engine(self) -> BattleEngine:
        if self.for_training:
            reject_training_use()
        return BattleEngine(self.registry, seed=self.seed, time_limit=self.time_limit, decks=self.decks, ticks_per_second=self.ticks_per_second)

    @property
    def tick(self) -> int:
        return self.engine.state.tick

    @property
    def done(self) -> bool:
        return bool(self.engine.state.terminal or self.engine.state.tick >= self.time_limit)

    @property
    def state(self):
        return self.engine.state

    def _tower_potential(self) -> float:
        state = self.engine.state
        blue = sum((max(0, tower.hp) / max(1, tower.max_hp) for tower in state.towers.values() if tower.team is Team.BLUE))
        red = sum((max(0, tower.hp) / max(1, tower.max_hp) for tower in state.towers.values() if tower.team is Team.RED))
        return (blue - red) / 6.0

    def _crown_values(self) -> dict[Team, int]:
        return {team: self.engine.state.players[team].crowns for team in Team}

    def reset(self, *, seed: int | None=None, decks: Mapping[Any, Sequence[str]] | None=None) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError('seed must be an integer')
            self.seed = int(seed)
            self._rng = random.Random(self.seed ^ 1592614637)
            if isinstance(self.opponent_policy, RandomPolicy):
                self.opponent_policy = RandomPolicy(self.seed)
        if decks is not None:
            self.decks = _normalise_decks(decks)
        self.engine = self._new_engine()
        self._episode_steps = 0
        self._last_tower_potential = self._tower_potential()
        self._last_crowns = self._crown_values()
        info = {'seed': self.seed, 'tick': self.tick, 'decks': {int(team): list(cards) for team, cards in (self.decks or {}).items()}, 'controlled_team': int(self.controlled_team), 'reward_mode': self.reward_mode.value, 'legal_action_count': len(self.legal_action_ids(self.controlled_team)), 'training_admissible': False, 'parity_status': 'reconstruction_only'}
        self._last_info = info
        return (self.observe(), info)

    def observe(self, team: Team | int | str | None=None) -> dict[str, Any]:
        side = self.controlled_team if team is None else _team_key(team)
        observation = encode_state(self.engine.state, side, max_entities=self.max_entities, registry=self.registry)
        observation.update({'team': [float(int(side))], 'episode_steps': [float(self._episode_steps)], 'seed': [float(self.seed)], 'training_admissible': False, 'parity_status': 'reconstruction_only', 'reward_mode': self.reward_mode.value})
        if self.include_action_mask:
            observation['legal_action_mask'] = [float(value) for value in self._action_mask(side)]
            observation['legal_action_count'] = [float(sum(observation['legal_action_mask']))]
        return observation

    def _action_mask(self, team: Team) -> list[int]:
        mask = [0] * ACTION_COUNT
        for action_id in self.legal_action_ids(team):
            mask[action_id] = 1
        return mask

    def legal_action_ids(self, team: Team | int | str | None=None) -> list[int]:
        side = self.controlled_team if team is None else _team_key(team)
        player = self.engine.state.players[side]
        legal: list[int] = [WAIT_ACTION]
        for slot, card_id in enumerate(player.hand[:CARD_SLOTS]):
            try:
                card = self.registry.get(card_id)
            except KeyError:
                continue
            if player.elixir + 1e-09 < card.elixir:
                continue
            spell = card.kind is UnitKind.SPELL
            for y_index in range(GRID_Y):
                if not spell:
                    if side is Team.BLUE and y_index >= GRID_Y // 2:
                        continue
                    if side is Team.RED and y_index < GRID_Y // 2:
                        continue
                base = 1 + slot * CELLS_PER_SLOT + y_index * GRID_X
                legal.extend(range(base, base + GRID_X))
        return legal

    def sample_action(self, team: Team | int | str | None=None) -> int:
        side = self.controlled_team if team is None else _team_key(team)
        legal = self.legal_action_ids(side)
        if len(legal) == 1:
            return WAIT_ACTION
        return int(self._rng.choice(legal[1:]))

    def _parse_action_request(self, request: Any) -> dict[Team, int]:
        if request is None:
            return {}
        if isinstance(request, int) and (not isinstance(request, bool)):
            return {self.controlled_team: request}
        if isinstance(request, Mapping):
            if 'action_id' in request or 'team' in request:
                team = _team_key(request.get('team', self.controlled_team))
                action_id = request.get('action_id', WAIT_ACTION)
                return {team: int(action_id)}
            parsed: dict[Team, int] = {}
            for raw_team, raw_action in request.items():
                team = _team_key(raw_team)
                if isinstance(raw_action, Mapping):
                    parsed[team] = int(raw_action.get('action_id', WAIT_ACTION))
                else:
                    parsed[team] = int(raw_action)
            return parsed
        raise ValueError('step expects an action id, a mapping of teams to action ids, or None')

    def _resolve_actions(self, request: Any) -> dict[Team, int]:
        actions = self._parse_action_request(request)
        if self.auto_opponent:
            opponent = self.controlled_team.opponent
            if opponent not in actions:
                policy = self.opponent_policy or WaitPolicy()
                actions[opponent] = int(policy.act(self, opponent))
        for team, action_id in actions.items():
            if isinstance(action_id, bool) or not isinstance(action_id, int):
                raise ValueError('action ids must be integers')
            if action_id == WAIT_ACTION:
                continue
            if not 0 < action_id < ACTION_COUNT:
                raise ValueError(f'action_id must be in [0, {ACTION_COUNT})')
            decode_action_id(action_id, team)
        return actions

    def _team_rewards(self, *, done: bool) -> dict[Team, float]:
        if done:
            winner = self.engine.state.winner
            rewards = {Team.BLUE: 1.0 if winner is Team.BLUE else -1.0 if winner is Team.RED else 0.0, Team.RED: 1.0 if winner is Team.RED else -1.0 if winner is Team.BLUE else 0.0}
        else:
            rewards = {Team.BLUE: 0.0, Team.RED: 0.0}
        if self.reward_mode is RewardMode.TOWER_HP:
            potential = self._tower_potential()
            delta = potential - self._last_tower_potential
            rewards[Team.BLUE] += delta
            rewards[Team.RED] -= delta
            self._last_tower_potential = potential
        elif self.reward_mode is RewardMode.CROWNS:
            current = self._crown_values()
            blue_delta = current[Team.BLUE] - self._last_crowns[Team.BLUE]
            red_delta = current[Team.RED] - self._last_crowns[Team.RED]
            rewards[Team.BLUE] += float(blue_delta - red_delta)
            rewards[Team.RED] += float(red_delta - blue_delta)
            self._last_crowns = current
        return rewards

    def step(self, request: Any=None) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError('episode is done; call reset() before step()')
        resolved = self._resolve_actions(request)
        engine_actions = []
        for team, action_id in resolved.items():
            if action_id == WAIT_ACTION:
                continue
            parts = decode_action_id(action_id, team)
            assert parts is not None
            engine_actions.append(Action(tick=self.engine.state.tick, team=team, slot=parts.slot, x=parts.x, y=parts.y))
        engine_actions.sort(key=lambda item: (int(item.team), item.slot))
        events = self.engine.step(engine_actions).events
        self._episode_steps += 1
        terminal = bool(self.engine.state.terminal)
        truncated = bool(not terminal and self.engine.state.tick >= self.time_limit)
        done = bool(terminal or truncated)
        rewards = self._team_rewards(done=done)
        played = {(int(event.data.get('team', -1)), int(event.data.get('slot', -1))) for event in events if event.type == 'card_played'}
        action_results = []
        for team, action_id in resolved.items():
            if action_id == WAIT_ACTION:
                action_results.append({'team': int(team), 'action_id': 0, 'accepted': True, 'wait': True})
                continue
            parts = decode_action_id(action_id, team)
            assert parts is not None
            action_results.append({'team': int(team), 'action_id': action_id, 'accepted': (int(team), parts.slot) in played, 'slot': parts.slot, 'x': parts.x, 'y': parts.y})
        rejected = [dict(event.data) for event in events if event.type in {'action_rejected', 'ability_rejected'}]
        info = {'tick': self.engine.state.tick, 'episode_steps': self._episode_steps, 'winner': None if self.engine.state.winner is None else int(self.engine.state.winner), 'terminal': terminal, 'truncated': truncated, 'terminal_reason': self.engine.state.terminal_reason, 'event_count': len(events), 'events': [{'tick': event.tick, 'type': event.type, 'data': dict(event.data)} for event in events] if self.emit_events else [], 'action_results': action_results, 'rejected': rejected, 'team_rewards': {int(team): value for team, value in rewards.items()}, 'training_admissible': False, 'parity_status': 'reconstruction_only'}
        self._last_info = info
        return (self.observe(), float(rewards[self.controlled_team]), done, truncated, info)

    @staticmethod
    def observation_spec(*, include_action_mask: bool=True) -> dict[str, Any]:
        spec = {'action_count': ACTION_COUNT, 'grid': [GRID_X, GRID_Y], 'card_slots': CARD_SLOTS, 'entity_features': [64, 10], 'projectile_features': [64, 6], 'area_effect_features': [32, 7], 'buff_features': [64, 8]}
        if include_action_mask:
            spec['legal_action_mask'] = [ACTION_COUNT]
        return spec

def _env_worker(conn, env_kwargs: Mapping[str, Any]) -> None:
    try:
        env = CoreEnv(**dict(env_kwargs))
        conn.send(('ready', None))
        while True:
            try:
                command, payload = conn.recv()
            except EOFError:
                return
            if command == 'close':
                return
            try:
                if command == 'reset':
                    response = env.reset(**payload or {})
                elif command == 'step':
                    response = env.step(payload)
                elif command == 'observe':
                    response = env.observe()
                elif command == 'sample':
                    response = env.sample_action()
                else:
                    raise ValueError(f'unknown worker command: {command!r}')
                conn.send(('ok', response))
            except Exception:
                conn.send(('error', traceback.format_exc()))
    except Exception:
        try:
            conn.send(('error', traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass

class SubprocessVecEnv:

    def __init__(self, num_envs: int=1, *, env_kwargs: Mapping[str, Any] | None=None, start_method: str | None=None) -> None:
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError('num_envs must be a positive integer')
        self.num_envs = int(num_envs)
        self.closed = False
        self._ctx = mp.get_context(start_method or self._default_start_method())
        self._conns = []
        self._processes = []
        kwargs = dict(env_kwargs or {})
        for index in range(self.num_envs):
            parent, child = self._ctx.Pipe()
            process = self._ctx.Process(target=_env_worker, args=(child, kwargs), name=f'core-env-{index}', daemon=True)
            process.start()
            child.close()
            self._conns.append(parent)
            self._processes.append(process)
        try:
            for conn in self._conns:
                if not conn.poll(30.0):
                    raise TimeoutError('worker did not become ready within 30 seconds')
                status, data = conn.recv()
                if status != 'ready':
                    raise RuntimeError(f'worker failed to initialise: {data}')
        except Exception:
            self.close(force=True)
            raise

    @staticmethod
    def _default_start_method() -> str:
        available = mp.get_all_start_methods()
        return 'fork' if sys.platform != 'win32' and 'fork' in available else 'spawn'

    def _broadcast(self, command: str, payloads: Sequence[Any]) -> list[Any]:
        if self.closed:
            raise RuntimeError('vector env is closed')
        if len(payloads) != self.num_envs:
            raise ValueError(f'expected {self.num_envs} payloads, got {len(payloads)}')
        for conn, payload in zip(self._conns, payloads):
            conn.send((command, payload))
        responses = []
        for conn in self._conns:
            if not conn.poll(120.0):
                raise TimeoutError('worker did not respond within 120 seconds')
            status, data = conn.recv()
            if status != 'ok':
                raise RuntimeError(f'worker error:\n{data}')
            responses.append(data)
        return responses

    def reset(self, seeds: Sequence[int | None] | None=None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if seeds is None:
            seeds = [None] * self.num_envs
        if len(seeds) != self.num_envs:
            raise ValueError(f'expected {self.num_envs} seeds, got {len(seeds)}')
        responses = self._broadcast('reset', [{'seed': seed} for seed in seeds])
        observations = [response[0] for response in responses]
        infos = [response[1] for response in responses]
        return (observations, infos)

    def step(self, actions: Sequence[Any]) -> tuple[list[dict[str, Any]], list[float], list[bool], list[bool], list[dict[str, Any]]]:
        responses = self._broadcast('step', list(actions))
        observations = [response[0] for response in responses]
        rewards = [response[1] for response in responses]
        dones = [response[2] for response in responses]
        truncateds = [response[3] for response in responses]
        infos = [response[4] for response in responses]
        return (observations, rewards, dones, truncateds, infos)

    def sample_actions(self) -> list[int]:
        return [int(response) for response in self._broadcast('sample', [None] * self.num_envs)]

    def close(self, *, force: bool=False) -> None:
        if self.closed:
            return
        self.closed = True
        if not force:
            for conn in self._conns:
                try:
                    conn.send(('close', None))
                except (BrokenPipeError, EOFError, OSError):
                    pass
        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass
        for process in self._processes:
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        self._conns = []
        self._processes = []

    def __enter__(self) -> 'SubprocessVecEnv':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __len__(self) -> int:
        return self.num_envs

def load_registry(logic_dir: str | Path | None=None, cards_path: str | Path | None=None) -> CardRegistry:
    if logic_dir and cards_path:
        raise ValueError('logic_dir and cards_path are mutually exclusive')
    if cards_path:
        return CardRegistry.from_json(cards_path)
    if logic_dir:
        return registry_from_logic_tables(logic_dir)
    return default_registry()
__all__ = ['ACTION_COUNT', 'CARD_SLOTS', 'CELLS_PER_SLOT', 'DEFAULT_TIME_LIMIT', 'GRID_X', 'GRID_Y', 'WAIT_ACTION', 'ActionParts', 'Policy', 'RandomPolicy', 'RewardMode', 'CoreEnv', 'SubprocessVecEnv', 'WaitPolicy', 'decode_action_id', 'encode_action_parts', 'load_registry']
