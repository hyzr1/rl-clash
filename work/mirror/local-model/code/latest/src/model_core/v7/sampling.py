from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from typing import Iterable, Iterator, Mapping, Sequence
SCHEMA = 'cr-il-sampling.v7'
REVISION = 'r3'
THREAT_VERSION = 'threat-v1'
U = 10
KAPPA = {'base': Fraction(3, 20), 'threat': Fraction(3, 5)}
KAPPA_FLOAT = {s: float(k) for s, k in KAPPA.items()}
WEIGHT = {s: float(1 / k) for s, k in KAPPA.items()}
BETA = {'per_owner': 20, 'pooled': 25}
PROFILE_VARIANT = 'pooled'
TAP_RESIDUE_COUNTS = (83, 937979, 404999, 334846, 331573, 327077, 326762, 322938, 237129, 81335)
TAP_RESIDUE_TOTAL = sum(TAP_RESIDUE_COUNTS)
TAP_RESIDUE_SHA256 = 'ed0dc181b957ef9596b05b77b93e3e2c4a811f43d7bc7722d08ab354ee6461b9'
P_TAP = tuple((Fraction(c, TAP_RESIDUE_TOTAL) for c in TAP_RESIDUE_COUNTS))
P_TAP_FLOAT = tuple((float(p) for p in P_TAP))
TWO64 = 1 << 64
ID_CLASS_DIVISOR = 1000000
FAMILY_AREA, FAMILY_PROJECTILE, FAMILY_CHARACTER = (3, 4, 5)
STATE_UNDERGROUND = 6

class SamplingError(ValueError):
    pass

def counts_sha256(counts: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps({'counts': list(counts)}, separators=(',', ':')).encode()).hexdigest()
if counts_sha256(TAP_RESIDUE_COUNTS) != TAP_RESIDUE_SHA256:
    raise SamplingError('TAP_RESIDUE_COUNTS do not match their frozen sha256')

def constants() -> dict:
    return {'schema': SCHEMA, 'revision': REVISION, 'U': U, 'KAPPA': {s: str(k) for s, k in KAPPA.items()}, 'BETA': dict(BETA), 'profile_variant': PROFILE_VARIANT, 'tap_residue_counts': list(TAP_RESIDUE_COUNTS), 'P_TAP_sha256': TAP_RESIDUE_SHA256, 'threat_version': THREAT_VERSION}

@dataclass(frozen=True)
class Profile:
    variant: str
    beta: int
    counts: tuple
    num: tuple
    den: int

    @property
    def q(self) -> tuple:
        return tuple((Fraction(n, self.den) for n in self.num))

    @property
    def q_float(self) -> list:
        return [n / self.den for n in self.num]

    def pi(self, stratum: str, residue: int) -> float:
        return float(KAPPA[stratum] * Fraction(self.num[residue], self.den))

    def record(self) -> dict:
        return {'variant': self.variant, 'beta': self.beta, 'n': list(self.counts), 'Q': self.q_float}

def residue_counts(tap_ticks: Iterable[int]) -> list:
    counts = [0] * 10
    for t in tap_ticks:
        counts[max(0, int(t)) % 10] += 1
    return counts

def make_profile(counts: Sequence[int], beta: int, variant: str=PROFILE_VARIANT) -> Profile:
    if len(counts) != 10 or any((int(c) < 0 for c in counts)):
        raise SamplingError(f'bad residue counts {counts!r}')
    if not isinstance(beta, int) or beta <= 0:
        raise SamplingError(f'beta must be a positive int, got {beta!r}')
    n = sum(counts)
    num = tuple((int(c) * TAP_RESIDUE_TOTAL + beta * nr for c, nr in zip(counts, TAP_RESIDUE_COUNTS)))
    den = (n + beta) * TAP_RESIDUE_TOTAL
    assert sum(num) == den
    return Profile(variant, beta, tuple((int(c) for c in counts)), num, den)

def global_profile() -> Profile:
    return Profile('global', 0, tuple(TAP_RESIDUE_COUNTS), tuple(TAP_RESIDUE_COUNTS), TAP_RESIDUE_TOTAL)

def game_profiles(taps_by_owner: Mapping[int, Iterable[int]], variant: str=PROFILE_VARIANT, beta: int | None=None) -> dict:
    counts = {o: residue_counts(taps_by_owner.get(o, ())) for o in (0, 1)}
    if variant == 'per_owner':
        b = BETA['per_owner'] if beta is None else beta
        return {o: make_profile(counts[o], b, variant) for o in (0, 1)}
    if variant == 'pooled':
        b = BETA['pooled'] if beta is None else beta
        both = [a + c for a, c in zip(counts[0], counts[1])]
        p = make_profile(both, b, variant)
        return {0: p, 1: p}
    raise SamplingError(f'unknown profile variant {variant!r}')

def inverse_cdf(profile: Profile, u1_int: int) -> int:
    if not 0 <= u1_int < TWO64:
        raise SamplingError('u1 out of range')
    lhs = u1_int * profile.den
    cum = 0
    for r, n in enumerate(profile.num):
        cum += n
        if lhs < cum * TWO64:
            return r
    raise SamplingError('inverse_cdf fell off the table')

def block_hash(tag: str, owner: int, block: int) -> bytes:
    return hashlib.sha256(f'il_wait_v7:{tag}:{int(owner)}:{int(block)}'.encode()).digest()

def block_draw(tag: str, owner: int, block: int) -> tuple:
    h = block_hash(tag, owner, block)
    return (int.from_bytes(h[0:8], 'big'), int.from_bytes(h[8:16], 'big'))

def below_kappa(u2_int: int, stratum: str) -> bool:
    k = KAPPA[stratum]
    return u2_int * k.denominator < k.numerator * TWO64

@dataclass(frozen=True)
class Block:
    tag: str
    owner: int
    block: int
    residue: int
    tick: int
    u1: int
    u2: int
    profile: Profile

    @property
    def u2_float(self) -> float:
        return self.u2 / TWO64

def draw_block(tag: str, owner: int, block: int, profile: Profile) -> Block:
    u1, u2 = block_draw(tag, owner, block)
    r = inverse_cdf(profile, u1)
    return Block(tag, int(owner), int(block), r, 10 * int(block) + r, u1, u2, profile)

def last_wait_tick(real_end_tick: int, native_stop_tick: int) -> int:
    real_end, stop = (int(real_end_tick), int(native_stop_tick))
    if real_end > stop:
        raise SamplingError(f'real_end_tick {real_end} > native_stop_tick {stop}')
    return min(real_end, stop - 1)

def iter_blocks(tag: str, owner: int, profile: Profile, real_end_tick: int, own_tap_ticks: Iterable[int], *, native_stop_tick: int) -> Iterator[Block]:
    own = {max(0, int(t)) for t in own_tap_ticks}
    last = last_wait_tick(real_end_tick, native_stop_tick)
    for k in range(0, max(last, 0) // 10 + 1):
        b = draw_block(tag, owner, k, profile)
        if b.tick < 1 or b.tick > last or b.tick in own:
            continue
        if not below_kappa(b.u2, 'threat'):
            continue
        yield b

@dataclass(frozen=True)
class WaitDecision:
    owner: int
    block: int
    tick: int
    stratum: str
    weight: float
    pi: float

    def wait_field(self) -> dict:
        return {'stratum': self.stratum, 'block': self.block, 'pi': self.pi, 'weight': self.weight}

def decide(block: Block, threat_bit: bool) -> WaitDecision | None:
    s = 'threat' if threat_bit else 'base'
    if not below_kappa(block.u2, s):
        return None
    return WaitDecision(block.owner, block.block, block.tick, s, WEIGHT[s], block.profile.pi(s, block.residue))

def candidate_record(block: Block, threat_bit: bool) -> list:
    return [block.owner, block.block, block.tick, bool(threat_bit)]

def sampling_record(profiles: Mapping[int, Profile], candidates: Sequence, card_cast_sha256: str | None, *, real_end_tick: int, native_stop_tick: int) -> dict:
    return {'U': U, 'KAPPA': {s: KAPPA_FLOAT[s] for s in KAPPA}, 'KAPPA_exact': {s: str(k) for s, k in KAPPA.items()}, 'P_TAP_sha256': TAP_RESIDUE_SHA256, 'BETA': profiles[0].beta, 'profile_variant': profiles[0].variant, 'Q': [profiles[0].q_float, profiles[1].q_float], 'n': [list(profiles[0].counts), list(profiles[1].counts)], 'threat_version': THREAT_VERSION, 'CARD_CAST_sha256': card_cast_sha256, 'schema': SCHEMA, 'revision': REVISION, 'real_end_tick': int(real_end_tick), 'native_stop_tick': int(native_stop_tick), 'last_wait_tick': last_wait_tick(real_end_tick, native_stop_tick), 'candidates': [list(c) for c in candidates]}

def plan_game(tag: str, taps_by_owner: Mapping[int, Iterable[int]], real_end_tick: int, variant: str=PROFILE_VARIANT, *, native_stop_tick: int) -> tuple:
    taps = {o: [max(0, int(t)) for t in taps_by_owner.get(o, ())] for o in (0, 1)}
    profiles = game_profiles(taps, variant)
    blocks = {o: list(iter_blocks(tag, o, profiles[o], real_end_tick, taps[o], native_stop_tick=native_stop_tick)) for o in (0, 1)}
    return (profiles, blocks)

def decision_residue(u_int: int) -> int:
    return inverse_cdf(global_profile(), u_int)

def residue_supported(tick: int) -> bool:
    return TAP_RESIDUE_COUNTS[int(tick) % 10] > 0

def commit_wait(u_commit_int: int, stratum: str) -> bool:
    return below_kappa(u_commit_int, stratum)

def load_card_cast(path) -> tuple:
    from pathlib import Path
    data = Path(path).read_bytes()
    obj = json.loads(data)
    names = obj if isinstance(obj, list) else obj.get('card_cast', obj.get('names'))
    if not isinstance(names, list) or not all((isinstance(n, str) for n in names)):
        raise SamplingError(f'{path}: no card_cast name list')
    return (frozenset(names), hashlib.sha256(data).hexdigest())

def family_of(entity: Mapping) -> int:
    return int(entity['id']) // ID_CLASS_DIVISOR

def _need(entity: Mapping, key: str, strict: bool):
    if key in entity:
        return entity[key]
    if strict:
        raise SamplingError(f"v7 key {key!r} missing on entity {entity.get('id')} ({entity.get('name')})")
    return None

def threat_clauses(raw: Mapping, owner: int, card_cast: frozenset, strict: bool=True) -> set:
    out = set()
    for e in raw['entities']:
        if e['owner'] == owner:
            continue
        family = family_of(e)
        has_hp = e.get('hp') is not None
        if family == FAMILY_PROJECTILE and e['name'] in card_cast:
            out.add('a')
        if family == FAMILY_AREA:
            left = _need(e, 'area_left_ms', strict)
            if left is not None and left > 0:
                out.add('b')
        if family == FAMILY_CHARACTER and (not has_hp):
            left = _need(e, 'deploy_left_ms', strict)
            if left is not None and left > 0:
                out.add('c')
        if has_hp:
            if (e.get('deploy_left_ms') or 0) > 0:
                out.add('d')
            if e.get('state') == STATE_UNDERGROUND:
                out.add('e')
    return out

def threat(raw: Mapping, owner: int, card_cast: frozenset, strict: bool=True) -> bool:
    return bool(threat_clauses(raw, owner, card_cast, strict))
