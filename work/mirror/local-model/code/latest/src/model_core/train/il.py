from __future__ import annotations
import collections
try:
    import fcntl
except ImportError:
    fcntl = None
import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from ..nn import amp_policy
from ..nn.config import ModelConfig, get_profile
from ..nn.elixir_online import ElixirOnlineParams, load_params
from ..nn.token_schema import ACTION_ABILITY, ACTION_PLAY, GRID_X, N_CELLS, OBJECT_VOCAB_SIZE, TOKEN_SCHEMA_VERSION, schema_manifest
from ..nn.tokenizer_npz import PARITY_STATUS, CardTable, CellRules, IlBatch, IlSequenceData, NpzSplit, elixir_params_path, find_repo_roots, fit_cell_rules, iterate_batches, load_split, registry_path, resolve_data_root, self_frame_rows_cols
from ..nn.transformer_policy import CRTokenPolicy
from .checkpoint import load_checkpoint, provenance, save_checkpoint, set_rng_state, write_run_metadata, restore_training_state
METRIC_FIELDS = ('split', 'setting', 'n', 'n_slot_valid', 'slot_top1', 'slot_top3', 'cell_top1', 'cell_top5', 'joint_top1', 'cell_grid_mae', 'gate_acc', 'gate_auc', 'loss', 'parity_status')

@dataclass
class IlTrainConfig:
    profile: str = 'smoke'
    setting: str = 'partial_obs'
    data_root: str = 'data/il_v6'
    window: Optional[int] = None
    steps: Optional[int] = None
    epochs: float = 1.0
    batch: Optional[int] = None
    grad_accum: int = 1
    device: str = 'auto'
    out: str = 'runs/il'
    lr: float = 0.0003
    weight_decay: float = 0.01
    warmup: int = 500
    seed: int = 0
    variant: str = 'noleak'
    sampler: str = 'episode'
    mid_supervision: float = 0.0
    eval_every: int = 500
    eval_batch: int = 32
    max_eval_batches: Optional[int] = None
    log_every: int = 50
    resume: bool = False
    force_fp16: bool = False
    elixir_params: Optional[str] = None
    grad_clip: float = 1.0
    best_metric: str = 'slot_top1'
    baselines: bool = True
    stop_after: Optional[int] = None

@dataclass
class IlData:
    root: Path
    train: IlSequenceData
    val: IlSequenceData
    cards: CardTable
    rules: CellRules
    elixir: ElixirOnlineParams
    elixir_doc: Dict[str, Any]
    object_vocab_size: int = OBJECT_VOCAB_SIZE

def prepare_data(root: Path, setting: str, variant: str, elixir_path: Optional[str]=None) -> IlData:
    root = root.resolve()
    if (root / 'SUPERSEDED.json').is_file():
        superseded = json.loads((root / 'SUPERSEDED.json').read_text())
        raise ValueError(f"dataset has been superseded: {root}; use {superseded['replacement']}")
    train_split = load_split(root, setting, 'train')
    val_split = load_split(root, setting, 'val')
    required_v3 = {'label_action_kind', 'label_action_cost', 'label_ability_slot', 'tower_features', 'tower_valid', 'entity_features', 'entity_valid', 'tower_cards', 'projectile_features', 'projectile_cards', 'projectile_valid', 'legal_cell_mask', 'opp_elixir_known', 'native_self_elixir', 'native_opp_elixir_estimate', 'action_tick', 'sample_weight'}
    object_vocab = json.loads((root / 'object_vocab.json').read_text())['ids']
    object_vocab_size = len(object_vocab)
    if object_vocab_size < 2 or any((type(i) is not int for i in object_vocab.values())) or set(object_vocab.values()) != set(range(object_vocab_size)):
        raise ValueError('dataset object vocabulary is not a unique contiguous ID mapping')
    for split in (train_split, val_split):
        if split.meta.get('schema') != TOKEN_SCHEMA_VERSION:
            raise ValueError(f'{split.path} metadata schema is not {TOKEN_SCHEMA_VERSION}')
        if split.meta.get('feature_revision') != 'v6-observed-costs-r4':
            raise ValueError(f'{split.path} predates the observed hand-cost repair; rebuild v6 arrays')
        if int(split.meta.get('object_vocab_size', -1)) != object_vocab_size:
            raise ValueError(f"{split.path} object vocab size {split.meta.get('object_vocab_size')} != dataset vocabulary {object_vocab_size}")
        missing = sorted(required_v3 - set(split.arrays))
        if missing:
            raise ValueError(f'{split.path} is not a {TOKEN_SCHEMA_VERSION} IL shard; missing {missing}')
    if train_split.vocab != val_split.vocab:
        raise ValueError('train and val card vocabularies differ')
    cards = CardTable.from_files(train_split.vocab, registry_path(root))
    epath = Path(elixir_path) if elixir_path else elixir_params_path(root)
    if not epath.exists():
        raise FileNotFoundError(f'{epath} missing: run tools/fit_elixir_online.py first')
    params, doc = load_params(epath)
    rules = fit_cell_rules(train_split, cards)
    train = IlSequenceData(train_split, cards, params, rules, variant=variant)
    val = IlSequenceData(val_split, cards, params, rules, variant=variant)
    return IlData(root, train, val, cards, rules, params, doc, object_vocab_size)

def _weighted_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if target.numel() == 0:
        zero = logits.sum() * 0.0
        return (zero, zero.detach())
    loss = F.cross_entropy(logits.float(), target, reduction='none')
    denom = weight.sum().clamp_min(1e-08)
    return ((loss * weight).sum() / denom, denom.detach())

def _label_cell_mask(batch: IlBatch) -> torch.Tensor:
    if batch.action_cell_mask is None:
        return batch.cell_mask.bool()
    slot = batch.target_slot.long()
    slot_known = (slot >= 0) & (slot < batch.action_cell_mask.shape[-2])
    safe_slot = slot.clamp(0, batch.action_cell_mask.shape[-2] - 1)
    native = batch.action_cell_mask.gather(-2, safe_slot[..., None, None].expand(*safe_slot.shape, 1, batch.action_cell_mask.shape[-1])).squeeze(-2).bool()
    return torch.where(slot_known[..., None], native, batch.cell_mask.bool())

def il_losses(model: CRTokenPolicy, batch: IlBatch, cfg: ModelConfig) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, torch.Tensor]]:
    out = model(batch.step_feats, batch.step_cards, batch.step_valid, cell_mask=batch.action_cell_mask, ability_mask=batch.ability_mask, positions=batch.positions, compute_hand_cells=False)
    w = batch.weight
    real = w > 0
    m_action = real & (batch.target_action_kind >= 0)
    l_action, _ = _weighted_ce(out.action_logits[m_action], batch.target_action_kind[m_action], w[m_action])
    m_slot = real & (batch.target_action_kind == ACTION_PLAY) & (batch.target_slot >= 0)
    l_slot, _ = _weighted_ce(out.slot_logits[m_slot], batch.target_slot[m_slot], w[m_slot])
    m_cell = real & (batch.target_action_kind == ACTION_PLAY) & (batch.target_cell >= 0)
    cell_logits = model.cell_logits_for_cards(out.z_t[m_cell], batch.target_card[m_cell], _label_cell_mask(batch)[m_cell])
    l_cell, _ = _weighted_ce(cell_logits, batch.target_cell[m_cell], w[m_cell])
    m_ability = real & (batch.target_action_kind == ACTION_ABILITY) & (batch.target_ability_slot >= 0)
    l_ability, _ = _weighted_ce(out.ability_logits[m_ability], batch.target_ability_slot[m_ability], w[m_ability])
    m_opp = real & (batch.target_opp_card >= 0)
    l_opp, _ = _weighted_ce(out.aux_opp_card[m_opp], batch.target_opp_card[m_opp], w[m_opp])
    m_res = real & (batch.target_result >= 0)
    l_res, _ = _weighted_ce(out.aux_result[m_res], batch.target_result[m_res], w[m_res])
    if bool(m_res.any()):
        target_v = (batch.target_result[m_res] - 1).float()
        l_val = ((out.value[m_res].float() - target_v) ** 2 * w[m_res]).sum() / w[m_res].sum()
    else:
        l_val = out.value.sum() * 0.0
    total = l_action + l_slot + l_cell + l_ability + cfg.aux_weight * (l_opp + l_res) + cfg.value_weight * l_val
    parts = {'loss': float(total.detach()), 'action': float(l_action.detach()), 'slot': float(l_slot.detach()), 'cell': float(l_cell.detach()), 'ability': float(l_ability.detach()), 'aux_opp_card': float(l_opp.detach()), 'aux_result': float(l_res.detach()), 'value': float(l_val.detach())}
    tensors = {'out_action': out.action_logits, 'out_slot': out.slot_logits, 'cell_logits': cell_logits, 'out_ability': out.ability_logits, 'm_cell': m_cell, 'm_slot': m_slot, 'm_action': m_action, 'm_ability': m_ability, 'aux_card': out.aux_opp_card, 'aux_result': out.aux_result, 'm_opp': m_opp, 'm_res': m_res}
    return (total, parts, tensors)

def _auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    pos, neg = (labels == 1, labels == 0)
    if not pos.any() or not neg.any():
        return None
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1)
    sorted_scores = scores[order]
    start = 0
    while start < scores.size:
        end = start
        while end + 1 < scores.size and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        if end > start:
            ranks[order[start:end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1
    n_pos, n_neg = (pos.sum(), neg.sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

@torch.no_grad()
def evaluate(model: CRTokenPolicy, data: IlSequenceData, policy: amp_policy.DevicePolicy, cfg: ModelConfig, *, batch_size: int=32, max_batches: Optional[int]=None, split_name: str='val') -> Dict[str, Any]:
    was_training = model.training
    model.eval()
    device = torch.device(policy.device)
    c = collections.Counter()
    loss_sum, loss_w = (0.0, 0.0)
    gate_scores: List[np.ndarray] = []
    gate_labels: List[np.ndarray] = []
    for bi, batch in enumerate(iterate_batches(data, mode='episode', batch_size=batch_size, window=cfg.window_K, shuffle=False, seed=0)):
        if max_batches is not None and bi >= max_batches:
            break
        batch = batch.to(device)
        with amp_policy.autocast(policy), amp_policy.sdpa_context(policy):
            total, parts, t = il_losses(model, batch, cfg)
        wsum = float(batch.weight.sum())
        loss_sum += parts['loss'] * wsum
        loss_w += wsum
        real = batch.weight > 0
        c['n'] += int(real.sum())
        m_slot = t['m_slot']
        slot_logits = t['out_slot'].float()[m_slot]
        tgt_slot = batch.target_slot[m_slot]
        c['n_slot_valid'] += int(m_slot.sum())
        if tgt_slot.numel():
            top = slot_logits.topk(3, dim=-1).indices
            c['slot_top1'] += int((top[:, 0] == tgt_slot).sum())
            c['slot_top3'] += int((top == tgt_slot[:, None]).any(-1).sum())
        m_cell = t['m_cell']
        cell_logits = t['cell_logits']
        tgt_cell = batch.target_cell[m_cell]
        c['n_play'] += int(m_cell.sum())
        if tgt_cell.numel():
            top5 = cell_logits.topk(5, dim=-1).indices
            hit1 = top5[:, 0] == tgt_cell
            c['cell_top1'] += int(hit1.sum())
            c['cell_top5'] += int((top5 == tgt_cell[:, None]).any(-1).sum())
            px, py = (top5[:, 0] % GRID_X, top5[:, 0] // GRID_X)
            tx, ty = (tgt_cell % GRID_X, tgt_cell // GRID_X)
            c['cell_l1_sum'] += float(((px - tx).abs() + (py - ty).abs()).sum())
            c['cell_within1'] += int((((px - tx).abs() <= 1) & ((py - ty).abs() <= 1)).sum())
            truth_allowed = _label_cell_mask(batch)[m_cell].gather(-1, tgt_cell[:, None]).squeeze(-1)
            c['truth_masked'] += int((~truth_allowed).sum())
            slot_pred_all = t['out_slot'].float().argmax(-1)
            hit1_full = torch.zeros_like(m_cell)
            hit1_full[m_cell] = hit1
            joint = m_slot & (slot_pred_all == batch.target_slot) & hit1_full
            c['joint_top1'] += int(joint.sum())
        m_opp = t['m_opp']
        if bool(m_opp.any()):
            c['n_opp'] += int(m_opp.sum())
            c['opp_top1'] += int((t['aux_card'][m_opp].argmax(-1) == batch.target_opp_card[m_opp]).sum())
        m_res = t['m_res']
        if bool(m_res.any()):
            c['n_res'] += int(m_res.sum())
            c['res_acc'] += int((t['aux_result'][m_res].argmax(-1) == batch.target_result[m_res]).sum())
        m_action = t['m_action']
        ta = batch.target_action_kind[m_action]
        if ta.numel():
            probs = F.softmax(t['out_action'].float()[m_action], -1)
            c['action_top1'] += int((probs.argmax(-1) == ta).sum())
            c['n_action'] += int(ta.numel())
            prob = probs[:, ACTION_PLAY]
            gate_scores.append(prob.cpu().numpy())
            gate_labels.append((ta == ACTION_PLAY).long().cpu().numpy())
        m_ability = t['m_ability']
        if bool(m_ability.any()):
            c['n_ability'] += int(m_ability.sum())
            c['ability_top1'] += int((t['out_ability'][m_ability].argmax(-1) == batch.target_ability_slot[m_ability]).sum())
        if policy.device == 'mps':
            torch.mps.empty_cache()
    if was_training:
        model.train()
    labels = np.concatenate(gate_labels) if gate_labels else np.zeros(0)
    scores = np.concatenate(gate_scores) if gate_scores else np.zeros(0)
    has_both_action_classes = bool((labels == 0).any() and (labels == 1).any())
    gate_acc = float(((scores >= 0.5) == (labels == 1)).mean()) if labels.size else None
    gate_auc = _auc(scores, labels.astype(np.int64)) if has_both_action_classes else None

    def ratio(num: str, den: str) -> float:
        return round(c[num] / c[den], 6) if c[den] else 0.0
    metrics: Dict[str, Any] = {'split': split_name, 'setting': data.split.setting, 'n': int(c['n']), 'n_slot_valid': int(c['n_slot_valid']), 'slot_top1': ratio('slot_top1', 'n_slot_valid'), 'slot_top3': ratio('slot_top3', 'n_slot_valid'), 'cell_top1': ratio('cell_top1', 'n_play'), 'cell_top5': ratio('cell_top5', 'n_play'), 'joint_top1': ratio('joint_top1', 'n_slot_valid'), 'cell_grid_mae': round(c['cell_l1_sum'] / c['n_play'], 6) if c['n_play'] else 0.0, 'gate_acc': gate_acc, 'gate_auc': gate_auc, 'loss': round(loss_sum / loss_w, 6) if loss_w else 0.0, 'parity_status': PARITY_STATUS, 'variant': data.variant, 'view': 'episode', 'n_play': int(c['n_play']), 'cell_within1': ratio('cell_within1', 'n_play'), 'action_kind_top1': ratio('action_top1', 'n_action'), 'ability_top1': ratio('ability_top1', 'n_ability'), 'n_ability': int(c['n_ability']), 'truth_cell_masked_rate': ratio('truth_masked', 'n_play'), 'aux_opp_card_top1': ratio('opp_top1', 'n_opp'), 'aux_result_acc': ratio('res_acc', 'n_res'), 'cell_grid_mae_definition': 'mean L1 grid distance (cells) of the top-1 cell', 'joint_top1_definition': 'slot top-1 correct AND cell top-1 correct, over slot_valid plays'}
    return metrics

def _card_baselines(splits: List[NpzSplit], corpus: np.ndarray) -> Dict[str, float]:
    ids, keys, decks = ([], [], [])
    for si, sp in enumerate(splits):
        a = sp.arrays
        lab = a['label_slot'].astype(np.int64)
        ids.append(np.take_along_axis(a['deck_ids'].astype(np.int64), lab[:, None], 1)[:, 0])
        keys.append((si * 1000000 + a['replay_index'].astype(np.int64)) * 2 + a['side'])
        decks.append(a['deck_ids'].astype(np.int64))
    card = np.concatenate(ids)
    key = np.concatenate(keys)
    deck = np.concatenate(decks)
    deck_prior = deck[np.arange(deck.shape[0]), corpus[deck].argmax(axis=1)]
    modal: Dict[int, collections.Counter] = {}
    for k, cid in zip(key.tolist(), card.tolist()):
        modal.setdefault(k, collections.Counter())[cid] += 1
    modal_pick = {k: cnt.most_common(1)[0][0] for k, cnt in modal.items()}
    deck_modal = np.fromiter((modal_pick[k] for k in key.tolist()), dtype=np.int64, count=key.size)
    prefix = np.empty_like(card)
    seen: Dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for i, (k, cid) in enumerate(zip(key.tolist(), card.tolist())):
        prefix[i] = seen[k].most_common(1)[0][0] if seen[k] else deck_prior[i]
        seen[k][cid] += 1
    return {'deck_modal_card_top1': round(float((deck_modal == card).mean()), 4), 'deck_corpus_prior_top1': round(float((deck_prior == card).mean()), 4), 'causal_match_prefix_top1': round(float((prefix == card).mean()), 4), 'n': int(card.size)}

def noise_floor(train: IlSequenceData, val: IlSequenceData) -> Dict[str, Any]:
    ta = train.split.arrays
    t_lab = ta['label_slot'].astype(np.int64)
    t_card = np.take_along_axis(ta['deck_ids'].astype(np.int64), t_lab[:, None], 1)[:, 0]
    corpus_all = np.bincount(t_card, minlength=182)
    va = val.split.arrays
    v_lab = va['label_slot'].astype(np.int64)
    v_card = np.take_along_axis(va['deck_ids'].astype(np.int64), v_lab[:, None], 1)[:, 0]
    corpus_union = corpus_all + np.bincount(v_card, minlength=182)
    out: Dict[str, Any] = {'report_json_reproduction_train_plus_val': _card_baselines([train.split, val.split], corpus_union), 'val_card_level_train_corpus': _card_baselines([val.split], corpus_all)}
    slot_idx = val.pre['slot_index'].astype(np.int64)
    sv = slot_idx >= 0
    hs = va['hand_slots'].astype(np.int64)
    deck = va['deck_ids'].astype(np.int64)
    hand_cards = np.take_along_axis(deck, np.clip(hs, 0, 7), 1)
    prior_pick = corpus_all[hand_cards].argmax(axis=1)
    counts = val.pre['deck_counts'].astype(np.int64)
    hand_counts = np.take_along_axis(counts, np.clip(hs, 0, 7), 1)
    score = hand_counts * 10000000 + corpus_all[hand_cards]
    prefix_pick = score.argmax(axis=1)
    sx, sy = self_frame_rows_cols(ta['label_gx'], ta['label_gy'], ta['side'])
    t_cell = sy * GRID_X + sx
    table = np.zeros((182, N_CELLS), dtype=np.int64)
    np.add.at(table, (t_card, t_cell), 1)
    top5 = np.argsort(-table, axis=1, kind='stable')[:, :5]
    vx, vy = self_frame_rows_cols(va['label_gx'], va['label_gy'], va['side'])
    v_cell = vy * GRID_X + vx
    pred5 = top5[v_card]
    out['val_hand_slot_floors'] = {'n_slot_valid': int(sv.sum()), 'uniform_random_expected': 0.25, 'hand_corpus_prior_top1': round(float((prior_pick[sv] == slot_idx[sv]).mean()), 4), 'hand_causal_prefix_top1': round(float((prefix_pick[sv] == slot_idx[sv]).mean()), 4)}
    out['val_cell_floors'] = {'n_play': int(v_cell.size), 'card_modal_cell_top1': round(float((pred5[:, 0] == v_cell).mean()), 4), 'card_modal_cell_top5': round(float((pred5 == v_cell[:, None]).any(1).mean()), 4)}
    out['note'] = 'card-level floors pick among the 8 deck cards; the slot head picks among the 4 hand cards, so its honest floors are the val_hand_slot_floors'
    return out

def _param_groups(model: torch.nn.Module, weight_decay: float) -> List[Dict[str, Any]]:
    decay, no_decay = ([], [])
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or 'embedding' in name or name.endswith('bias') or ('missing' in name):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{'params': decay, 'weight_decay': weight_decay}, {'params': no_decay, 'weight_decay': 0.0}]

def _lr_lambda(warmup: int, total: int):

    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return fn

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def train(cfg: IlTrainConfig, log=print) -> Dict[str, Any]:
    root = resolve_data_root(cfg.data_root)
    with (root.parent / '.training-generations.lock').open('a+') as lease:
        fcntl.flock(lease, fcntl.LOCK_SH)
        if not root.is_dir():
            raise FileNotFoundError(f'resolved dataset generation no longer exists: {root}')
        return _train_generation(replace(cfg, data_root=str(root)), log)

def _train_generation(cfg: IlTrainConfig, log=print) -> Dict[str, Any]:
    t_start = time.time()
    policy = amp_policy.resolve(cfg.device, force_fp16=cfg.force_fp16)
    amp_policy.apply_backend_flags(policy)
    _seed_everything(cfg.seed)
    root = resolve_data_root(cfg.data_root)
    t0 = time.time()
    data = prepare_data(root, cfg.setting, cfg.variant, cfg.elixir_params)
    prep_s = time.time() - t0
    model_cfg = get_profile(cfg.profile, window_K=cfg.window, object_vocab_size=data.object_vocab_size)
    batch_size = cfg.batch or model_cfg.batch_seqs
    device = torch.device(policy.device)
    model = CRTokenPolicy(model_cfg).to(device)
    n_params = sum((p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(_param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.95))
    batches_per_epoch = -(-data.train.n_groups // batch_size) if cfg.sampler == 'episode' else -(-data.train.n // batch_size)
    total_steps = cfg.steps or max(1, int(cfg.epochs * batches_per_epoch / cfg.grad_accum))
    warmup = min(cfg.warmup, max(1, total_steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(warmup, total_steps))
    scaler = amp_policy.make_grad_scaler(policy)
    out_dir = Path(cfg.out)
    repo_roots = find_repo_roots(root)
    prov = provenance(data_hashes={f'{cfg.setting}/train': data.train.split.sha256, f'{cfg.setting}/val': data.val.split.sha256}, device_policy=policy.describe(), repo_dir=repo_roots[0] if repo_roots else root, extra={'variant': cfg.variant, 'setting': cfg.setting, 'sampler': cfg.sampler, 'elixir_online': data.elixir.to_dict(), 'cell_rules': data.rules.to_dict(), 'tf32': policy.tf32, 'schema': schema_manifest()['version'], 'dataset_generation': str(root), 'object_vocab': json.loads((root / 'object_vocab.json').read_text())['ids'], 'card_vocab': data.train.split.vocab})
    train_cfg_dict = asdict(cfg)
    train_cfg_dict.update({'resolved_batch': batch_size, 'total_steps': total_steps, 'warmup': warmup})
    step, epoch, skip_batches = (0, 0, 0)
    best_value, best_metrics = (-float('inf'), None)
    last_path, best_path = (out_dir / 'last.pt', out_dir / 'best.pt')
    if cfg.resume and last_path.exists():
        payload = load_checkpoint(last_path, map_location='cpu')
        resume_info = restore_training_state(payload, model, optimizer, object_vocab=prov['object_vocab'], card_vocab=prov['card_vocab'], data_hashes=prov['data_sha256'])
        scheduler.load_state_dict(payload['scheduler'])
        if scaler is not None and 'scaler' in payload:
            scaler.load_state_dict(payload['scaler'])
        set_rng_state(payload['rng'])
        step, epoch = (int(payload['step']), int(payload['epoch']))
        skip_batches = int(payload['extra'].get('batch_in_epoch', 0))
        best_value = float(payload['extra'].get('best_value', -float('inf')))
        if resume_info['data_changed']:
            epoch, skip_batches, best_value = (epoch + 1, 0, -float('inf'))
        prov['resume'] = {**resume_info, 'checkpoint': str(last_path)}
        log(f"resumed from {last_path} at step {step} (epoch {epoch}, batch {skip_batches}); object vocab {resume_info['old_object_vocab_size']} -> {resume_info['object_vocab_size']}, data_changed={resume_info['data_changed']}")
    write_run_metadata(out_dir, model_cfg=model_cfg, train_cfg=train_cfg_dict, prov=prov)
    metrics_log = (out_dir / 'metrics.jsonl').open('a' if cfg.resume else 'w', encoding='utf-8')
    nonfinite = 0
    running = collections.defaultdict(float)
    running_n = 0
    samples_done = 0
    t_loop = time.time()
    model.train()
    micro = 0
    finished = step >= total_steps
    batch_in_epoch = skip_batches
    while not finished:
        it: Iterator[IlBatch] = iterate_batches(data.train, mode=cfg.sampler, batch_size=batch_size, window=model_cfg.window_K, shuffle=True, seed=cfg.seed, epoch=epoch, mid_supervision=cfg.mid_supervision)
        for bi, batch in enumerate(it):
            if bi < skip_batches:
                continue
            batch = batch.to(device)
            with amp_policy.autocast(policy), amp_policy.sdpa_context(policy):
                total, parts, _ = il_losses(model, batch, model_cfg)
            if not torch.isfinite(total):
                nonfinite += 1
                raise FloatingPointError(f'non-finite loss at step {step}: {parts}')
            loss = total / cfg.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            micro += 1
            samples_done += int((batch.weight > 0).sum())
            for k, v in parts.items():
                running[k] += v
            running_n += 1
            batch_in_epoch = bi + 1
            if micro % cfg.grad_accum:
                continue
            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if not torch.isfinite(grad_norm):
                nonfinite += 1
            if scaler is not None:
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updated = scaler.get_scale() >= old_scale
            else:
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f'non-finite grad norm at step {step}')
                optimizer.step()
                updated = True
            optimizer.zero_grad(set_to_none=True)
            if not updated:
                continue
            scheduler.step()
            step += 1
            if step % cfg.log_every == 0 or step == 1:
                elapsed = time.time() - t_loop
                rec = {'step': step, 'epoch': epoch, 'lr': scheduler.get_last_lr()[0], 'grad_norm': float(grad_norm), **{k: round(v / running_n, 5) for k, v in running.items()}, 'samples_per_s': round(samples_done / max(elapsed, 1e-09), 1), 'parity_status': PARITY_STATUS}
                metrics_log.write(json.dumps(rec) + '\n')
                metrics_log.flush()
                log(json.dumps(rec))
                running.clear()
                running_n = 0
            do_eval = step % cfg.eval_every == 0 or step >= total_steps
            if do_eval:
                m = evaluate(model, data.val, policy, model_cfg, batch_size=cfg.eval_batch, max_batches=cfg.max_eval_batches)
                m['step'] = step
                metrics_log.write(json.dumps({'eval': m}) + '\n')
                metrics_log.flush()
                log(json.dumps({'eval_step': step, **{k: m[k] for k in METRIC_FIELDS}}))
                value = float(m[cfg.best_metric])
                if value > best_value:
                    best_value, best_metrics = (value, m)
                    save_checkpoint(best_path, model=model, model_cfg=model_cfg, prov=prov, step=step, epoch=epoch, extra={'metrics': m}, with_rng=False)
            if do_eval or step % 500 == 0:
                save_checkpoint(last_path, model=model, model_cfg=model_cfg, prov=prov, step=step, epoch=epoch, optimizer=optimizer, scheduler=scheduler, scaler=scaler, extra={'batch_in_epoch': batch_in_epoch, 'best_value': best_value})
            if step >= total_steps or (cfg.stop_after is not None and step >= cfg.stop_after):
                if cfg.stop_after is not None and step < total_steps:
                    save_checkpoint(last_path, model=model, model_cfg=model_cfg, prov=prov, step=step, epoch=epoch, optimizer=optimizer, scheduler=scheduler, scaler=scaler, extra={'batch_in_epoch': batch_in_epoch, 'best_value': best_value})
                finished = True
                break
        else:
            epoch += 1
            skip_batches = 0
            batch_in_epoch = 0
            continue
        break
    metrics_log.close()
    train_s = time.time() - t_loop
    final_val = evaluate(model, data.val, policy, model_cfg, batch_size=cfg.eval_batch, max_batches=cfg.max_eval_batches)
    report = {**{k: final_val[k] for k in METRIC_FIELDS}, 'extras': {k: v for k, v in final_val.items() if k not in METRIC_FIELDS}, 'best': {k: best_metrics[k] for k in METRIC_FIELDS + ('step',)} if best_metrics else None, 'train': {'steps': step, 'epochs_completed': epoch, 'nonfinite_events': nonfinite, 'seconds': round(train_s, 1), 'data_prep_seconds': round(prep_s, 1), 'supervised_samples': samples_done, 'samples_per_s': round(samples_done / max(train_s, 1e-09), 1), 'batch': batch_size, 'grad_accum': cfg.grad_accum, 'lr': cfg.lr, 'sampler': cfg.sampler, 'window_K': model_cfg.window_K}, 'model': {'profile': model_cfg.profile, 'params': n_params, 'd_model': model_cfg.d_model, 'n_step_layers': model_cfg.n_step_layers, 'n_temporal_layers': model_cfg.n_temporal_layers}, 'device': policy.describe(), 'data': {'train': data.train.describe(), 'val': data.val.describe(), 'cell_rules': data.rules.to_dict(), 'elixir_online': {'params': data.elixir.to_dict(), 'coverage_train': data.elixir_doc.get('coverage_train'), 'coverage_val': data.elixir_doc.get('coverage_val')}}, 'checkpoints': {'last': str(last_path), 'best': str(best_path)}, 'parity_status': PARITY_STATUS, 'training_admissible': False, 'wall_seconds': round(time.time() - t_start, 1)}
    if cfg.baselines:
        t_b = time.time()
        report['baselines'] = noise_floor(data.train, data.val)
        report['baselines']['seconds'] = round(time.time() - t_b, 1)
    (out_dir / 'final.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    return report
__all__ = ['IlData', 'IlTrainConfig', 'METRIC_FIELDS', 'evaluate', 'il_losses', 'noise_floor', 'prepare_data', 'train']
