"""Pre-update accuracy, cross-entropy, overwrite/forgetting, and stability telemetry."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from nested_learning.hope.block import HOPEAttentionBlock, HOPESelfModBlock

from .data import ChunkSpec
from .models import OnlineLoRAModel


def score_chunk_logits(logits: torch.Tensor, chunk: ChunkSpec) -> dict[str, Any]:
    """Score pre-update logits strictly at chunk.query_mask positions."""
    if logits.ndim == 3:
        if logits.size(0) != 1:
            raise ValueError(f"Expected batch size 1 for single chunk, got {logits.size(0)}")
        logits_2d = logits[0]
    elif logits.ndim == 2:
        logits_2d = logits
    else:
        raise ValueError(f"Expected logits shape (W, V) or (1, W, V), got {logits.shape}")

    has_nan_or_inf = not bool(torch.isfinite(logits_2d).all().item())
    mask = chunk.query_mask.to(device=logits_2d.device)
    n_queries = int(mask.sum().item())
    if n_queries == 0:
        return {
            "correct": 0,
            "total": 0,
            "ce_sum": 0.0,
            "has_nan_or_inf": has_nan_or_inf,
            "by_nominal_lag": {},
            "by_group": {},
            "by_phase_group": {},
        }

    q_logits = logits_2d[mask].float()
    q_targets = chunk.target_values.to(device=logits_2d.device)[mask]
    q_nominal_lags = chunk.nominal_lags.to(device=logits_2d.device)[mask]
    q_groups = chunk.group_ids.to(device=logits_2d.device)[mask]

    preds = q_logits.argmax(dim=-1)
    correct_mask = preds == q_targets
    ce_per_q = F.cross_entropy(q_logits, q_targets, reduction="none")

    by_nominal_lag: dict[int, dict[str, float | int]] = {}
    for lag_val in torch.unique(q_nominal_lags).tolist():
        sel = q_nominal_lags == lag_val
        by_nominal_lag[int(lag_val)] = {
            "correct": int(correct_mask[sel].sum().item()),
            "total": int(sel.sum().item()),
            "ce_sum": float(ce_per_q[sel].sum().item()),
        }

    by_group: dict[int, dict[str, float | int]] = {}
    by_phase_group: dict[str, dict[str, float | int]] = {}
    for grp_val in torch.unique(q_groups).tolist():
        sel = q_groups == grp_val
        entry: dict[str, float | int] = {
            "correct": int(correct_mask[sel].sum().item()),
            "total": int(sel.sum().item()),
            "ce_sum": float(ce_per_q[sel].sum().item()),
        }
        by_group[int(grp_val)] = entry
        by_phase_group[f"{chunk.phase}.g{int(grp_val)}"] = dict(entry)

    return {
        "correct": int(correct_mask.sum().item()),
        "total": n_queries,
        "ce_sum": float(ce_per_q.sum().item()),
        "has_nan_or_inf": has_nan_or_inf,
        "by_nominal_lag": by_nominal_lag,
        "by_group": by_group,
        "by_phase_group": by_phase_group,
    }


def _merge_bucket(
    dst: dict[Any, dict[str, float | int]],
    src: dict[Any, dict[str, float | int]],
) -> None:
    for key, stats in src.items():
        if key not in dst:
            dst[key] = {"correct": 0, "total": 0, "ce_sum": 0.0}
        dst[key]["correct"] = int(dst[key]["correct"]) + int(stats["correct"])
        dst[key]["total"] = int(dst[key]["total"]) + int(stats["total"])
        dst[key]["ce_sum"] = float(dst[key]["ce_sum"]) + float(stats["ce_sum"])


def _finalize_bucket(
    bucket: dict[Any, dict[str, float | int]],
) -> dict[Any, dict[str, float | int]]:
    out: dict[Any, dict[str, float | int]] = {}
    for key, stats in sorted(bucket.items(), key=lambda kv: str(kv[0])):
        total = int(stats["total"])
        correct = int(stats["correct"])
        ce_sum = float(stats["ce_sum"])
        out[key] = {
            "acc": (correct / total) if total > 0 else 0.0,
            "ce": (ce_sum / total) if total > 0 else 0.0,
            "correct": correct,
            "total": total,
        }
    return out


def _extract_overwrite_metrics(
    by_phase_group: dict[str, dict[str, float | int]],
) -> dict[str, float | None]:
    def _acc(key: str) -> float | None:
        entry = by_phase_group.get(key)
        if not entry or int(entry["total"]) == 0:
            return None
        return float(entry["correct"]) / float(entry["total"])

    g1_post = _acc("query_post.g1")
    g2_pre = _acc("query_pre.g2")
    g2_post = _acc("query_post.g2")
    forgetting = (g2_pre - g2_post) if (g2_pre is not None and g2_post is not None) else None
    return {
        "overwrite_acc": g1_post,
        "group2_pre_acc": g2_pre,
        "group2_post_acc": g2_post,
        "forgetting_delta": forgetting,
    }


def _mem_state_sq_norm(mem_state: Any) -> float:
    total = 0.0
    for attr in ("w1", "w2", "w_skip"):
        t = getattr(mem_state, attr, None)
        if t is not None:
            total += float(t.detach().float().pow(2).sum().item())
    return total


def compute_fast_weight_norm_ratio(
    model: torch.nn.Module,
    fast_state: Any = None,
    *,
    w0_sq_norm: float | None = None,
    mem_w0_sq_norm: float | None = None,
) -> tuple[float, float | None]:
    """Compute (||W_t|| / ||W_0||, memory_norm_ratio_or_None) for any arm."""
    if isinstance(model, OnlineLoRAModel):
        return model.fast_weight_norm_ratio(), None

    if fast_state is None:
        return 1.0, None

    blocks = getattr(model, "blocks", ())
    if not blocks:
        return 1.0, None

    if isinstance(blocks[0], HOPEAttentionBlock):
        wt_sq = 0.0
        w0_sq = 0.0
        for idx, block in enumerate(blocks):
            b_state = fast_state.blocks[idx]
            for level_name, deltas in b_state.cms_params.items():
                mod = block.cms.blocks[level_name]
                for name, base_p in mod.named_parameters():
                    delta = deltas.get(name)
                    w0_sq += float(base_p.detach().float().pow(2).sum().item())
                    wt = base_p.detach() if delta is None else (base_p.detach() + delta.detach())
                    wt_sq += float(wt.float().pow(2).sum().item())
        return (math.sqrt(wt_sq) / math.sqrt(w0_sq)) if w0_sq > 0.0 else 1.0, None

    if isinstance(blocks[0], HOPESelfModBlock):
        wt_sq = 0.0
        mem_sq = 0.0
        for idx, block in enumerate(blocks):
            sm_state = fast_state.blocks[idx].selfmod_state
            if sm_state is None:
                continue
            for mem_name in ("k", "v", "eta", "alpha", "memory"):
                wt_sq += _mem_state_sq_norm(getattr(sm_state, mem_name))
            if block.selfmod.config.adaptive_q:
                wt_sq += _mem_state_sq_norm(sm_state.q)
            mem_sq += _mem_state_sq_norm(sm_state.memory)
        denom = w0_sq_norm if w0_sq_norm is not None else wt_sq
        mem_denom = mem_w0_sq_norm if mem_w0_sq_norm is not None else mem_sq
        ratio = (math.sqrt(wt_sq) / math.sqrt(denom)) if denom > 0.0 else 1.0
        mem_ratio = (math.sqrt(mem_sq) / math.sqrt(mem_denom)) if mem_denom > 0.0 else 1.0
        return ratio, mem_ratio

    return 1.0, None


def compute_initial_selfmod_sq_norms(
    model: torch.nn.Module,
    fast_state: Any,
) -> tuple[float | None, float | None]:
    """Capture initial (||W_0||^2, ||M_memory_0||^2) for Arm 4 fast-weight norm ratios."""
    blocks = getattr(model, "blocks", ())
    if not blocks or fast_state is None or not isinstance(blocks[0], HOPESelfModBlock):
        return None, None
    w0_sq = 0.0
    mem_sq = 0.0
    for idx, block in enumerate(blocks):
        sm_state = fast_state.blocks[idx].selfmod_state
        if sm_state is None:
            continue
        for mem_name in ("k", "v", "eta", "alpha", "memory"):
            w0_sq += _mem_state_sq_norm(getattr(sm_state, mem_name))
        if block.selfmod.config.adaptive_q:
            w0_sq += _mem_state_sq_norm(sm_state.q)
        mem_sq += _mem_state_sq_norm(sm_state.memory)
    return w0_sq, mem_sq


def summarize_selfmod_telemetry(
    records: Sequence[dict[str, torch.Tensor]],
) -> dict[str, float | int] | None:
    """Summarize raw per-chunk alpha/eta/k/lambda tensors into percentiles & stability flags."""
    if not records:
        return None
    alpha = torch.cat([r["alpha"].detach().float().cpu() for r in records], dim=0)
    eta = torch.cat([r["eta"].detach().float().cpu() for r in records], dim=0)
    k_sq = torch.cat([r["k_sq_norm"].detach().float().cpu() for r in records], dim=0)
    lam = torch.cat([r["lambda"].detach().float().cpu() for r in records], dim=0)

    total = int(lam.numel())
    if total == 0:
        return None

    qs = torch.tensor([0.10, 0.50, 0.90], dtype=torch.float32)
    a_p10, a_p50, a_p90 = torch.quantile(alpha, qs).tolist()
    l_p10, l_p50, l_p90 = torch.quantile(lam, qs).tolist()
    count_lt_0 = int((lam < 0.0).sum().item())
    count_abs_gt_1 = int((lam.abs() > 1.0).sum().item())

    return {
        "alpha_p10": float(a_p10),
        "alpha_p50": float(a_p50),
        "alpha_p90": float(a_p90),
        "lambda_p10": float(l_p10),
        "lambda_p50": float(l_p50),
        "lambda_p90": float(l_p90),
        "count_lambda_lt_0": count_lt_0,
        "frac_lambda_lt_0": count_lt_0 / total,
        "count_abs_lambda_gt_1": count_abs_gt_1,
        "frac_abs_lambda_gt_1": count_abs_gt_1 / total,
        "total_lambda_steps": total,
        "k_sq_norm_mean": float(k_sq.mean().item()),
        "eta_mean": float(eta.mean().item()),
    }


@dataclass
class EpisodeMetrics:
    """Strict pre-update evaluation metrics & telemetry for a single episode."""

    regime: str
    split: str
    episode_id: int
    correct: int
    total: int
    ce_sum: float
    total_tokens: int
    elapsed_sec: float
    nan_inf_count: int
    by_nominal_lag: dict[int, dict[str, float | int]] = field(default_factory=dict)
    by_group: dict[int, dict[str, float | int]] = field(default_factory=dict)
    by_phase_group: dict[str, dict[str, float | int]] = field(default_factory=dict)
    fast_weight_norm_ratio_trace: list[float] = field(default_factory=list)
    memory_norm_ratio_final: float | None = None
    raw_selfmod_telemetry: list[dict[str, torch.Tensor]] = field(default_factory=list, repr=False)
    update_trace: list[dict[str, float]] = field(default_factory=list, repr=False)

    @property
    def exact_match_acc(self) -> float:
        return (self.correct / self.total) if self.total > 0 else 0.0

    @property
    def ce(self) -> float:
        return (self.ce_sum / self.total) if self.total > 0 else 0.0

    @property
    def has_nan_or_inf(self) -> bool:
        return self.nan_inf_count > 0

    @property
    def wall_clock_ms_per_1k_tokens(self) -> float:
        if self.total_tokens <= 0:
            return 0.0
        return (self.elapsed_sec * 1000.0) * (1000.0 / self.total_tokens)

    @property
    def fast_weight_norm_ratio_final(self) -> float:
        return self.fast_weight_norm_ratio_trace[-1] if self.fast_weight_norm_ratio_trace else 1.0

    @property
    def fast_weight_norm_ratio_max(self) -> float:
        return max(self.fast_weight_norm_ratio_trace) if self.fast_weight_norm_ratio_trace else 1.0

    @property
    def selfmod_telemetry(self) -> dict[str, float | int] | None:
        return summarize_selfmod_telemetry(self.raw_selfmod_telemetry)

    def to_dict(self) -> dict[str, Any]:
        ov = _extract_overwrite_metrics(self.by_phase_group)
        return {
            "regime": self.regime,
            "split": self.split,
            "episode_id": self.episode_id,
            "exact_match_acc": self.exact_match_acc,
            "ce": self.ce,
            "correct": self.correct,
            "total": self.total,
            "total_tokens": self.total_tokens,
            "wall_clock_ms_per_1k_tokens": self.wall_clock_ms_per_1k_tokens,
            "has_nan_or_inf": self.has_nan_or_inf,
            "nan_inf_count": self.nan_inf_count,
            "fast_weight_norm_ratio_final": self.fast_weight_norm_ratio_final,
            "fast_weight_norm_ratio_max": self.fast_weight_norm_ratio_max,
            "memory_norm_ratio_final": self.memory_norm_ratio_final,
            "overwrite_acc": ov["overwrite_acc"],
            "group2_pre_acc": ov["group2_pre_acc"],
            "group2_post_acc": ov["group2_post_acc"],
            "forgetting_delta": ov["forgetting_delta"],
            "by_nominal_lag": _finalize_bucket(self.by_nominal_lag),
            "by_group": _finalize_bucket(self.by_group),
            "by_phase_group": _finalize_bucket(self.by_phase_group),
            "selfmod_telemetry": self.selfmod_telemetry,
        }


@dataclass
class AggregateMetrics:
    """Aggregated strict pre-update metrics and stability telemetry across episodes."""

    num_episodes: int
    correct: int
    total: int
    ce_sum: float
    total_tokens: int
    elapsed_sec: float
    nan_inf_count: int
    by_nominal_lag: dict[int, dict[str, float | int]]
    by_group: dict[int, dict[str, float | int]]
    by_phase_group: dict[str, dict[str, float | int]]
    fast_weight_norm_ratio_final: float = 1.0
    fast_weight_norm_ratio_max: float = 1.0
    memory_norm_ratio_final: float | None = None
    selfmod_telemetry: dict[str, float | int] | None = None

    @property
    def exact_match_acc(self) -> float:
        return (self.correct / self.total) if self.total > 0 else 0.0

    @property
    def ce(self) -> float:
        return (self.ce_sum / self.total) if self.total > 0 else 0.0

    @property
    def has_nan_or_inf(self) -> bool:
        return self.nan_inf_count > 0

    @property
    def wall_clock_ms_per_1k_tokens(self) -> float:
        if self.total_tokens <= 0:
            return 0.0
        return (self.elapsed_sec * 1000.0) * (1000.0 / self.total_tokens)

    @property
    def overwrite_acc(self) -> float | None:
        return _extract_overwrite_metrics(self.by_phase_group)["overwrite_acc"]

    @property
    def group2_pre_acc(self) -> float | None:
        return _extract_overwrite_metrics(self.by_phase_group)["group2_pre_acc"]

    @property
    def group2_post_acc(self) -> float | None:
        return _extract_overwrite_metrics(self.by_phase_group)["group2_post_acc"]

    @property
    def forgetting_delta(self) -> float | None:
        return _extract_overwrite_metrics(self.by_phase_group)["forgetting_delta"]

    def to_dict(self) -> dict[str, Any]:
        ov = _extract_overwrite_metrics(self.by_phase_group)
        return {
            "num_episodes": self.num_episodes,
            "exact_match_acc": self.exact_match_acc,
            "ce": self.ce,
            "correct": self.correct,
            "total": self.total,
            "total_tokens": self.total_tokens,
            "wall_clock_ms_per_1k_tokens": self.wall_clock_ms_per_1k_tokens,
            "has_nan_or_inf": self.has_nan_or_inf,
            "nan_inf_count": self.nan_inf_count,
            "fast_weight_norm_ratio_final": self.fast_weight_norm_ratio_final,
            "fast_weight_norm_ratio_max": self.fast_weight_norm_ratio_max,
            "memory_norm_ratio_final": self.memory_norm_ratio_final,
            "overwrite_acc": ov["overwrite_acc"],
            "group2_pre_acc": ov["group2_pre_acc"],
            "group2_post_acc": ov["group2_post_acc"],
            "forgetting_delta": ov["forgetting_delta"],
            "by_nominal_lag": _finalize_bucket(self.by_nominal_lag),
            "by_group": _finalize_bucket(self.by_group),
            "by_phase_group": _finalize_bucket(self.by_phase_group),
            "selfmod_telemetry": self.selfmod_telemetry,
        }


def aggregate_episode_metrics(episodes: Sequence[EpisodeMetrics]) -> AggregateMetrics:
    """Combine per-episode metrics into an aggregate summary."""
    correct = 0
    total = 0
    ce_sum = 0.0
    total_tokens = 0
    elapsed_sec = 0.0
    nan_inf_count = 0
    by_nominal_lag: dict[int, dict[str, float | int]] = {}
    by_group: dict[int, dict[str, float | int]] = {}
    by_phase_group: dict[str, dict[str, float | int]] = {}
    finals: list[float] = []
    maxes: list[float] = []
    mem_finals: list[float] = []
    all_selfmod_records: list[dict[str, torch.Tensor]] = []

    for ep in episodes:
        correct += ep.correct
        total += ep.total
        ce_sum += ep.ce_sum
        total_tokens += ep.total_tokens
        elapsed_sec += ep.elapsed_sec
        nan_inf_count += ep.nan_inf_count
        _merge_bucket(by_nominal_lag, ep.by_nominal_lag)
        _merge_bucket(by_group, ep.by_group)
        _merge_bucket(by_phase_group, ep.by_phase_group)
        finals.append(ep.fast_weight_norm_ratio_final)
        maxes.append(ep.fast_weight_norm_ratio_max)
        if ep.memory_norm_ratio_final is not None:
            mem_finals.append(ep.memory_norm_ratio_final)
        if ep.raw_selfmod_telemetry:
            all_selfmod_records.extend(ep.raw_selfmod_telemetry)

    norm_final = (sum(finals) / len(finals)) if finals else 1.0
    norm_max = max(maxes) if maxes else 1.0
    mem_final = (sum(mem_finals) / len(mem_finals)) if mem_finals else None

    return AggregateMetrics(
        num_episodes=len(episodes),
        correct=correct,
        total=total,
        ce_sum=ce_sum,
        total_tokens=total_tokens,
        elapsed_sec=elapsed_sec,
        nan_inf_count=nan_inf_count,
        by_nominal_lag=by_nominal_lag,
        by_group=by_group,
        by_phase_group=by_phase_group,
        fast_weight_norm_ratio_final=norm_final,
        fast_weight_norm_ratio_max=norm_max,
        memory_norm_ratio_final=mem_final,
        selfmod_telemetry=summarize_selfmod_telemetry(all_selfmod_records),
    )
