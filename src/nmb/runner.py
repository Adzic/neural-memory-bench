"""Unified mixed-horizon trainer & strict pre-update evaluator across all arms."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from contextlib import nullcontext
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nested_learning.hope.block import HOPEAttentionBlock, HOPESelfModBlock
from nested_learning.training import compute_teach_signal

from .data import (
    VOCAB,
    Episode,
    collate_chunks,
    generate_episode,
    sample_mixed_chunk_batch,
    sample_mixed_train_episode,
    sample_within_chunk_batch,
)
from .metrics import (
    AggregateMetrics,
    EpisodeMetrics,
    _merge_bucket,
    aggregate_episode_metrics,
    compute_fast_weight_norm_ratio,
    compute_initial_selfmod_sq_norms,
    score_chunk_logits,
)
from .models import OnlineLoRAModel, pop_selfmod_telemetry

HOPE_TRAINABLE_ARMS = frozenset({"hope_cms", "hope_cms_equal", "hope_cms_single", "hope_selfmod"})
LORA_ARMS = frozenset({"online_lora", "online_lora_r8", "online_lora_r32"})


def _is_hope_plastic(model: nn.Module) -> bool:
    blocks = getattr(model, "blocks", ())
    return bool(blocks) and isinstance(blocks[0], (HOPEAttentionBlock, HOPESelfModBlock))


def _is_hope_selfmod(model: nn.Module) -> bool:
    blocks = getattr(model, "blocks", ())
    return bool(blocks) and isinstance(blocks[0], HOPESelfModBlock)


def _autocast_ctx(device: torch.device, bf16: bool):
    if not bf16:
        return nullcontext()
    # Always disable autocast cache so no-grad scoring never poisons grad-enabled LoRA passes.
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, cache_enabled=False)


def _unmasked_next_token_ce(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    logits_f = logits[:, :-1, :].float()
    return F.cross_entropy(
        logits_f.reshape(-1, logits_f.size(-1)),
        tokens[:, 1:].reshape(-1),
    )


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def _accumulate_cms_updates(totals: dict[str, float], stats: dict[str, float]) -> None:
    for key, val in stats.items():
        if not key.endswith(".updates_applied"):
            continue
        parts = key.split(".")
        if len(parts) >= 3:
            level_name = parts[-2]
            totals[level_name] = totals.get(level_name, 0.0) + float(val)


def evaluate_episode(
    model: nn.Module,
    episode: Episode,
    device: str | torch.device = "cpu",
    *,
    return_update_trace: bool = False,
    value_only_online_update: bool = False,
    update_on_probe_chunks: bool = False,
    track_per_chunk_norm: bool = False,
    disable_online_updates: bool = False,
    bf16: bool = False,
) -> EpisodeMetrics:
    """Evaluate one episode with strict pre-update scoring and ZERO KV-cache carry.

    Two-pass protocol per W=64 chunk:
      Pass 1: Pre-update forward with attention_cache=None and teach_signal=None.
      Pass 2: Post-score update on that single chunk.
        - By default, Regime B `query_pre` probes are strictly read-only
          (`update_on_probe_chunks=False`) so old ground-truth values are not
          re-written right before the overwrite phase.
        - When `disable_online_updates=True`, runs the zero-update (`no_update`)
          control on this arm's own pretrained checkpoint.
        - When `value_only_online_update=True`, `online_lora*` and `hope_cms*`
          update strictly at `ARROW -> VAL` positions (pure syntax selector, zero
          oracle masks; noise chunks with no ARROW are skipped). Note that
          `hope_selfmod` updates via its internal self-supervised associative
          objective (`k_t, v_t` from `x_t`), independent of `teach_signal` values.
    """
    dev = torch.device(device)
    model.eval()

    is_lora = isinstance(model, OnlineLoRAModel)
    is_hope = _is_hope_plastic(model)
    is_selfmod = _is_hope_selfmod(model)

    fast_state: Any = None
    w0_sq_norm: float | None = None
    mem_w0_sq_norm: float | None = None
    if is_lora:
        model.reset_online_state()
    elif is_hope:
        fast_state = model.init_fast_state()
        w0_sq_norm, mem_w0_sq_norm = compute_initial_selfmod_sq_norms(model, fast_state)
        pop_selfmod_telemetry(model)

    scored_outputs: list[tuple[torch.Tensor, Any]] = []
    norm_trace: list[float] = []
    mem_ratio_final: float | None = None
    raw_selfmod_telemetry: list[dict[str, torch.Tensor]] = []
    update_trace: list[dict[str, float]] = []
    total_tokens = 0
    nonfinite_flag = torch.zeros((), dtype=torch.bool, device=dev)

    n_chunks = len(episode.chunks)
    chunk_tokens_list = [chunk.tokens.unsqueeze(0).to(dev) for chunk in episode.chunks]
    chunk_has_query = [bool(chunk.query_mask.any()) for chunk in episode.chunks]
    chunk_has_arrow = [
        bool((chunk.tokens[:-1] == VOCAB.arrow_id).any()) for chunk in episode.chunks
    ]

    _sync_device(dev)
    t0 = time.perf_counter()
    for c_idx, chunk in enumerate(episode.chunks):
        tokens = chunk_tokens_list[c_idx]
        total_tokens += tokens.numel()

        # Pass 1: Strict pre-update forward (zero KV-cache carry, no .item()/.cpu() sync).
        with torch.no_grad(), _autocast_ctx(dev, bf16):
            logits = model(
                tokens,
                teach_signal=None,
                fast_state=fast_state,
                attention_cache=None,
            )
            nonfinite_flag = nonfinite_flag | (~torch.isfinite(logits).all())
            if chunk_has_query[c_idx]:
                scored_outputs.append((logits.detach().float(), chunk))

        # Pass 2: Decide whether this chunk updates fast state.
        is_last = c_idx == (n_chunks - 1)
        is_probe_pre = chunk.phase == "query_pre"
        if disable_online_updates:
            do_update = False
        elif is_last:
            do_update = return_update_trace
        elif is_probe_pre:
            do_update = update_on_probe_chunks
        else:
            do_update = True

        if is_lora and do_update:
            if not value_only_online_update or chunk_has_arrow[c_idx]:
                model.online_optimizer.zero_grad(set_to_none=True)
                with _autocast_ctx(dev, bf16):
                    logits_upd = model(tokens, attention_cache=None)
                    if value_only_online_update:
                        arrow_mask = tokens[:, :-1] == VOCAB.arrow_id
                        loss_upd = F.cross_entropy(
                            logits_upd[:, :-1, :].float()[arrow_mask],
                            tokens[:, 1:][arrow_mask],
                        )
                    else:
                        loss_upd = _unmasked_next_token_ce(logits_upd, tokens)
                nonfinite_flag = nonfinite_flag | (~torch.isfinite(loss_upd))
                loss_upd.backward()
                model.online_optimizer.step()
                model.online_optimizer.zero_grad(set_to_none=True)
        elif is_hope and do_update:
            should_run_hope = is_selfmod or (not value_only_online_update) or chunk_has_arrow[c_idx]
            if should_run_hope:
                with torch.no_grad(), _autocast_ctx(dev, bf16):
                    teach_signal = compute_teach_signal(model, logits.detach(), tokens)
                    if value_only_online_update and not is_selfmod:
                        arrow_pos = (tokens == VOCAB.arrow_id).unsqueeze(-1).to(teach_signal.dtype)
                        teach_signal = teach_signal * arrow_pos
                    model(
                        tokens,
                        teach_signal=teach_signal,
                        fast_state=fast_state,
                        finalize_updates=False,
                        attention_cache=None,
                    )
                if is_selfmod:
                    raw_selfmod_telemetry.extend(pop_selfmod_telemetry(model))
                if return_update_trace:
                    update_trace.append(model.pop_update_metrics())
            elif return_update_trace:
                update_trace.append({})
        elif is_hope and return_update_trace:
            update_trace.append({})

        if track_per_chunk_norm:
            ratio, mem_ratio = compute_fast_weight_norm_ratio(
                model,
                fast_state,
                w0_sq_norm=w0_sq_norm,
                mem_w0_sq_norm=mem_w0_sq_norm,
            )
            norm_trace.append(ratio)
            if mem_ratio is not None:
                mem_ratio_final = mem_ratio

    _sync_device(dev)
    elapsed = time.perf_counter() - t0

    # Post-timing scoring & telemetry extraction (never inflates ms / 1k tokens).
    correct = 0
    total = 0
    ce_sum = 0.0
    nan_inf_count = int(nonfinite_flag.item())
    by_nominal_lag: dict[int, dict[str, float | int]] = {}
    by_group: dict[int, dict[str, float | int]] = {}
    by_phase_group: dict[str, dict[str, float | int]] = {}

    for logits_q, chunk in scored_outputs:
        stats = score_chunk_logits(logits_q, chunk)
        correct += int(stats["correct"])
        total += int(stats["total"])
        ce_sum += float(stats["ce_sum"])
        _merge_bucket(by_nominal_lag, stats["by_nominal_lag"])
        _merge_bucket(by_group, stats["by_group"])
        _merge_bucket(by_phase_group, stats["by_phase_group"])

    if not track_per_chunk_norm:
        ratio, mem_ratio = compute_fast_weight_norm_ratio(
            model,
            fast_state,
            w0_sq_norm=w0_sq_norm,
            mem_w0_sq_norm=mem_w0_sq_norm,
        )
        norm_trace.append(ratio)
        if mem_ratio is not None:
            mem_ratio_final = mem_ratio

    return EpisodeMetrics(
        regime=episode.regime,
        split=episode.split,
        episode_id=episode.episode_id,
        correct=correct,
        total=total,
        ce_sum=ce_sum,
        total_tokens=total_tokens,
        elapsed_sec=elapsed,
        nan_inf_count=nan_inf_count,
        by_nominal_lag=by_nominal_lag,
        by_group=by_group,
        by_phase_group=by_phase_group,
        fast_weight_norm_ratio_trace=norm_trace,
        memory_norm_ratio_final=mem_ratio_final,
        raw_selfmod_telemetry=raw_selfmod_telemetry,
        update_trace=update_trace,
    )


def evaluate_suite(
    model: nn.Module,
    episodes: Sequence[Episode],
    device: str | torch.device = "cpu",
    *,
    value_only_online_update: bool = False,
    update_on_probe_chunks: bool = False,
    disable_online_updates: bool = False,
    bf16: bool = False,
) -> AggregateMetrics:
    """Evaluate a sequence of episodes and aggregate strict pre-update metrics."""
    per_ep = [
        evaluate_episode(
            model,
            ep,
            device=device,
            value_only_online_update=value_only_online_update,
            update_on_probe_chunks=update_on_probe_chunks,
            disable_online_updates=disable_online_updates,
            bf16=bf16,
        )
        for ep in episodes
    ]
    return aggregate_episode_metrics(per_ep)


def _build_adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    embed_ptr = getattr(getattr(model, "embed", None), "weight", None)
    embed_data_ptr = embed_ptr.data_ptr() if embed_ptr is not None else -1

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        if ptr == embed_data_ptr or param.ndim < 2 or "norm" in name.lower() or "bias" in name:
            no_decay.append(param)
        else:
            decay.append(param)

    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_frozen_model(
    model: nn.Module,
    *,
    steps: int = 900,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 0.05,
    warmup_steps: int = 40,
    seed: int = 0,
    device: str | torch.device = "cpu",
    log_every: int = 100,
    mixed_horizon: bool = True,
    stage1_frac: float = 0.67,
    cross_chunk_weight: float = 1.0,
    lm_loss_weight: float = 0.1,
    bf16: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Train Arm 1 (frozen) exclusively on train keys (4..259).

    When mixed_horizon=True, uses a 2-stage curriculum:
      - Stage 1 (first stage1_frac of steps): within-chunk query CE to cleanly form
        the induction circuit without conflicting random-key/write-ARROW gradients.
      - Stage 2 (remaining steps): 50/50 within-chunk + cross-chunk query CE plus
        light lm_loss_weight (default 0.1, validated to slash syntax/value LoRA grad
        interference from 1.685 -> 0.405 while keeping wc_acc >= 0.95 & lh_ce ~= 4.47).
    """
    dev = torch.device(device)
    model.to(dev)
    model.train()

    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(_build_adamw_param_groups(model, weight_decay), lr=lr)
    stage1_steps = int(round(steps * stage1_frac)) if mixed_horizon else steps

    history: list[dict[str, float | int]] = []
    total_tokens = 0
    within_chunk_q_targets = 0
    cross_chunk_q_targets = 0
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        if mixed_horizon and step > stage1_steps:
            tokens, query_mask, target_values, is_cross = sample_mixed_chunk_batch(
                batch_size, rng, split="train", within_chunk_prob=0.5
            )
            is_cross = is_cross.to(dev)
        else:
            tokens, query_mask, target_values = sample_within_chunk_batch(
                batch_size, rng, split="train"
            )
            is_cross = None

        tokens = tokens.to(dev)
        query_mask = query_mask.to(dev)
        target_values = target_values.to(dev)
        total_tokens += tokens.numel()

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(dev, bf16):
            logits = model(tokens, teach_signal=None, fast_state=None, attention_cache=None)
            if is_cross is not None:
                wc_mask = query_mask & (~is_cross).unsqueeze(1)
                cc_mask = query_mask & is_cross.unsqueeze(1)
                n_wc = int(wc_mask.sum().item())
                n_cc = int(cc_mask.sum().item())
                within_chunk_q_targets += n_wc
                cross_chunk_q_targets += n_cc
                loss = logits.new_zeros((), dtype=torch.float32)
                if n_wc > 0:
                    loss = loss + F.cross_entropy(logits[wc_mask].float(), target_values[wc_mask])
                if n_cc > 0:
                    loss = loss + cross_chunk_weight * F.cross_entropy(
                        logits[cc_mask].float(), target_values[cc_mask]
                    )
                if lm_loss_weight > 0.0:
                    loss = loss + lm_loss_weight * _unmasked_next_token_ce(logits, tokens)
            else:
                wc_mask = query_mask
                within_chunk_q_targets += int(wc_mask.sum().item())
                loss = F.cross_entropy(logits[query_mask].float(), target_values[query_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % log_every == 0 or step == steps:
            with torch.no_grad():
                if bool(wc_mask.any()):
                    wc_logits = logits[wc_mask].float()
                    wc_targets = target_values[wc_mask]
                    acc = float((wc_logits.argmax(dim=-1) == wc_targets).float().mean().item())
                else:
                    acc = 0.0
            history.append(
                {
                    "step": step,
                    "loss": float(loss.item()),
                    "train_acc": acc,
                    "lr": cur_lr,
                }
            )
            if verbose:
                el = time.perf_counter() - t0
                tps = total_tokens / max(el, 1e-6)
                eta = (el / step) * (steps - step)
                stg = 2 if (mixed_horizon and step > stage1_steps) else 1
                print(
                    f"[train] frozen step={step}/{steps} stage={stg} loss={float(loss.item()):.4f} "
                    f"wc_acc={acc:.3f} tok/s={tps:,.0f} elapsed={el:.1f}s eta={eta:.1f}s",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    return {
        "steps": steps,
        "elapsed_sec": elapsed,
        "total_tokens_trained": total_tokens,
        "within_chunk_query_targets": within_chunk_q_targets,
        "cross_chunk_query_targets": cross_chunk_q_targets,
        "final_loss": float(history[-1]["loss"]),
        "final_train_acc": float(history[-1]["train_acc"]),
        "history": history,
    }


def _group_episodes_for_microbatches(
    episodes: list[Episode],
    *,
    batch_size: int,
) -> list[list[Episode]]:
    if batch_size <= 1:
        return [[ep] for ep in episodes]
    grouped: dict[tuple[str, int], list[Episode]] = defaultdict(list)
    for ep in episodes:
        grouped[(ep.regime, len(ep.chunks))].append(ep)
    microbatches: list[list[Episode]] = []
    for bucket in grouped.values():
        for start in range(0, len(bucket), batch_size):
            microbatches.append(bucket[start : start + batch_size])
    return microbatches


def train_arm(
    model: nn.Module,
    arm: str,
    *,
    steps: int = 900,
    batch_size: int = 32,
    episodes_per_step: int = 1,
    tokens_per_step: int | None = None,
    selfmod_batch_size: int = 1,
    lr: float = 5e-4,
    weight_decay: float = 0.05,
    warmup_steps: int = 40,
    seed: int = 0,
    device: str | torch.device = "cpu",
    log_every: int = 100,
    stage1_frac: float = 0.67,
    cross_chunk_weight: float = 1.0,
    lm_loss_weight: float = 0.1,
    bf16: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Unified 2-stage mixed-horizon pretraining entry point across all trainable arms.

    - Uses a cumulative token budget (`total_tokens + step_tokens >= step * tokens_per_step`)
      so total token exposure matches `frozen` within < 0.1%.
    - Stage 1 (single-chunk within_chunk, zero Pass 2 updates) runs batched across all
      step episodes for ~32x speedup on GPU with exact equivalence to B=1 zero-delta init.
    - Normalizes within-chunk query CE, cross-chunk query CE, and Stage 2 LM CE separately
      by exact token/query counts across the step (zero filler-chunk dilution).
    - Keeps `query_pre` in `selective_overwrite` strictly read-only, matching eval.
    - Supports zero-padding length/regime-grouped batching ONLY for `hope_selfmod` in Stage 2;
      CMS arms (`hope_cms`, `hope_cms_equal`, `hope_cms_single`) always run Stage 2 at B=1.
    """
    arm_norm = arm.strip().lower()
    if arm_norm == "frozen":
        return train_frozen_model(
            model,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            warmup_steps=warmup_steps,
            seed=seed,
            device=device,
            log_every=log_every,
            mixed_horizon=True,
            stage1_frac=stage1_frac,
            cross_chunk_weight=cross_chunk_weight,
            lm_loss_weight=lm_loss_weight,
            bf16=bf16,
            verbose=verbose,
        )
    if arm_norm in LORA_ARMS:
        raise ValueError(f"{arm_norm} wraps a pretrained frozen base; do not pretrain separately.")
    if arm_norm not in HOPE_TRAINABLE_ARMS:
        raise ValueError(f"Unsupported arm={arm!r}")

    dev = torch.device(device)
    model.to(dev)
    model.train()

    effective_bs = int(selfmod_batch_size) if arm_norm == "hope_selfmod" else 1
    if effective_bs < 1:
        raise ValueError(f"selfmod_batch_size must be >= 1, got {selfmod_batch_size}")

    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(_build_adamw_param_groups(model, weight_decay), lr=lr)
    stage1_steps = int(round(steps * stage1_frac))

    history: list[dict[str, float | int]] = []
    cms_updates_by_level: dict[str, float] = {}
    total_tokens_trained = 0
    within_chunk_q_targets = 0
    cross_chunk_q_targets = 0
    max_train_lag = 0
    ep_counter = 0

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        in_stage2 = step > stage1_steps
        use_lm = in_stage2 and (lm_loss_weight > 0.0)

        # Sample episodes up to cumulative token target (always >= 1 episode per step).
        step_eps: list[Episode] = []
        step_tokens = 0
        while True:
            if in_stage2:
                ep = sample_mixed_train_episode(rng, ep_counter, base_seed=seed)
            else:
                ep = generate_episode("train", "within_chunk", ep_counter, base_seed=seed)
            ep_counter += 1
            step_eps.append(ep)
            ep_tokens = sum(int(c.tokens.numel()) for c in ep.chunks)
            step_tokens += ep_tokens
            ep_nom_lag = int(ep.meta.get("nominal_lag", 0))
            if ep_nom_lag > max_train_lag:
                max_train_lag = ep_nom_lag

            if tokens_per_step is not None:
                if total_tokens_trained + step_tokens >= step * tokens_per_step:
                    break
            elif len(step_eps) >= episodes_per_step:
                break

        # Exact step-level denominators (never dilute query CE by filler chunks).
        n_wc_q = 0
        n_cc_q = 0
        n_lm_tok = 0
        for ep in step_eps:
            is_wc = ep.regime == "within_chunk"
            for c in ep.chunks:
                nq = int(c.query_mask.sum().item())
                if is_wc:
                    n_wc_q += nq
                else:
                    n_cc_q += nq
                n_lm_tok += int(c.tokens.numel()) - 1

        within_chunk_q_targets += n_wc_q
        cross_chunk_q_targets += n_cc_q
        total_tokens_trained += step_tokens

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        if not in_stage2:
            # Stage 1 is strictly single-chunk within_chunk with zero Pass 2 updates;
            # batching fast_state=None is mathematically identical to B=1 zero-delta init.
            batch = collate_chunks([ep.chunks[0] for ep in step_eps])
            tokens = batch["tokens"].to(dev)
            qm = batch["query_mask"].to(dev)
            tv = batch["target_values"].to(dev)
            with _autocast_ctx(dev, bf16):
                logits = model(
                    tokens,
                    teach_signal=None,
                    fast_state=None,
                    attention_cache=None,
                )
                loss = F.cross_entropy(logits[qm].float(), tv[qm], reduction="mean")
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"Non-finite Stage 1 loss in arm={arm_norm} step={step}")
            loss.backward()
            step_loss = float(loss.detach().item())
        else:
            microbatches = _group_episodes_for_microbatches(step_eps, batch_size=effective_bs)
            for mb_eps in microbatches:
                is_wc_ep = mb_eps[0].regime == "within_chunk"
                fast_state = model.init_fast_state()
                n_chunks = len(mb_eps[0].chunks)

                for c_idx, chunk_rows in enumerate(zip(*(e.chunks for e in mb_eps), strict=True)):
                    batch = collate_chunks(chunk_rows)
                    tokens = batch["tokens"].to(dev)
                    qm = batch["query_mask"].to(dev)
                    tv = batch["target_values"].to(dev)
                    has_query = bool(qm.any())
                    need_grad = has_query or use_lm

                    if need_grad:
                        with _autocast_ctx(dev, bf16):
                            logits = model(
                                tokens,
                                teach_signal=None,
                                fast_state=fast_state,
                                attention_cache=None,
                            )
                            loss = logits.new_zeros((), dtype=torch.float32)
                            if has_query:
                                q_sum = F.cross_entropy(
                                    logits[qm].float(), tv[qm], reduction="sum"
                                )
                                if is_wc_ep and n_wc_q > 0:
                                    loss = loss + q_sum / float(n_wc_q)
                                elif (not is_wc_ep) and n_cc_q > 0:
                                    loss = loss + cross_chunk_weight * (q_sum / float(n_cc_q))
                            if use_lm and n_lm_tok > 0:
                                lm_sum = F.cross_entropy(
                                    logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
                                    tokens[:, 1:].reshape(-1),
                                    reduction="sum",
                                )
                                loss = loss + lm_loss_weight * (lm_sum / float(n_lm_tok))
                        if not bool(torch.isfinite(loss).item()):
                            raise RuntimeError(
                                f"Non-finite training loss in arm={arm_norm} "
                                f"step={step} chunk={c_idx}"
                            )
                        loss.backward()
                        step_loss += float(loss.detach().item())
                    else:
                        with torch.no_grad(), _autocast_ctx(dev, bf16):
                            logits = model(
                                tokens,
                                teach_signal=None,
                                fast_state=fast_state,
                                attention_cache=None,
                            )

                    # Pass 2: Read-only query_pre (matching eval); update fast state on non-probe.
                    is_probe_pre = chunk_rows[0].phase == "query_pre"
                    if c_idx < n_chunks - 1 and not is_probe_pre:
                        with torch.no_grad(), _autocast_ctx(dev, bf16):
                            teach_signal = compute_teach_signal(model, logits.detach(), tokens)
                            model(
                                tokens,
                                teach_signal=teach_signal,
                                fast_state=fast_state,
                                finalize_updates=False,
                                attention_cache=None,
                            )
                        _accumulate_cms_updates(cms_updates_by_level, model.pop_update_metrics())
                        pop_selfmod_telemetry(model)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % log_every == 0 or step == steps:
            history.append(
                {
                    "step": step,
                    "loss": step_loss,
                    "lr": cur_lr,
                    "step_tokens": step_tokens,
                }
            )
            if verbose:
                el = time.perf_counter() - t0
                tps = total_tokens_trained / max(el, 1e-6)
                eta = (el / step) * (steps - step)
                stg = 2 if in_stage2 else 1
                print(
                    f"[train] {arm_norm} step={step}/{steps} stage={stg} "
                    f"loss={step_loss:.4f} tok/s={tps:,.0f} elapsed={el:.1f}s eta={eta:.1f}s",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    return {
        "steps": steps,
        "elapsed_sec": elapsed,
        "total_tokens_trained": total_tokens_trained,
        "within_chunk_query_targets": within_chunk_q_targets,
        "cross_chunk_query_targets": cross_chunk_q_targets,
        "max_train_lag": max_train_lag,
        "cms_updates_by_level": cms_updates_by_level,
        "final_loss": float(history[-1]["loss"]),
        "history": history,
    }
