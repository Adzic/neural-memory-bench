"""Resumable Phase 2 Experiment A CLI: pretrain, val-tune, test-eval, and gates.

Modes:
  - pilot:     Seed 0 on the 5 core checkpoints + val within_chunk & lag=128 gates.
  - core:      Seeds 0, 1, 2 on the 5 core checkpoints + full val/test sweeps.
  - full_grid: Adds the remaining 6 hope_selfmod (4 init x 2 qk_norm) cells on Seed 0.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from nmb.data import CHANCE_ACC, generate_episode
from nmb.metrics import aggregate_episode_metrics
from nmb.models import (
    ArmConfig,
    OnlineLoRAModel,
    build_model,
    cms_updates_per_512_tokens,
    count_active_params,
    count_plastic_params,
    count_total_params,
    set_cms_lr_scale,
    set_online_lr,
    set_selfmod_eta_scale,
)
from nmb.runner import evaluate_episode, evaluate_suite, train_arm

LORA_LR_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
CMS_SCALE_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)
SELFMOD_ETA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
TEST_LAGS = (128, 512, 2048)

CORE_CHECKPOINTS: list[tuple[str, ArmConfig]] = [
    ("frozen", ArmConfig(arm="frozen")),
    ("hope_cms", ArmConfig(arm="hope_cms")),
    ("hope_cms_equal", ArmConfig(arm="hope_cms_equal")),
    (
        "hope_selfmod__default__qkF",
        ArmConfig(arm="hope_selfmod", selfmod_init="default", selfmod_qk_l2_norm=False),
    ),
    (
        "hope_selfmod__very_high_alpha__qkT",
        ArmConfig(arm="hope_selfmod", selfmod_init="very_high_alpha", selfmod_qk_l2_norm=True),
    ),
]

EXTRA_SELFMOD_CHECKPOINTS: list[tuple[str, ArmConfig]] = [
    (
        "hope_selfmod__default__qkT",
        ArmConfig(arm="hope_selfmod", selfmod_init="default", selfmod_qk_l2_norm=True),
    ),
    (
        "hope_selfmod__high_alpha__qkF",
        ArmConfig(arm="hope_selfmod", selfmod_init="high_alpha", selfmod_qk_l2_norm=False),
    ),
    (
        "hope_selfmod__high_alpha__qkT",
        ArmConfig(arm="hope_selfmod", selfmod_init="high_alpha", selfmod_qk_l2_norm=True),
    ),
    (
        "hope_selfmod__very_high_alpha__qkF",
        ArmConfig(arm="hope_selfmod", selfmod_init="very_high_alpha", selfmod_qk_l2_norm=False),
    ),
    (
        "hope_selfmod__no_decay__qkF",
        ArmConfig(arm="hope_selfmod", selfmod_init="no_decay", selfmod_qk_l2_norm=False),
    ),
    (
        "hope_selfmod__no_decay__qkT",
        ArmConfig(arm="hope_selfmod", selfmod_init="no_decay", selfmod_qk_l2_norm=True),
    ),
]


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _mode_plan(mode: str) -> list[tuple[str, ArmConfig, int]]:
    if mode == "pilot":
        return [(key, cfg, 0) for key, cfg in CORE_CHECKPOINTS]
    if mode == "core":
        out: list[tuple[str, ArmConfig, int]] = []
        for seed in (0, 1, 2):
            for key, cfg in CORE_CHECKPOINTS:
                out.append((key, cfg, seed))
        return out
    if mode == "full_grid":
        return [(key, cfg, 0) for key, cfg in (*CORE_CHECKPOINTS, *EXTRA_SELFMOD_CHECKPOINTS)]
    raise ValueError(f"Unsupported mode={mode!r}")


def _build_val_tuning_episodes(n_eps: int) -> dict[str, list[Any]]:
    return {
        "within_chunk": [generate_episode("val", "within_chunk", i) for i in range(n_eps)],
        "lag_128": [generate_episode("val", "long_horizon", i, lag=128) for i in range(n_eps)],
        "lag_512": [generate_episode("val", "long_horizon", i, lag=512) for i in range(n_eps)],
        "selective_overwrite": [
            generate_episode("val", "selective_overwrite", i) for i in range(n_eps)
        ],
    }


def _build_test_episodes(n_eps: int) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {
        "within_chunk": [generate_episode("test", "within_chunk", i) for i in range(n_eps)],
        "selective_overwrite": [
            generate_episode("test", "selective_overwrite", i) for i in range(n_eps)
        ],
        "noise_burst": [
            generate_episode("test", "noise_burst", i, noise_chunks=4) for i in range(n_eps)
        ],
    }
    for lag in TEST_LAGS:
        out[f"lag_{lag}"] = [
            generate_episode("test", "long_horizon", i, lag=lag) for i in range(n_eps)
        ]
    return out


def _instantiate_and_load(ckpt_path: Path, cfg: ArmConfig, device: torch.device) -> nn.Module:
    model = build_model(cfg).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model


def _pretrain_or_load_checkpoint(
    ckpt_key: str,
    base_cfg: ArmConfig,
    seed: int,
    *,
    output_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    val_wc_eps: list[Any],
) -> tuple[Path, dict[str, Any]]:
    ckpt_path = output_dir / "checkpoints" / f"{ckpt_key}_seed{seed}.pt"
    meta_path = output_dir / "checkpoints" / f"{ckpt_key}_seed{seed}_train.json"
    if ckpt_path.exists() and meta_path.exists():
        print(f"[resume] checkpoint {ckpt_key} seed={seed} already exists -> skipping pretrain")
        return ckpt_path, _load_json(meta_path)

    cfg = replace(base_cfg, seed=seed)
    model = build_model(cfg).to(device)
    tokens_per_step = int(args.batch_size) * 64
    summary = train_arm(
        model,
        cfg.arm,
        steps=int(args.train_steps),
        batch_size=int(args.batch_size),
        tokens_per_step=tokens_per_step,
        selfmod_batch_size=int(args.selfmod_batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        warmup_steps=int(args.warmup_steps),
        seed=seed,
        device=device,
        log_every=max(1, min(100, int(args.train_steps) // 5)),
        stage1_frac=float(args.stage1_frac),
        lm_loss_weight=float(args.lm_loss_weight),
        bf16=bool(args.bf16),
        verbose=True,
    )

    val_wc = evaluate_suite(
        model,
        val_wc_eps,
        device=device,
        disable_online_updates=True,
        bf16=bool(args.bf16),
    )
    meta: dict[str, Any] = {
        "ckpt_key": ckpt_key,
        "seed": seed,
        "arm_config": asdict(cfg),
        "active_params": count_active_params(model),
        "total_params": count_total_params(model),
        "plastic_params": count_plastic_params(model),
        "cms_updates_per_512_tokens": cms_updates_per_512_tokens(model),
        "train_summary": summary,
        "val_within_chunk_no_update": val_wc.to_dict(),
    }
    _atomic_torch_save(
        ckpt_path,
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "arm_config": asdict(cfg),
            "seed": seed,
        },
    )
    _atomic_write_json(meta_path, meta)
    print(
        f"[pretrain] {ckpt_key} seed={seed}: tokens={summary['total_tokens_trained']:,} "
        f"wc_q={summary['within_chunk_query_targets']:,} "
        f"cc_q={summary['cross_chunk_query_targets']:,} "
        f"val_wc_acc={val_wc.exact_match_acc:.4f} val_wc_ce={val_wc.ce:.3f} "
        f"elapsed={summary['elapsed_sec']:.1f}s"
    )
    return ckpt_path, meta


def _eval_tuning_combo(
    model: nn.Module,
    val_eps: dict[str, list[Any]],
    *,
    device: torch.device,
    value_only: bool,
    bf16: bool,
) -> dict[str, Any]:
    all_eps = [*val_eps["lag_128"], *val_eps["lag_512"], *val_eps["selective_overwrite"]]
    per_ep = [
        evaluate_episode(
            model,
            ep,
            device=device,
            value_only_online_update=value_only,
            update_on_probe_chunks=False,
            bf16=bf16,
        )
        for ep in all_eps
    ]
    agg = aggregate_episode_metrics(per_ep)
    lag128_agg = aggregate_episode_metrics(
        [m for m in per_ep if m.regime == "long_horizon" and 128 in m.by_nominal_lag]
    )
    return {
        "exact_match_acc": agg.exact_match_acc,
        "ce": agg.ce,
        "lag_128_acc": lag128_agg.exact_match_acc,
        "lag_128_ce": lag128_agg.ce,
        "nan_inf_count": agg.nan_inf_count,
        "fast_weight_norm_ratio_final": agg.fast_weight_norm_ratio_final,
        "wall_clock_ms_per_1k_tokens": agg.wall_clock_ms_per_1k_tokens,
    }


def _tune_on_val(
    arm_key: str,
    arm_kind: str,
    model: nn.Module,
    seed: int,
    *,
    output_dir: Path,
    val_eps: dict[str, list[Any]],
    device: torch.device,
    bf16: bool,
) -> dict[str, Any]:
    val_path = output_dir / "val" / f"{arm_key}_seed{seed}_val.json"
    if val_path.exists():
        print(f"[resume] val tune {arm_key} seed={seed} already exists -> skipping")
        return _load_json(val_path)

    # Zero-update baseline on this checkpoint's val lag=128 episodes.
    no_upd_l128 = evaluate_suite(
        model,
        val_eps["lag_128"],
        device=device,
        disable_online_updates=True,
        bf16=bf16,
    )

    candidates: list[dict[str, Any]] = []
    if arm_kind in {"online_lora_r8", "online_lora_r32"}:
        assert isinstance(model, OnlineLoRAModel)
        grid_values = list(LORA_LR_GRID)
        for lr in grid_values:
            set_online_lr(model, lr)
            for value_only in (False, True):
                res = _eval_tuning_combo(
                    model, val_eps, device=device, value_only=value_only, bf16=bf16
                )
                candidates.append(
                    {"param": "online_lr", "value": lr, "value_only": value_only, **res}
                )
    elif arm_kind in {"hope_cms", "hope_cms_equal"}:
        grid_values = list(CMS_SCALE_GRID)
        for scale in grid_values:
            applied_lr = set_cms_lr_scale(model, scale, base_lr=1e-3)
            for value_only in (False, True):
                res = _eval_tuning_combo(
                    model, val_eps, device=device, value_only=value_only, bf16=bf16
                )
                candidates.append(
                    {
                        "param": "cms_lr_scale",
                        "value": scale,
                        "applied_lr": applied_lr,
                        "value_only": value_only,
                        **res,
                    }
                )
    elif arm_kind == "hope_selfmod":
        grid_values = list(SELFMOD_ETA_GRID)
        for eta in grid_values:
            set_selfmod_eta_scale(model, eta)
            res = _eval_tuning_combo(model, val_eps, device=device, value_only=False, bf16=bf16)
            candidates.append({"param": "eta_scale", "value": eta, "value_only": False, **res})
    else:
        raise ValueError(f"Unexpected tunable arm_kind={arm_kind!r}")

    valid = [c for c in candidates if int(c["nan_inf_count"]) == 0]
    pool = valid if valid else candidates
    best = max(pool, key=lambda c: (float(c["exact_match_acc"]), -float(c["ce"])))
    hit_upper = best["value"] == max(grid_values)
    hit_lower = best["value"] == min(grid_values)

    payload: dict[str, Any] = {
        "arm_key": arm_key,
        "arm_kind": arm_kind,
        "seed": seed,
        "tier_updates_per_512_tokens": cms_updates_per_512_tokens(model),
        "val_lag_128_no_update_acc": no_upd_l128.exact_match_acc,
        "best": best,
        "hit_upper_boundary": hit_upper,
        "hit_lower_boundary": hit_lower,
        "candidates": candidates,
    }
    _atomic_write_json(val_path, payload)
    flag = " [WARN: UPPER EDGE]" if hit_upper else (" [WARN: LOWER EDGE]" if hit_lower else "")
    print(
        f"[val] {arm_key} seed={seed}: best {best['param']}={best['value']} "
        f"value_only={best['value_only']} acc={best['exact_match_acc']:.4f} "
        f"lag128={best['lag_128_acc']:.4f} (no_upd={no_upd_l128.exact_match_acc:.4f}){flag}"
    )
    return payload


def _apply_tuned_config(model: nn.Module, arm_kind: str, best: dict[str, Any]) -> None:
    if arm_kind in {"online_lora_r8", "online_lora_r32"}:
        assert isinstance(model, OnlineLoRAModel)
        set_online_lr(model, float(best["value"]))
    elif arm_kind in {"hope_cms", "hope_cms_equal"}:
        set_cms_lr_scale(model, float(best["value"]), base_lr=1e-3)
    elif arm_kind == "hope_selfmod":
        set_selfmod_eta_scale(model, float(best["value"]))


def _eval_test_arm(
    arm_key: str,
    arm_kind: str,
    model: nn.Module,
    seed: int,
    *,
    output_dir: Path,
    meta: dict[str, Any],
    val_result: dict[str, Any] | None,
    test_eps: dict[str, list[Any]],
    device: torch.device,
    bf16: bool,
) -> dict[str, Any]:
    test_path = output_dir / "test" / f"{arm_key}_seed{seed}_test.json"
    if test_path.exists():
        print(f"[resume] test eval {arm_key} seed={seed} already exists -> skipping")
        return _load_json(test_path)

    best_value_only = False
    if val_result is not None:
        best = val_result["best"]
        _apply_tuned_config(model, arm_kind, best)
        best_value_only = bool(best.get("value_only", False))

    regimes: dict[str, Any] = {}
    no_update: dict[str, Any] = {}

    is_adaptive = arm_kind != "frozen"
    is_masked_capable = arm_kind in {
        "online_lora_r8",
        "online_lora_r32",
        "hope_cms",
        "hope_cms_equal",
    }

    for r_name, eps in test_eps.items():
        if not is_adaptive:
            agg = evaluate_suite(
                model, eps, device=device, disable_online_updates=True, bf16=bf16
            )
            regimes[r_name] = agg.to_dict()
            no_update[r_name] = agg.to_dict()
        else:
            agg = evaluate_suite(
                model,
                eps,
                device=device,
                value_only_online_update=best_value_only,
                update_on_probe_chunks=False,
                bf16=bf16,
            )
            regimes[r_name] = agg.to_dict()

            agg_nu = evaluate_suite(
                model,
                eps,
                device=device,
                disable_online_updates=True,
                bf16=bf16,
            )
            no_update[r_name] = agg_nu.to_dict()

    # Explicitly separate unrestricted vs masked noise robustness.
    noise_variants: dict[str, Any] = {}
    noise_eps = test_eps["noise_burst"]
    if is_adaptive:
        noise_variants["unrestricted"] = evaluate_suite(
            model,
            noise_eps,
            device=device,
            value_only_online_update=False,
            update_on_probe_chunks=False,
            bf16=bf16,
        ).to_dict()
        if is_masked_capable:
            noise_variants["value_only"] = evaluate_suite(
                model,
                noise_eps,
                device=device,
                value_only_online_update=True,
                update_on_probe_chunks=False,
                bf16=bf16,
            ).to_dict()
    else:
        noise_variants["unrestricted"] = regimes["noise_burst"]

    payload: dict[str, Any] = {
        "arm_key": arm_key,
        "arm_kind": arm_kind,
        "seed": seed,
        "active_params": count_active_params(model),
        "total_params": count_total_params(model),
        "plastic_params": count_plastic_params(model),
        "tier_updates_per_512_tokens": cms_updates_per_512_tokens(model),
        "best_val": None if val_result is None else val_result["best"],
        "hit_upper_boundary": False if val_result is None else val_result["hit_upper_boundary"],
        "hit_lower_boundary": False if val_result is None else val_result["hit_lower_boundary"],
        "total_tokens_trained": meta["train_summary"]["total_tokens_trained"],
        "regimes": regimes,
        "no_update": no_update,
        "noise_variants": noise_variants,
    }
    _atomic_write_json(test_path, payload)
    print(
        f"[test] {arm_key} seed={seed}: wc={regimes['within_chunk']['exact_match_acc']:.3f} "
        f"l128={regimes['lag_128']['exact_match_acc']:.3f} "
        f"l512={regimes['lag_512']['exact_match_acc']:.3f} "
        f"l2048={regimes['lag_2048']['exact_match_acc']:.3f} "
        f"ov={regimes['selective_overwrite']['overwrite_acc']:.3f} "
        f"noise={noise_variants['unrestricted']['exact_match_acc']:.3f}"
    )
    return payload


def _print_pilot_gates(
    train_metas: dict[str, dict[str, Any]],
    val_results: dict[str, dict[str, Any]],
) -> None:
    print("\n=== PILOT GATE 1: Pretrained val within_chunk Sanity (no_update) ===")
    print(f"{'Checkpoint':<38} {'Tokens':>10} {'WC Acc':>8} {'WC CE':>8}")
    print("-" * 68)
    for key, meta in train_metas.items():
        wc = meta["val_within_chunk_no_update"]
        toks = meta["train_summary"]["total_tokens_trained"]
        note = " (no attn)" if key.startswith("hope_selfmod") else ""
        print(f"{key + note:<48} {toks:>10,} {wc['exact_match_acc']:>8.4f} {wc['ce']:>8.3f}")

    print("\n=== PILOT GATE 2: Short-Lag (lag=128) Recall vs Chance & no_update ===")
    print(f"{'Arm':<38} {'Lag128':>8} {'NoUpd':>8} {'Lift':>8} {'Chance':>8} {'Edge':>6}")
    print("-" * 80)
    for key, vr in val_results.items():
        l128 = float(vr["best"]["lag_128_acc"])
        nu = float(vr["val_lag_128_no_update_acc"])
        edge = "UP" if vr["hit_upper_boundary"] else ("LO" if vr["hit_lower_boundary"] else "-")
        print(f"{key:<38} {l128:>8.4f} {nu:>8.4f} {l128 - nu:>+8.4f} {CHANCE_ACC:>8.4f} {edge:>6}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("pilot", "core", "full_grid"), default="pilot")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/exp_a"))
    ap.add_argument("--train-steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--selfmod-batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--stage1-frac", type=float, default=0.67)
    ap.add_argument("--lm-loss-weight", type=float, default=0.1)
    ap.add_argument("--val-episodes", type=int, default=16)
    ap.add_argument("--test-episodes", type=int, default=32)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    device = _resolve_device(args.device)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[exp_a] mode={args.mode} device={device} bf16={args.bf16} out={out_dir}")

    plan = _mode_plan(args.mode)
    val_eps = _build_val_tuning_episodes(int(args.val_episodes))
    test_eps = _build_test_episodes(int(args.test_episodes))

    train_metas: dict[str, dict[str, Any]] = {}
    val_results: dict[str, dict[str, Any]] = {}
    test_results: dict[str, dict[str, Any]] = {}

    # Stage 1: Pretrain (or resume) all checkpoints in plan.
    ckpt_records: list[tuple[str, ArmConfig, int, Path, dict[str, Any]]] = []
    for ckpt_key, cfg, seed in plan:
        ckpt_path, meta = _pretrain_or_load_checkpoint(
            ckpt_key,
            cfg,
            seed,
            output_dir=out_dir,
            args=args,
            device=device,
            val_wc_eps=val_eps["within_chunk"],
        )
        train_metas[f"{ckpt_key}_seed{seed}"] = meta
        ckpt_records.append((ckpt_key, cfg, seed, ckpt_path, meta))

    # Stage 2: Val tuning (strictly val split, frozen before test).
    arm_jobs: list[tuple[str, str, int, nn.Module, dict[str, Any], dict[str, Any] | None]] = []
    for ckpt_key, cfg, seed, ckpt_path, meta in ckpt_records:
        seed_cfg = replace(cfg, seed=seed)
        if cfg.arm == "frozen":
            frozen_model = _instantiate_and_load(ckpt_path, seed_cfg, device)
            arm_jobs.append((ckpt_key, "frozen", seed, frozen_model, meta, None))
            for lora_arm in ("online_lora_r8", "online_lora_r32"):
                lora_cfg = ArmConfig(arm=lora_arm, seed=seed)
                lora_model = OnlineLoRAModel.from_frozen_base(frozen_model, lora_cfg).to(device)
                vr = _tune_on_val(
                    lora_arm,
                    lora_arm,
                    lora_model,
                    seed,
                    output_dir=out_dir,
                    val_eps=val_eps,
                    device=device,
                    bf16=bool(args.bf16),
                )
                val_results[f"{lora_arm}_seed{seed}"] = vr
                arm_jobs.append((lora_arm, lora_arm, seed, lora_model, meta, vr))
        else:
            model = _instantiate_and_load(ckpt_path, seed_cfg, device)
            vr = _tune_on_val(
                ckpt_key,
                cfg.arm,
                model,
                seed,
                output_dir=out_dir,
                val_eps=val_eps,
                device=device,
                bf16=bool(args.bf16),
            )
            val_results[f"{ckpt_key}_seed{seed}"] = vr
            arm_jobs.append((ckpt_key, cfg.arm, seed, model, meta, vr))

    if args.mode == "pilot":
        _print_pilot_gates(train_metas, val_results)

    # Stage 3: Held-out test evaluation + no_update controls.
    for arm_key, arm_kind, seed, model, meta, vr in arm_jobs:
        tr = _eval_test_arm(
            arm_key,
            arm_kind,
            model,
            seed,
            output_dir=out_dir,
            meta=meta,
            val_result=vr,
            test_eps=test_eps,
            device=device,
            bf16=bool(args.bf16),
        )
        test_results[f"{arm_key}_seed{seed}"] = tr

    summary = {
        "mode": args.mode,
        "device": str(device),
        "bf16": bool(args.bf16),
        "train_steps": int(args.train_steps),
        "test_arms": sorted(test_results.keys()),
    }
    _atomic_write_json(out_dir / f"summary_{args.mode}.json", summary)
    return summary


if __name__ == "__main__":
    main()
