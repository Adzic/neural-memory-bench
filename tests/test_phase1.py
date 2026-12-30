"""Phase 1 / 1.5 CPU verification tests: parity, alignment, FP32 alpha, controls, and smoke."""

from __future__ import annotations

import json

import torch
from nested_learning.training import compute_teach_signal

from nmb.data import CHANCE_ACC, CHANCE_CE, CHUNK_SIZE, VOCAB, generate_episode
from nmb.metrics import aggregate_episode_metrics
from nmb.models import (
    ArmConfig,
    LoRALinear,
    OnlineLoRAModel,
    build_model,
    count_active_params,
    count_plastic_params,
    count_total_params,
)
from nmb.runner import evaluate_episode, evaluate_suite, train_arm, train_frozen_model


def _all_arm_specs() -> list[tuple[str, ArmConfig]]:
    return [
        ("frozen", ArmConfig(arm="frozen", seed=0)),
        ("online_lora_r8", ArmConfig(arm="online_lora_r8", seed=0)),
        ("online_lora_r32", ArmConfig(arm="online_lora_r32", seed=0)),
        ("hope_cms", ArmConfig(arm="hope_cms", seed=0)),
        ("hope_cms_equal", ArmConfig(arm="hope_cms_equal", seed=0)),
        ("hope_cms_single", ArmConfig(arm="hope_cms_single", seed=0)),
        (
            "hope_selfmod[def,qk=F]",
            ArmConfig(arm="hope_selfmod", selfmod_init="default", selfmod_qk_l2_norm=False, seed=0),
        ),
        (
            "hope_selfmod[def,qk=T]",
            ArmConfig(arm="hope_selfmod", selfmod_init="default", selfmod_qk_l2_norm=True, seed=0),
        ),
        (
            "hope_selfmod[hi,qk=F]",
            ArmConfig(
                arm="hope_selfmod", selfmod_init="high_alpha", selfmod_qk_l2_norm=False, seed=0
            ),
        ),
        (
            "hope_selfmod[hi,qk=T]",
            ArmConfig(
                arm="hope_selfmod", selfmod_init="high_alpha", selfmod_qk_l2_norm=True, seed=0
            ),
        ),
        (
            "hope_selfmod[vhi,qk=F]",
            ArmConfig(
                arm="hope_selfmod",
                selfmod_init="very_high_alpha",
                selfmod_qk_l2_norm=False,
                seed=0,
            ),
        ),
        (
            "hope_selfmod[nod,qk=F]",
            ArmConfig(
                arm="hope_selfmod", selfmod_init="no_decay", selfmod_qk_l2_norm=False, seed=0
            ),
        ),
    ]


def test_active_param_parity_and_isolation() -> None:
    specs = _all_arm_specs()
    models = {label: build_model(cfg) for label, cfg in specs}
    frozen_active = count_active_params(models["frozen"])

    print(
        f"\n{'Arm':<24} {'Active':>10} {'Total':>10} {'Plastic':>10} {'Delta%':>8}"
    )
    print("-" * 66)
    for label, cfg in specs:
        m = models[label]
        active = count_active_params(m)
        total = count_total_params(m)
        plastic = count_plastic_params(m)
        delta_pct = 100.0 * (active - frozen_active) / frozen_active
        print(f"{label:<24} {active:>10,} {total:>10,} {plastic:>10,} {delta_pct:>+7.2f}%")

        assert 1_500_000 <= active <= 3_000_000
        # online_lora_r32 adds 524k plastic params onto frozen (~+26.6% total); all others <=10%.
        if cfg.arm != "online_lora_r32":
            assert abs(delta_pct) <= 10.0, f"{label} deviates {delta_pct:.2f}% from frozen"

        # Tied embeddings and exact unit-norm key rows across all arms.
        assert m.lm_head.weight.data_ptr() == m.embed.weight.data_ptr()
        with torch.no_grad():
            tr_norm = float(m.embed.weight[VOCAB.train_key_ids].norm(dim=-1).mean().item())
            ev_norm = float(m.embed.weight[VOCAB.eval_key_ids].norm(dim=-1).mean().item())
        assert abs(tr_norm - 1.0) < 1e-4
        assert abs(ev_norm - 1.0) < 1e-4

        if isinstance(m, OnlineLoRAModel):
            assert not isinstance(m.base.embed, LoRALinear)
            assert not isinstance(m.base.lm_head, LoRALinear)
            assert len(m.lora_modules) == 4 * cfg.num_layers
            assert all(not p.requires_grad for p in m.base.embed.parameters())
            frozen_m = models["frozen"]
            assert torch.equal(m.embed.weight, frozen_m.embed.weight)
            assert torch.equal(
                m.base.blocks[0].attn.qkv.base.weight,
                frozen_m.blocks[0].attn.qkv.weight,
            )
        elif cfg.arm in {"frozen", "hope_cms", "hope_cms_equal", "hope_cms_single"}:
            for blk in m.blocks:
                assert blk.attn.config.qk_l2_norm is False
        elif cfg.arm == "hope_selfmod":
            for blk in m.blocks:
                assert blk.selfmod.config.qk_l2_norm is cfg.selfmod_qk_l2_norm
                assert blk.selfmod.config.adaptive_q is False
                assert blk.allowed_levels == set()

    # Exact parity between hope_cms and hope_cms_equal.
    assert count_active_params(models["hope_cms"]) == count_active_params(models["hope_cms_equal"])
    assert count_plastic_params(models["hope_cms"]) == count_plastic_params(
        models["hope_cms_equal"]
    )
    # online_lora_r32 plastic params match hope_selfmod within ±5%.
    r32_plastic = count_plastic_params(models["online_lora_r32"])
    sm_plastic = count_plastic_params(models["hope_selfmod[def,qk=F]"])
    assert abs(r32_plastic - sm_plastic) / sm_plastic <= 0.05


def test_strict_pre_update_invariance_and_zero_kv_cache_all_arms() -> None:
    ep = generate_episode("test", "long_horizon", 42, lag=128)
    q_chunk = ep.chunks[-1]
    q_pos = torch.where(q_chunk.query_mask)[0].tolist()

    for cfg in (
        ArmConfig(arm="online_lora_r8", seed=0),
        ArmConfig(arm="hope_cms", seed=0),
        ArmConfig(arm="hope_cms_equal", seed=0),
        ArmConfig(arm="hope_selfmod", selfmod_init="high_alpha", selfmod_qk_l2_norm=True, seed=0),
    ):
        model = build_model(cfg)
        model.eval()
        embed_before = model.embed.weight.detach().clone()

        fast_state = None
        if isinstance(model, OnlineLoRAModel):
            model.reset_online_state()
        else:
            fast_state = model.init_fast_state()

        for chunk in ep.chunks[:-1]:
            tokens = chunk.tokens.unsqueeze(0)
            if isinstance(model, OnlineLoRAModel):
                logits_p = model(tokens, attention_cache=None)
                loss_p = torch.nn.functional.cross_entropy(
                    logits_p[:, :-1, :].reshape(-1, logits_p.size(-1)),
                    tokens[:, 1:].reshape(-1),
                )
                model.online_optimizer.zero_grad(set_to_none=True)
                loss_p.backward()
                model.online_optimizer.step()
                model.online_optimizer.zero_grad(set_to_none=True)
            else:
                with torch.no_grad():
                    logits_p = model(tokens, fast_state=fast_state, attention_cache=None)
                    teach = compute_teach_signal(model, logits_p, tokens)
                    model(
                        tokens,
                        teach_signal=teach,
                        fast_state=fast_state,
                        finalize_updates=False,
                        attention_cache=None,
                    )

        if cfg.arm == "hope_selfmod":
            assert fast_state is not None
            for b_state in fast_state.blocks:
                for delta in b_state.cms_params["static_ffn"].values():
                    assert torch.count_nonzero(delta).item() == 0

        assert torch.equal(model.embed.weight, embed_before)

        with torch.no_grad():
            logits_orig = model(
                q_chunk.tokens.unsqueeze(0),
                teach_signal=None,
                fast_state=fast_state,
                attention_cache=None,
            )
            for idx in (0, 5, len(q_pos) - 1):
                pos = q_pos[idx]
                mutated = q_chunk.tokens.clone()
                old_val = int(mutated[pos + 1].item())
                new_val = VOCAB.val_start + ((old_val - VOCAB.val_start + 1) % VOCAB.num_values)
                mutated[pos + 1] = new_val
                if pos + 2 < CHUNK_SIZE:
                    mutated[pos + 2 :] = VOCAB.noise_start
                logits_mut = model(
                    mutated.unsqueeze(0),
                    teach_signal=None,
                    fast_state=fast_state,
                    attention_cache=None,
                )
                assert torch.equal(logits_orig[0, pos], logits_mut[0, pos]), (
                    f"Pre-update leakage in {cfg.arm} at pos={pos}"
                )


def test_cms_staggered_update_periods_and_logit_effect() -> None:
    ep = generate_episode("test", "long_horizon", 5, lag=512)  # 9 chunks = 576 tokens
    assert len(ep.chunks) == 9

    cms_multi = build_model(ArmConfig(arm="hope_cms", cms_lr=1e-2, seed=0))
    m_multi = evaluate_episode(cms_multi, ep, device="cpu", return_update_trace=True)
    trace = m_multi.update_trace
    assert len(trace) == 9

    print("\n[hope_cms staggered update trace (layer0)]")
    for c_idx, stats in enumerate(trace):
        f_upd = stats.get("layer0.cms.fast.updates_applied", 0.0)
        m_upd = stats.get("layer0.cms.mid.updates_applied", 0.0)
        s_upd = stats.get("layer0.cms.slow.updates_applied", 0.0)
        s_pend = stats.get("layer0.cms.slow.pending_tokens", 0.0)
        print(
            f"  chunk {c_idx}: fast={f_upd:.0f} mid={m_upd:.0f} "
            f"slow={s_upd:.0f} slow_pend={s_pend:.0f}"
        )
        assert f_upd == 8.0
        assert m_upd == 1.0
        if c_idx < 7:
            assert s_upd == 0.0
            assert s_pend == float((c_idx + 1) * CHUNK_SIZE)
        elif c_idx == 7:
            assert s_upd == 1.0
            assert s_pend == 0.0
        else:
            assert s_upd == 0.0
            assert s_pend == float(CHUNK_SIZE)

    cms_equal = build_model(ArmConfig(arm="hope_cms_equal", cms_lr=1e-2, seed=0))
    m_equal = evaluate_episode(cms_equal, ep, device="cpu", return_update_trace=True)
    for stats in m_equal.update_trace:
        assert stats.get("layer0.cms.tier0.updates_applied", 0.0) == 1.0
        assert stats.get("layer0.cms.tier1.updates_applied", 0.0) == 1.0
        assert stats.get("layer0.cms.tier2.updates_applied", 0.0) == 1.0

    cms_single = build_model(ArmConfig(arm="hope_cms_single", cms_lr=1e-2, seed=0))
    m_single = evaluate_episode(cms_single, ep, device="cpu", return_update_trace=True)
    for stats in m_single.update_trace:
        assert stats.get("layer0.cms.mid.updates_applied", 0.0) == 1.0
        assert "layer0.cms.fast.updates_applied" not in stats
        assert "layer0.cms.slow.updates_applied" not in stats

    cms_check = build_model(ArmConfig(arm="hope_cms", cms_lr=1e-2, seed=0))
    cms_check.eval()
    st_fresh = cms_check.init_fast_state()
    st_upd = cms_check.init_fast_state()
    c0 = ep.chunks[0].tokens.unsqueeze(0)
    c1 = ep.chunks[1].tokens.unsqueeze(0)
    with torch.no_grad():
        logits_c0 = cms_check(c0, fast_state=st_upd, attention_cache=None)
        teach_c0 = compute_teach_signal(cms_check, logits_c0, c0)
        cms_check(
            c0,
            teach_signal=teach_c0,
            fast_state=st_upd,
            finalize_updates=False,
            attention_cache=None,
        )
        out_fresh = cms_check(c1, fast_state=st_fresh, attention_cache=None)
        out_upd = cms_check(c1, fast_state=st_upd, attention_cache=None)
    assert not torch.equal(out_fresh, out_upd)


def test_slow_tier_fires_during_pretraining() -> None:
    model = build_model(ArmConfig(arm="hope_cms", seed=0))
    summary = train_arm(
        model,
        "hope_cms",
        steps=10,
        tokens_per_step=1024,
        stage1_frac=0.0,
        seed=0,
        device="cpu",
        log_every=5,
    )
    print(
        f"\n[hope_cms equalized train] tokens={summary['total_tokens_trained']} "
        f"max_lag={summary['max_train_lag']} cms_updates={summary['cms_updates_by_level']}"
    )
    assert summary["total_tokens_trained"] >= 10 * 1024
    assert summary["max_train_lag"] <= 1024
    assert summary["cms_updates_by_level"].get("slow", 0.0) > 0.0


def test_selfmod_bf16_autocast_alpha_fp32_precision() -> None:
    ep = generate_episode("val", "long_horizon", 0, lag=128)
    m_vhi = build_model(
        ArmConfig(arm="hope_selfmod", selfmod_init="very_high_alpha", selfmod_qk_l2_norm=False)
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        metrics_vhi = evaluate_episode(m_vhi, ep, device="cpu")
    sm_vhi = metrics_vhi.selfmod_telemetry
    assert sm_vhi is not None
    print(
        f"\n[bf16 autocast very_high_alpha] a_p50={sm_vhi['alpha_p50']:.6f} "
        f"a_p90={sm_vhi['alpha_p90']:.6f} "
        f"||W||/||W0||={metrics_vhi.fast_weight_norm_ratio_final:.4f}"
    )
    assert metrics_vhi.nan_inf_count == 0
    assert 0.995 < sm_vhi["alpha_p50"] < 1.0
    assert sm_vhi["alpha_p90"] < 1.0
    assert metrics_vhi.fast_weight_norm_ratio_final < 1.0

    m_nod = build_model(
        ArmConfig(arm="hope_selfmod", selfmod_init="no_decay", selfmod_qk_l2_norm=False)
    )
    metrics_nod = evaluate_episode(m_nod, ep, device="cpu")
    sm_nod = metrics_nod.selfmod_telemetry
    assert sm_nod is not None
    assert sm_nod["alpha_p50"] == 1.0
    assert sm_nod["alpha_p90"] == 1.0


def test_regime_b_readonly_pre_overwrite_probe() -> None:
    ep = generate_episode("val", "selective_overwrite", 0)
    assert ep.chunks[2].phase == "query_pre"
    for cfg in (
        ArmConfig(arm="online_lora_r8", online_lr=1e-2, seed=0),
        ArmConfig(arm="hope_cms", cms_lr=1e-2, seed=0),
        ArmConfig(arm="hope_selfmod", selfmod_init="high_alpha", seed=0),
    ):
        m = build_model(cfg)
        m_ro = evaluate_episode(m, ep, device="cpu", track_per_chunk_norm=True)
        # Default: chunk 2 (query_pre) is read-only -> norm ratio unchanged from chunk 1.
        assert m_ro.fast_weight_norm_ratio_trace[2] == m_ro.fast_weight_norm_ratio_trace[1], (
            f"{cfg.arm} mutated weights on read-only query_pre probe"
        )
        m_fb = evaluate_episode(
            m, ep, device="cpu", update_on_probe_chunks=True, track_per_chunk_norm=True
        )
        assert m_fb.fast_weight_norm_ratio_trace[2] != m_fb.fast_weight_norm_ratio_trace[1], (
            f"{cfg.arm} failed to update when update_on_probe_chunks=True"
        )


def test_value_only_online_update_toggle() -> None:
    ep = generate_episode("val", "noise_burst", 0, noise_chunks=2)
    assert ep.chunks[0].phase == "write"
    assert ep.chunks[1].phase == "noise"
    assert ep.chunks[2].phase == "noise"

    for cfg in (
        ArmConfig(arm="online_lora_r8", online_lr=1e-2, seed=0),
        ArmConfig(arm="hope_cms", cms_lr=1e-2, seed=0),
    ):
        m = build_model(cfg)
        res = evaluate_episode(
            m,
            ep,
            device="cpu",
            value_only_online_update=True,
            track_per_chunk_norm=True,
        )
        # Chunk 0 (write) has ARROW tokens -> updates weights; noise chunks have none -> flat.
        assert res.fast_weight_norm_ratio_trace[0] != 1.0
        assert res.fast_weight_norm_ratio_trace[1] == res.fast_weight_norm_ratio_trace[0]
        assert res.fast_weight_norm_ratio_trace[2] == res.fast_weight_norm_ratio_trace[0]


def test_frozen_mixed_horizon_calibration() -> None:
    model = build_model(ArmConfig(arm="frozen", seed=0))
    summary = train_frozen_model(
        model,
        steps=900,
        batch_size=32,
        lr=5e-4,
        weight_decay=0.05,
        warmup_steps=40,
        seed=0,
        device="cpu",
        log_every=150,
        mixed_horizon=True,
    )
    print(
        f"\n[frozen mixed train] steps={summary['steps']} "
        f"elapsed={summary['elapsed_sec']:.1f}s "
        f"final_loss={summary['final_loss']:.4f} "
        f"final_wc_train_acc={summary['final_train_acc']:.4f}"
    )

    wc_eval = evaluate_suite(
        model,
        [generate_episode("test", "within_chunk", i) for i in range(64)],
        device="cpu",
    )
    print(
        f"[frozen mixed eval within_chunk] acc={wc_eval.exact_match_acc:.4f} ce={wc_eval.ce:.4f}"
    )
    assert wc_eval.nan_inf_count == 0
    assert wc_eval.exact_match_acc >= 0.95

    for lag in (128, 512):
        lh_eval = evaluate_suite(
            model,
            [generate_episode("test", "long_horizon", i, lag=lag) for i in range(32)],
            device="cpu",
        )
        print(
            f"[frozen mixed eval long_horizon lag={lag}] acc={lh_eval.exact_match_acc:.4f} "
            f"(chance={CHANCE_ACC:.4f}) ce={lh_eval.ce:.4f} (chance_ce={CHANCE_CE:.4f})"
        )
        assert lh_eval.nan_inf_count == 0
        assert lh_eval.exact_match_acc <= 0.05
        assert 3.8 <= lh_eval.ce <= 4.7

    lora_model = OnlineLoRAModel.from_frozen_base(model, ArmConfig(arm="online_lora_r8", seed=0))
    lora_model.eval()
    sample_tok = generate_episode("test", "within_chunk", 0).chunks[0].tokens.unsqueeze(0)
    with torch.no_grad():
        assert torch.equal(
            model(sample_tok, attention_cache=None),
            lora_model(sample_tok, attention_cache=None),
        )


def test_phase1_10step_cpu_smoke_all_arms() -> None:
    eval_eps = [
        generate_episode("test", "long_horizon", 0, lag=128),
        generate_episode("test", "long_horizon", 1, lag=128),
        generate_episode("test", "selective_overwrite", 0),
        generate_episode("test", "selective_overwrite", 1),
        generate_episode("test", "noise_burst", 0, noise_chunks=2),
        generate_episode("test", "noise_burst", 1, noise_chunks=2),
    ]

    frozen_model = build_model(ArmConfig(arm="frozen", seed=0))
    frozen_train = train_arm(frozen_model, "frozen", steps=10, batch_size=8, seed=0, device="cpu")
    assert torch.isfinite(torch.tensor(frozen_train["final_loss"]))

    arm_runs: list[tuple[str, ArmConfig, torch.nn.Module]] = [
        ("frozen", ArmConfig(arm="frozen", seed=0), frozen_model),
        (
            "online_lora_r8",
            ArmConfig(arm="online_lora_r8", online_lr=1e-2, seed=0),
            OnlineLoRAModel.from_frozen_base(
                frozen_model, ArmConfig(arm="online_lora_r8", online_lr=1e-2, seed=0)
            ),
        ),
        (
            "online_lora_r32",
            ArmConfig(arm="online_lora_r32", online_lr=1e-2, seed=0),
            OnlineLoRAModel.from_frozen_base(
                frozen_model, ArmConfig(arm="online_lora_r32", online_lr=1e-2, seed=0)
            ),
        ),
    ]
    for label, cfg in _all_arm_specs():
        if cfg.arm in {"frozen", "online_lora_r8", "online_lora_r32"}:
            continue
        m = build_model(cfg)
        tr = train_arm(m, cfg.arm, steps=10, episodes_per_step=1, seed=0, device="cpu", log_every=5)
        assert torch.isfinite(torch.tensor(tr["final_loss"]))
        arm_runs.append((label, cfg, m))

    print(
        f"\n{'Arm':<24} {'Acc':>6} {'CE':>6} {'OvAcc':>6} {'FgtD':>6} "
        f"{'||W||/||W0||':>12} {'ms/1k':>7} {'a_p50':>6} {'l<0':>6} {'|l|>1':>6}"
    )
    print("-" * 98)
    for label, cfg, m in arm_runs:
        per_ep = [evaluate_episode(m, ep, device="cpu") for ep in eval_eps]
        agg = aggregate_episode_metrics(per_ep)
        payload = agg.to_dict()
        assert len(json.dumps(payload)) > 0
        assert agg.nan_inf_count == 0
        assert agg.has_nan_or_inf is False
        assert agg.overwrite_acc is not None
        assert agg.forgetting_delta is not None
        assert agg.wall_clock_ms_per_1k_tokens > 0.0

        sm = agg.selfmod_telemetry
        a_str = f"{sm['alpha_p50']:.3f}" if sm else "   -  "
        lt0_str = f"{sm['frac_lambda_lt_0']:.3f}" if sm else "   -  "
        gt1_str = f"{sm['frac_abs_lambda_gt_1']:.3f}" if sm else "   -  "
        print(
            f"{label:<24} {agg.exact_match_acc:>6.3f} {agg.ce:>6.2f} "
            f"{agg.overwrite_acc:>6.3f} {agg.forgetting_delta:>6.3f} "
            f"{agg.fast_weight_norm_ratio_final:>12.4f} {agg.wall_clock_ms_per_1k_tokens:>7.1f} "
            f"{a_str:>6} {lt0_str:>6} {gt1_str:>6}"
        )

        if cfg.arm == "hope_selfmod":
            assert sm is not None
            for k in (
                "alpha_p10",
                "alpha_p50",
                "alpha_p90",
                "lambda_p10",
                "lambda_p50",
                "lambda_p90",
                "frac_lambda_lt_0",
                "frac_abs_lambda_gt_1",
            ):
                assert k in sm
            if cfg.selfmod_init == "default":
                assert 0.35 <= sm["alpha_p50"] <= 0.65
                assert agg.fast_weight_norm_ratio_final < 0.5
            elif cfg.selfmod_init == "high_alpha":
                assert 0.95 <= sm["alpha_p50"] <= 0.995
            elif cfg.selfmod_init == "very_high_alpha":
                assert 0.995 < sm["alpha_p50"] < 1.0
            elif cfg.selfmod_init == "no_decay":
                assert sm["alpha_p50"] == 1.0
