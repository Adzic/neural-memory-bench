"""Phase 2 CLI, pre-flight fixes, LR-sweep propagation, and plotting CPU tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from nmb.data import generate_episode
from nmb.models import (
    ArmConfig,
    OnlineLoRAModel,
    build_model,
    cms_updates_per_512_tokens,
    set_cms_lr_scale,
    set_online_lr,
    set_selfmod_eta_scale,
)
from nmb.runner import evaluate_episode, train_arm


def _load_script_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cumulative_token_parity_and_curriculum_logging() -> None:
    target_tps = 1024
    steps = 10

    f_model = build_model(ArmConfig(arm="frozen", seed=0))
    f_res = train_arm(
        f_model,
        "frozen",
        steps=steps,
        batch_size=target_tps // 64,
        seed=0,
        device="cpu",
        stage1_frac=0.5,
        lm_loss_weight=0.1,
    )
    assert f_res["total_tokens_trained"] == steps * target_tps
    assert f_res["within_chunk_query_targets"] > 0
    assert f_res["cross_chunk_query_targets"] > 0

    cms_model = build_model(ArmConfig(arm="hope_cms", seed=0))
    cms_res = train_arm(
        cms_model,
        "hope_cms",
        steps=steps,
        tokens_per_step=target_tps,
        selfmod_batch_size=4,  # Must stay B=1 for CMS arms.
        seed=0,
        device="cpu",
        stage1_frac=0.5,
        lm_loss_weight=0.1,
    )
    assert cms_res["total_tokens_trained"] >= steps * target_tps
    # Cumulative overshoot bounded by a single episode (max lag=1024 -> 1088 tokens).
    assert cms_res["total_tokens_trained"] - steps * target_tps <= 1088
    assert cms_res["within_chunk_query_targets"] > 0
    assert cms_res["cross_chunk_query_targets"] > 0

    sm_model = build_model(
        ArmConfig(
            arm="hope_selfmod",
            selfmod_init="very_high_alpha",
            selfmod_qk_l2_norm=True,
            seed=0,
        )
    )
    sm_res = train_arm(
        sm_model,
        "hope_selfmod",
        steps=steps,
        tokens_per_step=target_tps,
        selfmod_batch_size=4,
        seed=0,
        device="cpu",
        stage1_frac=0.5,
        lm_loss_weight=0.1,
    )
    assert sm_res["total_tokens_trained"] >= steps * target_tps
    assert sm_res["total_tokens_trained"] - steps * target_tps <= 1088
    assert sm_res["within_chunk_query_targets"] > 0
    assert sm_res["cross_chunk_query_targets"] > 0
    assert sm_res["max_train_lag"] <= 1024


def test_lr_sweep_propagation_after_reset() -> None:
    # OnlineLoRA: reset_online_state must keep swept online_lr.
    lora = build_model(ArmConfig(arm="online_lora_r8", online_lr=1e-3, seed=0))
    assert isinstance(lora, OnlineLoRAModel)
    set_online_lr(lora, 3e-2)
    lora.reset_online_state()
    assert lora.online_optimizer.param_groups[0]["lr"] == 3e-2

    # CMS: fresh init_fast_state must adopt swept CMS LR scale, and tier counts match spec.
    cms = build_model(ArmConfig(arm="hope_cms", cms_lr=1e-3, seed=0))
    cms_eq = build_model(ArmConfig(arm="hope_cms_equal", cms_lr=1e-3, seed=0))
    assert cms_updates_per_512_tokens(cms) == 73
    assert cms_updates_per_512_tokens(cms_eq) == 24
    applied = set_cms_lr_scale(cms, 3.0, base_lr=1e-3)
    assert applied == 3e-3
    fs = cms.init_fast_state()
    for blk_state in fs.blocks:
        for level_name, lr in blk_state.level_manager.learning_rates.items():
            assert lr == 3e-3, f"level {level_name} did not adopt swept LR"

    # SelfMod: swept eta_scale must propagate into eta_mean telemetry.
    ep = generate_episode("val", "long_horizon", 0, lag=128)
    sm = build_model(ArmConfig(arm="hope_selfmod", selfmod_init="high_alpha", seed=0))
    set_selfmod_eta_scale(sm, 1e-4)
    m_lo = evaluate_episode(sm, ep, device="cpu")
    set_selfmod_eta_scale(sm, 1e-2)
    m_hi = evaluate_episode(sm, ep, device="cpu")
    assert m_lo.selfmod_telemetry is not None and m_hi.selfmod_telemetry is not None
    ratio = m_hi.selfmod_telemetry["eta_mean"] / m_lo.selfmod_telemetry["eta_mean"]
    assert 50.0 < ratio < 200.0


def test_bf16_autocast_uncached_lora_and_no_update_control() -> None:
    ep = generate_episode("val", "long_horizon", 0, lag=128)

    lora = build_model(ArmConfig(arm="online_lora_r8", online_lr=1e-2, seed=0))
    assert isinstance(lora, OnlineLoRAModel)
    m_upd = evaluate_episode(lora, ep, device="cpu", bf16=True)
    assert m_upd.nan_inf_count == 0
    b_sq = sum(float(mod.lora_B.detach().square().sum().item()) for mod in lora.lora_modules)
    assert b_sq > 0.0

    # Zero-update controls across Arms 2, 3, and 4.
    m_nu_lora = evaluate_episode(lora, ep, device="cpu", disable_online_updates=True)
    assert m_nu_lora.fast_weight_norm_ratio_final == 1.0
    b_sq_nu = sum(float(mod.lora_B.detach().square().sum().item()) for mod in lora.lora_modules)
    assert b_sq_nu == 0.0

    cms = build_model(ArmConfig(arm="hope_cms", cms_lr=1e-2, seed=0))
    m_nu_cms = evaluate_episode(cms, ep, device="cpu", disable_online_updates=True)
    assert m_nu_cms.fast_weight_norm_ratio_final == 1.0

    sm = build_model(
        ArmConfig(arm="hope_selfmod", selfmod_init="very_high_alpha", selfmod_qk_l2_norm=True)
    )
    m_nu_sm = evaluate_episode(sm, ep, device="cpu", disable_online_updates=True)
    assert m_nu_sm.fast_weight_norm_ratio_final == 1.0
    assert m_nu_sm.selfmod_telemetry is None

    m_sm_bf16 = evaluate_episode(sm, ep, device="cpu", bf16=True)
    assert m_sm_bf16.nan_inf_count == 0
    assert m_sm_bf16.selfmod_telemetry is not None
    assert m_sm_bf16.selfmod_telemetry["alpha_p50"] < 1.0


def test_phase2_cli_e2e_resume_and_plot(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    run_mod = _load_script_module(repo_root / "scripts" / "run_experiment_a.py", "run_experiment_a")
    plot_mod = _load_script_module(
        repo_root / "scripts" / "plot_experiment_a.py", "plot_experiment_a"
    )

    out_dir = tmp_path / "exp_a_smoke"
    cli_args = [
        "--mode",
        "pilot",
        "--device",
        "cpu",
        "--train-steps",
        "2",
        "--batch-size",
        "4",
        "--selfmod-batch-size",
        "2",
        "--val-episodes",
        "1",
        "--test-episodes",
        "1",
        "--output-dir",
        str(out_dir),
    ]
    summary1 = run_mod.main(cli_args)
    assert len(summary1["test_arms"]) == 7

    ckpt_files = sorted((out_dir / "checkpoints").glob("*.pt"))
    assert len(ckpt_files) == 5
    mtimes_before = {p.name: p.stat().st_mtime_ns for p in ckpt_files}

    # Re-run to verify atomic resume skips already-saved checkpoints without rewriting.
    summary2 = run_mod.main(cli_args)
    assert summary2["test_arms"] == summary1["test_arms"]
    mtimes_after = {p.name: p.stat().st_mtime_ns for p in ckpt_files}
    assert mtimes_after == mtimes_before

    plot_dir = out_dir / "plots"
    plot_mod.main(["--input-dir", str(out_dir), "--out-dir", str(plot_dir)])
    for fname in (
        "fig1_long_horizon_retention.png",
        "fig2_plasticity_retention_frontier.png",
        "fig3_noise_and_speed_tradeoff.png",
        "fig4_selfmod_phase_diagram.png",
        "summary_table.md",
    ):
        fpath = plot_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty {fname}"


def test_cms_train_eval_parity_and_stage1_batched_equivalence() -> None:
    import torch

    ep = generate_episode("val", "within_chunk", 0)
    tokens = ep.chunks[0].tokens.unsqueeze(0)

    for cfg in (
        ArmConfig(arm="hope_cms", seed=0),
        ArmConfig(arm="hope_cms_equal", seed=0),
        ArmConfig(arm="hope_cms_single", seed=0),
        ArmConfig(arm="hope_selfmod", selfmod_init="high_alpha", seed=0),
    ):
        model = build_model(cfg)
        for blk in model.blocks:
            for cms_blk in blk.cms.blocks.values():
                assert cms_blk.grad_clip == 0.0
                # Inflate weights so unclipped delta norm >> 1.0.
                with torch.no_grad():
                    for p in cms_blk.parameters():
                        p.mul_(5.0)

        with torch.no_grad():
            model.train()
            out_train = model(tokens, attention_cache=None)
            model.eval()
            out_eval = model(tokens, attention_cache=None)
        assert torch.equal(out_train, out_eval), f"train/eval mismatch in {cfg.arm}"

    # Verify fast_state=None matches zero-delta init_fast_state() for Stage 1 batching.
    for cfg in (
        ArmConfig(arm="hope_cms", seed=0),
        ArmConfig(arm="hope_selfmod", selfmod_init="very_high_alpha", seed=0),
    ):
        model = build_model(cfg).eval()
        fs = model.init_fast_state()
        with torch.no_grad():
            out_none = model(tokens, fast_state=None, attention_cache=None)
            out_fs = model(tokens, fast_state=fs, attention_cache=None)
        assert torch.allclose(out_none, out_fs, atol=1e-6), f"fast_state mismatch in {cfg.arm}"
