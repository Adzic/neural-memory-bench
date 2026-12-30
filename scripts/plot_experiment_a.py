"""Generate Figs 1-4 and summary_table.md from Experiment A test JSON outputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nmb.data import CHANCE_ACC


def _load_test_records(input_dir: Path) -> dict[str, list[dict[str, Any]]]:
    test_dir = input_dir / "test" if (input_dir / "test").is_dir() else input_dir
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(test_dir.glob("*_test.json")):
        with path.open("r", encoding="utf-8") as handle:
            rec = json.load(handle)
        grouped[str(rec["arm_key"])].append(rec)
    if not grouped:
        raise FileNotFoundError(f"No *_test.json files found in {test_dir}")
    return dict(grouped)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std(ddof=0))


def _plot_fig1_retention(grouped: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    lags = ["within_chunk", "lag_128", "lag_512", "lag_2048"]
    x_labels = ["<64", "128", "512", "2048"]
    x = np.arange(len(lags))

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for arm_key, recs in sorted(grouped.items()):
        means, stds = [], []
        nu_means = []
        for r in lags:
            m, s = _mean_std([float(rec["regimes"][r]["exact_match_acc"]) for rec in recs])
            means.append(m)
            stds.append(s)
            nm, _ = _mean_std([float(rec["no_update"][r]["exact_match_acc"]) for rec in recs])
            nu_means.append(nm)
        line = ax.errorbar(x, means, yerr=stds, marker="o", linewidth=2.0, capsize=3, label=arm_key)
        if arm_key != "frozen":
            ax.plot(x, nu_means, linestyle="--", alpha=0.35, color=line[0].get_color())

    ax.axhline(CHANCE_ACC, color="black", linestyle=":", linewidth=1.2, label="Chance (1/64)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Lag (tokens)")
    ax.set_ylabel("Pre-Update Exact-Match Accuracy")
    ax.set_title("Fig 1: Long-Horizon Recall vs. Lag (dashed = zero-update control)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_fig2_overwrite(grouped: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for arm_key, recs in sorted(grouped.items()):
        ov_vals = [
            float(rec["regimes"]["selective_overwrite"]["overwrite_acc"] or 0.0) for rec in recs
        ]
        g2_vals = [
            float(rec["regimes"]["selective_overwrite"]["group2_post_acc"] or 0.0) for rec in recs
        ]
        fgt_vals = [
            float(rec["regimes"]["selective_overwrite"]["forgetting_delta"] or 0.0) for rec in recs
        ]
        ov_m, ov_s = _mean_std(ov_vals)
        g2_m, g2_s = _mean_std(g2_vals)
        fgt_m, _ = _mean_std(fgt_vals)
        ax.errorbar(ov_m, g2_m, xerr=ov_s, yerr=g2_s, marker="o", markersize=8, capsize=3)
        ax.annotate(f"{arm_key}\n(d={fgt_m:+.2f})", (ov_m, g2_m), fontsize=7, xytext=(5, 5),
                    textcoords="offset points")

    ax.axhline(CHANCE_ACC, color="black", linestyle=":", linewidth=1.0)
    ax.axvline(CHANCE_ACC, color="black", linestyle=":", linewidth=1.0)
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("Group 1 Overwrite Accuracy (new value)")
    ax.set_ylabel("Group 2 Post-Overwrite Retention (old value)")
    ax.set_title("Fig 2: Regime B Plasticity-Retention Frontier")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_fig3_noise_speed(grouped: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    arms = sorted(grouped.keys())
    x = np.arange(len(arms))
    width = 0.38

    unr_means, mask_means, mask_mask = [], [], []
    speeds, l512_accs = [], []
    for arm_key in arms:
        recs = grouped[arm_key]
        um, _ = _mean_std(
            [float(rec["noise_variants"]["unrestricted"]["exact_match_acc"]) for rec in recs]
        )
        unr_means.append(um)
        has_masked = "value_only" in recs[0]["noise_variants"]
        mask_mask.append(has_masked)
        if has_masked:
            mm, _ = _mean_std(
                [float(rec["noise_variants"]["value_only"]["exact_match_acc"]) for rec in recs]
            )
            mask_means.append(mm)
        else:
            mask_means.append(0.0)
        sp, _ = _mean_std(
            [float(rec["regimes"]["lag_512"]["wall_clock_ms_per_1k_tokens"]) for rec in recs]
        )
        la, _ = _mean_std([float(rec["regimes"]["lag_512"]["exact_match_acc"]) for rec in recs])
        speeds.append(sp)
        l512_accs.append(la)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ax1.bar(x - width / 2, unr_means, width=width, label="Unrestricted")
    ax1.bar(
        x + width / 2,
        mask_means,
        width=width,
        label="value_only=True (LoRA/CMS)",
        alpha=0.85,
    )
    ax1.axhline(CHANCE_ACC, color="black", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, rotation=35, ha="right", fontsize=7.5)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Noise-Burst Exact-Match Accuracy")
    ax1.set_title("Fig 3a: Regime C Noise Robustness")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    for arm_key, sp, la in zip(arms, speeds, l512_accs, strict=True):
        ax2.scatter(sp, la, s=60)
        ax2.annotate(arm_key, (sp, la), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax2.axhline(CHANCE_ACC, color="black", linestyle=":", linewidth=1.0)
    ax2.set_xscale("log")
    ax2.set_xlabel("Wall-Clock ms / 1k tokens (log scale)")
    ax2.set_ylabel("lag=512 Exact-Match Accuracy")
    ax2.set_title("Fig 3b: Speed vs. Long-Horizon Recall")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_fig4_selfmod_phase(grouped: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    sm_arms = [k for k in sorted(grouped.keys()) if k.startswith("hope_selfmod")]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    if not sm_arms:
        ax.text(0.5, 0.5, "No hope_selfmod records found", ha="center", va="center")
        ax.axis("off")
    else:
        for arm_key in sm_arms:
            recs = grouped[arm_key]
            a_vals, r_vals, lt0_vals, gt1_vals = [], [], [], []
            for rec in recs:
                sm = rec["regimes"]["lag_512"].get("selfmod_telemetry") or {}
                a_vals.append(float(sm.get("alpha_p50", 0.0)))
                r_vals.append(float(rec["regimes"]["lag_512"]["fast_weight_norm_ratio_final"]))
                lt0_vals.append(float(sm.get("frac_lambda_lt_0", 0.0)))
                gt1_vals.append(float(sm.get("frac_abs_lambda_gt_1", 0.0)))
            a_m, _ = _mean_std(a_vals)
            r_m, _ = _mean_std(r_vals)
            lt0_m, _ = _mean_std(lt0_vals)
            gt1_m, _ = _mean_std(gt1_vals)
            ax.scatter(a_m, r_m, s=90)
            label = f"{arm_key}\n(l<0:{lt0_m:.2f}, |l|>1:{gt1_m:.2f})"
            ax.annotate(label, (a_m, r_m), fontsize=7, xytext=(5, 4), textcoords="offset points")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0, label="||W||/||W0|| = 1")
        ax.set_xlabel("Median Decay Gate alpha (p50)")
        ax.set_ylabel("Final Fast-Weight Norm Ratio ||W_t|| / ||W_0|| (lag=512)")
        ax.set_title("Fig 4: SelfMod Stability Phase Diagram")
        ax.set_yscale("symlog", linthresh=1e-2)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_summary_markdown(grouped: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    lines = [
        "# Experiment A Summary Table",
        "",
        "| Arm | Seeds | Active | Plastic | WC | Lag128 | Lag512 | Lag2048 | "
        "NoUpd512 | OvAcc | FgtD | Noise(U) | Noise(VO) | ||W||/||W0|| | ms/1k | a_p50 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_key, recs in sorted(grouped.items()):
        r0 = recs[0]
        wc, _ = _mean_std([float(r["regimes"]["within_chunk"]["exact_match_acc"]) for r in recs])
        l128, _ = _mean_std([float(r["regimes"]["lag_128"]["exact_match_acc"]) for r in recs])
        l512, _ = _mean_std([float(r["regimes"]["lag_512"]["exact_match_acc"]) for r in recs])
        l2048, _ = _mean_std([float(r["regimes"]["lag_2048"]["exact_match_acc"]) for r in recs])
        nu512, _ = _mean_std([float(r["no_update"]["lag_512"]["exact_match_acc"]) for r in recs])
        ov, _ = _mean_std(
            [float(r["regimes"]["selective_overwrite"]["overwrite_acc"] or 0.0) for r in recs]
        )
        fg, _ = _mean_std(
            [float(r["regimes"]["selective_overwrite"]["forgetting_delta"] or 0.0) for r in recs]
        )
        nu_m, _ = _mean_std(
            [float(r["noise_variants"]["unrestricted"]["exact_match_acc"]) for r in recs]
        )
        if "value_only" in r0["noise_variants"]:
            nv_m, _ = _mean_std(
                [float(r["noise_variants"]["value_only"]["exact_match_acc"]) for r in recs]
            )
            nv_str = f"{nv_m:.3f}"
        else:
            nv_str = "-"
        wn, _ = _mean_std(
            [float(r["regimes"]["lag_512"]["fast_weight_norm_ratio_final"]) for r in recs]
        )
        sp, _ = _mean_std(
            [float(r["regimes"]["lag_512"]["wall_clock_ms_per_1k_tokens"]) for r in recs]
        )
        sm0 = r0["regimes"]["lag_512"].get("selfmod_telemetry")
        a_str = f"{sm0['alpha_p50']:.3f}" if sm0 else "-"
        lines.append(
            f"| {arm_key} | {len(recs)} | {r0['active_params']:,} | {r0['plastic_params']:,} | "
            f"{wc:.3f} | {l128:.3f} | {l512:.3f} | {l2048:.3f} | {nu512:.3f} | "
            f"{ov:.3f} | {fg:+.3f} | {nu_m:.3f} | {nv_str} | {wn:.4f} | {sp:.1f} | {a_str} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    out_dir = args.out_dir if args.out_dir is not None else args.input_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped = _load_test_records(args.input_dir)

    _plot_fig1_retention(grouped, out_dir / "fig1_long_horizon_retention.png")
    _plot_fig2_overwrite(grouped, out_dir / "fig2_plasticity_retention_frontier.png")
    _plot_fig3_noise_speed(grouped, out_dir / "fig3_noise_and_speed_tradeoff.png")
    _plot_fig4_selfmod_phase(grouped, out_dir / "fig4_selfmod_phase_diagram.png")
    _write_summary_markdown(grouped, out_dir / "summary_table.md")
    print(f"[plot] wrote Figs 1-4 and summary_table.md to {out_dir}")


if __name__ == "__main__":
    main()
