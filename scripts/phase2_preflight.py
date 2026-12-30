"""Run from the installed neural-memory-bench environment.

    python phase2_preflight.py --device cpu
    python phase2_preflight.py --device cuda

Checks only. No training runs, optimizer sweeps, test split, files or downloads.
SelfMod uses a single lag-128 episode per row, four layers, width 128, seed 0.
LoRA checks use an untrained base. The cached BF16 case is diagnostic only.
"""

import argparse
from contextlib import nullcontext

import nested_learning
import torch
from nested_learning.training import compute_teach_signal
from torch.nn import functional as F

from nmb.data import collate_chunks, generate_episode
from nmb.models import ArmConfig, build_model, pop_selfmod_telemetry
from nmb.runner import evaluate_episode


def autocast(device, mixed, cache=False):
    if not mixed:
        return nullcontext()
    return torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=cache)


def trial(model, episodes, device, mixed):
    """Same-length rows. There is exactly one query chunk per episode."""
    state = model.init_fast_state()
    model.zero_grad(set_to_none=True)
    n = len(episodes[0].chunks)
    for i, rows in enumerate(zip(*(e.chunks for e in episodes), strict=True)):
        chunk = collate_chunks(rows)
        tokens = chunk["tokens"].to(device)
        with autocast(device, mixed):
            z = model(tokens, fast_state=state, attention_cache=None)
            loss = 0.1 * F.cross_entropy(z[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
            if i == n - 1:
                mask = chunk["query_mask"].to(device)
                loss = loss + F.cross_entropy(z[mask], chunk["target_values"].to(device)[mask])
        (loss / n).backward()
        if i < n - 1:
            with torch.no_grad(), autocast(device, mixed):
                signal = compute_teach_signal(model, z.detach(), tokens)
                model(tokens, fast_state=state, teach_signal=signal, finalize_updates=False)
                pop_selfmod_telemetry(model)

    # Exclude the unused query memory so it cannot dilute the state comparison.
    weights = torch.cat(
        [
            w.flatten(1)
            for layer in state.blocks
            for name, memory in vars(layer.selfmod_state).items()
            if name != "q"
            for w in vars(memory).values()
            if isinstance(w, torch.Tensor)
        ],
        dim=1,
    )
    grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return z.detach()[:, 1::4].float(), weights.float(), grad.float()


def batch_check(device, mixed, init, qk):
    cfg = ArmConfig(arm="hope_selfmod", selfmod_init=init, selfmod_qk_l2_norm=qk, seed=0)
    model = build_model(cfg).to(device).train()
    eps = [generate_episode("train", "long_horizon", i, lag=128) for i in range(3)]
    pair = trial(model, eps[:2], device, mixed)
    first = trial(model, eps[:1], device, mixed)
    second = trial(model, eps[1:2], device, mixed)
    changed = trial(model, [eps[0], eps[2]], device, mixed)
    print(f"SelfMod {init}, qk={qk}, BF16 autocast={mixed}")
    ok = True
    for k, label in enumerate(("query logits", "fast weights", "outer gradients")):
        ref = (first[k] + second[k]) / 2 if k == 2 else torch.cat([first[k], second[k]])
        delta = pair[k] - ref
        # Float64 avoids underflow when the default fast state has nearly vanished.
        rel = float(delta.double().norm() / ref.double().norm().clamp_min(1e-30))
        peak = float(delta.abs().max())
        msg = f"  {label}: max abs {peak:.4g}, relative L2 {rel:.4g}"
        if k < 2:
            diff = (pair[k][0] - changed[k][0]).abs().max().item()
            msg += f", same-row change when other row replaced {diff:.4g}"
            ok &= diff <= 1e-6
        print(msg)
        # Diagnostic thresholds for numerical drift. Inspect failures on your device.
        ok &= bool(torch.isfinite(delta).all()) and (rel < (0.05 if mixed else 1e-4) or peak < 1e-7)
    return ok


def lora_check(device, arm, mixed, cache):
    episode = generate_episode("val", "long_horizon", 0, lag=128)
    model = build_model(ArmConfig(arm=arm, seed=0)).to(device).eval()
    label = f"{arm}, BF16 autocast={mixed}, cached={cache}"
    try:
        with autocast(device, mixed, cache):
            metrics = evaluate_episode(model, episode, device=device)
    except RuntimeError as exc:
        if cache and "does not require grad" in str(exc):
            print(f"{label}: cached no-grad weights reproduced. Keep cache_enabled=False.")
            return True
        raise
    change = sum(float(m.lora_B.detach().square().sum()) for m in model.lora_modules)
    print(f"{label}: sum of squared B entries {change:.5g}, nonfinite flag {metrics.nan_inf_count}")
    return 0 < change < float("inf") and metrics.nan_inf_count == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--fp32-only", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    else:
        print(torch.cuda.get_device_name())
    print(f"Torch {torch.__version__}, device {device}, dependency {nested_learning.__file__}")
    bf16 = not args.fp32_only and (device.type == "cpu" or torch.cuda.is_bf16_supported())
    checks = []
    for mixed in [False, True] if bf16 else [False]:
        for init, qk in (("default", False), ("very_high_alpha", True)):
            checks.append(batch_check(device, mixed, init, qk))
        for arm in ("online_lora_r8", "online_lora_r32"):
            checks.append(lora_check(device, arm, mixed, False))
            if mixed:
                lora_check(device, arm, True, True)
    if not all(checks):
        raise SystemExit("Investigate the uncached paths or batch differences before scaling.")
    print("Independent-row and uncached update checks passed.")


if __name__ == "__main__":
    main()
