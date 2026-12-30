"""Phase 0 CPU verification tests: data disjointness, pre-update contract, and Arm 1 gate."""

from __future__ import annotations

import torch

from nmb.data import (
    CHANCE_ACC,
    CHANCE_CE,
    CHUNK_SIZE,
    RECORD_LEN,
    RECORDS_PER_CHUNK,
    VOCAB,
    generate_episode,
)
from nmb.models import ArmConfig, build_model, count_active_params
from nmb.runner import evaluate_suite, train_frozen_model


def test_disjoint_pools_and_keys() -> None:
    special = VOCAB.special_ids
    train_k = set(VOCAB.train_key_ids.tolist())
    eval_k = set(VOCAB.eval_key_ids.tolist())
    vals = set(VOCAB.val_ids.tolist())
    noise = set(VOCAB.noise_ids.tolist())
    distractors = set(VOCAB.distractor_key_ids.tolist())

    pools = [special, train_k, eval_k, vals, noise, distractors]
    for i in range(len(pools)):
        for j in range(i + 1, len(pools)):
            assert pools[i].isdisjoint(pools[j]), f"Token pools {i} and {j} overlap!"
    assert sum(len(p) for p in pools) == VOCAB.vocab_size

    seen_train_keys: set[int] = set()
    seen_eval_keys: set[int] = set()

    for split in ("train", "val", "test"):
        for ep_id in range(20):
            episodes = [
                generate_episode(split, "within_chunk", ep_id),
                generate_episode(split, "long_horizon", ep_id, lag=128),
                generate_episode(split, "long_horizon", ep_id, lag=512),
                generate_episode(split, "long_horizon", ep_id, lag=2048),
                generate_episode(split, "selective_overwrite", ep_id),
                generate_episode(split, "noise_burst", ep_id, noise_chunks=4),
            ]
            for ep in episodes:
                for chunk in ep.chunks:
                    toks = chunk.tokens.tolist()
                    if chunk.phase == "noise":
                        assert set(toks).issubset(noise)
                        assert not bool(chunk.query_mask.any())
                        continue
                    # Validate strict [KEY, ARROW, VAL, SEP] syntax everywhere else.
                    assert toks[1::RECORD_LEN] == [VOCAB.arrow_id] * RECORDS_PER_CHUNK
                    assert toks[3::RECORD_LEN] == [VOCAB.sep_id] * RECORDS_PER_CHUNK
                    assert set(toks[2::RECORD_LEN]).issubset(vals)
                    for k in toks[0::RECORD_LEN]:
                        if k in distractors:
                            continue
                        if split == "train":
                            assert k in train_k
                            seen_train_keys.add(k)
                        else:
                            assert k in eval_k
                            seen_eval_keys.add(k)

    assert seen_train_keys.isdisjoint(seen_eval_keys)
    assert len(seen_train_keys) > 0 and len(seen_eval_keys) > 0


def test_regime_structure_and_overwrite_semantics() -> None:
    # Within-chunk
    ep_wc = generate_episode("val", "within_chunk", 0)
    assert len(ep_wc.chunks) == 1
    c = ep_wc.chunks[0]
    assert c.tokens.shape == (CHUNK_SIZE,)
    assert int(c.query_mask.sum().item()) == 8
    q_lags = c.lags[c.query_mask]
    assert bool((q_lags >= 4).all() and (q_lags < CHUNK_SIZE).all())

    # Long-horizon
    for lag in (128, 512, 2048):
        ep = generate_episode("test", "long_horizon", 1, lag=lag)
        assert len(ep.chunks) == (lag // CHUNK_SIZE) + 1
        q_chunk = ep.chunks[-1]
        assert q_chunk.phase == "query"
        assert int(q_chunk.query_mask.sum().item()) == RECORDS_PER_CHUNK
        q_keys = q_chunk.tokens[0::RECORD_LEN].tolist()
        assert len(set(q_keys)) == RECORDS_PER_CHUNK
        assert bool((q_chunk.nominal_lags[q_chunk.query_mask] == lag).all())
        assert bool((q_chunk.lags[q_chunk.query_mask] >= lag - 60).all())

    # Selective overwrite
    ep_ov = generate_episode("test", "selective_overwrite", 2)
    assert [ch.phase for ch in ep_ov.chunks] == [
        "write",
        "filler",
        "query_pre",
        "overwrite",
        "filler",
        "query_post",
    ]
    pre_chunk = ep_ov.chunks[2]
    post_chunk = ep_ov.chunks[5]
    pre_map = {
        int(pre_chunk.tokens[pos - 1].item()): int(pre_chunk.target_values[pos].item())
        for pos in torch.where(pre_chunk.query_mask)[0].tolist()
    }
    post_map = {
        int(post_chunk.tokens[pos - 1].item()): int(post_chunk.target_values[pos].item())
        for pos in torch.where(post_chunk.query_mask)[0].tolist()
    }
    g1_keys = set(ep_ov.meta["group1_keys"])
    g2_keys = set(ep_ov.meta["group2_keys"])
    assert g1_keys.isdisjoint(g2_keys)
    assert len(g1_keys) == 8 and len(g2_keys) == 8
    for k in g1_keys:
        assert post_map[k] != pre_map[k]
    for k in g2_keys:
        assert post_map[k] == pre_map[k]

    # Noise burst
    ep_nb = generate_episode("test", "noise_burst", 3, noise_chunks=4)
    assert [ch.phase for ch in ep_nb.chunks] == [
        "write",
        "noise",
        "noise",
        "noise",
        "noise",
        "query",
    ]
    noise_set = set(VOCAB.noise_ids.tolist())
    for ch in ep_nb.chunks[1:5]:
        assert set(ch.tokens.tolist()).issubset(noise_set)


def test_strict_pre_update_scoring_invariance() -> None:
    model = build_model(ArmConfig(arm="frozen", seed=0))
    model.eval()
    ep = generate_episode("test", "long_horizon", 7, lag=128)
    q_chunk = ep.chunks[-1]
    q_pos = torch.where(q_chunk.query_mask)[0].tolist()

    with torch.no_grad():
        logits_orig = model(q_chunk.tokens.unsqueeze(0), attention_cache=None)
        for idx in (0, 5, 10, len(q_pos) - 1):
            pos = q_pos[idx]
            mutated = q_chunk.tokens.clone()
            # Mutate the target VAL at pos+1 and all subsequent tokens in the chunk.
            old_val = int(mutated[pos + 1].item())
            new_val = VOCAB.val_start + ((old_val - VOCAB.val_start + 1) % VOCAB.num_values)
            mutated[pos + 1] = new_val
            if pos + 2 < CHUNK_SIZE:
                mutated[pos + 2 :] = VOCAB.noise_start
            logits_mut = model(mutated.unsqueeze(0), attention_cache=None)
            assert torch.equal(logits_orig[0, pos], logits_mut[0, pos]), (
                f"Future token mutation leaked into pre-update logits at pos={pos}"
            )


def test_zero_kv_cache_cross_chunk_isolation() -> None:
    model = build_model(ArmConfig(arm="frozen", seed=0))
    model.eval()
    ep_a = generate_episode("test", "long_horizon", 10, lag=128)
    ep_b = generate_episode("test", "long_horizon", 11, lag=128)
    assert not torch.equal(ep_a.chunks[0].tokens, ep_b.chunks[0].tokens)

    shared_query = ep_a.chunks[-1]
    with torch.no_grad():
        # Run ep_a prefix then query, vs ep_b prefix then identical query, with no cache carry.
        _ = model(ep_a.chunks[0].tokens.unsqueeze(0), attention_cache=None)
        _ = model(ep_a.chunks[1].tokens.unsqueeze(0), attention_cache=None)
        logits_a = model(shared_query.tokens.unsqueeze(0), attention_cache=None)

        _ = model(ep_b.chunks[0].tokens.unsqueeze(0), attention_cache=None)
        _ = model(ep_b.chunks[1].tokens.unsqueeze(0), attention_cache=None)
        logits_b = model(shared_query.tokens.unsqueeze(0), attention_cache=None)

    assert torch.equal(logits_a, logits_b)


def test_frozen_param_count_and_weight_tying() -> None:
    model = build_model(ArmConfig(arm="frozen", seed=0))
    n_params = count_active_params(model)
    print(f"\n[frozen] active params: {n_params:,}")
    assert 1_500_000 <= n_params <= 2_500_000
    assert model.lm_head.weight.data_ptr() == model.embed.weight.data_ptr()


def test_frozen_cpu_within_chunk_vs_cross_chunk_gate() -> None:
    model = build_model(ArmConfig(arm="frozen", seed=0))
    train_summary = train_frozen_model(
        model,
        steps=900,
        batch_size=32,
        lr=5e-4,
        weight_decay=0.05,
        warmup_steps=40,
        seed=0,
        device="cpu",
        log_every=150,
    )
    print(
        f"\n[frozen train] steps={train_summary['steps']} "
        f"elapsed={train_summary['elapsed_sec']:.1f}s "
        f"final_loss={train_summary['final_loss']:.4f} "
        f"final_train_acc={train_summary['final_train_acc']:.4f}"
    )

    with torch.no_grad():
        tr_norm = float(model.embed.weight[VOCAB.train_key_ids].norm(dim=-1).mean().item())
        ev_norm = float(model.embed.weight[VOCAB.eval_key_ids].norm(dim=-1).mean().item())
    print(f"[frozen key norms] train={tr_norm:.4f} eval={ev_norm:.4f}")
    assert abs(tr_norm - 1.0) < 1e-4
    assert abs(ev_norm - 1.0) < 1e-4

    tr_wc_eps = [generate_episode("train", "within_chunk", i) for i in range(64)]
    tr_wc_metrics = evaluate_suite(model, tr_wc_eps, device="cpu")
    print(
        f"[frozen train within_chunk (lag<64)] acc={tr_wc_metrics.exact_match_acc:.4f} "
        f"ce={tr_wc_metrics.ce:.4f} ms/1k={tr_wc_metrics.wall_clock_ms_per_1k_tokens:.2f}"
    )
    assert tr_wc_metrics.nan_inf_count == 0
    assert tr_wc_metrics.exact_match_acc >= 0.99

    wc_eps = [generate_episode("test", "within_chunk", i) for i in range(64)]
    wc_metrics = evaluate_suite(model, wc_eps, device="cpu")
    print(
        f"[frozen eval within_chunk (lag<64)] acc={wc_metrics.exact_match_acc:.4f} "
        f"ce={wc_metrics.ce:.4f} ms/1k={wc_metrics.wall_clock_ms_per_1k_tokens:.2f}"
    )
    assert wc_metrics.nan_inf_count == 0
    assert wc_metrics.exact_match_acc >= 0.95

    for lag in (128, 512, 2048):
        eps = [generate_episode("test", "long_horizon", i, lag=lag) for i in range(32)]
        metrics = evaluate_suite(model, eps, device="cpu")
        print(
            f"[frozen eval long_horizon (lag={lag})] acc={metrics.exact_match_acc:.4f} "
            f"(chance={CHANCE_ACC:.4f}) ce={metrics.ce:.4f} (chance_ce={CHANCE_CE:.4f})"
        )
        assert metrics.nan_inf_count == 0
        assert metrics.exact_match_acc <= 0.05
