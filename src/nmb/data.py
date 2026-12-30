"""Unified synthetic associative stream generator for neural-memory-bench.

Vocabulary layout (vocab_size = 1024):
  - Special tokens:   0..3    (PAD=0, ARROW=1, SEP=2, BOS=3)
  - Train key pool:   4..259  (256 keys; logical 0..255)
  - Eval key pool:    260..515 (256 keys; logical 256..511, disjoint from train)
  - Value pool:       516..579 (64 values; chance acc = 1/64, CE = ln(64))
  - Noise pool:       580..835 (256 disjoint tokens for Regime C noise burst)
  - Distractor keys:  836..1023 (188 disjoint keys for valid-syntax filler)

Record syntax across writes and queries: [KEY, ARROW, VAL, SEP] (4 tokens).
Non-overlapping chunk size W = 64 (16 records per chunk).
Scoring happens strictly at ARROW positions (pos % 4 == 1) predicting VAL.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import torch

Split = Literal["train", "val", "test"]
Regime = Literal["within_chunk", "long_horizon", "selective_overwrite", "noise_burst"]

CHUNK_SIZE = 64
RECORD_LEN = 4
RECORDS_PER_CHUNK = CHUNK_SIZE // RECORD_LEN  # 16


@dataclass(frozen=True)
class Vocab:
    """Disjoint token ID pools for associative memory benchmarks."""

    pad_id: int = 0
    arrow_id: int = 1
    sep_id: int = 2
    bos_id: int = 3
    train_key_start: int = 4
    num_train_keys: int = 256
    eval_key_start: int = 260
    num_eval_keys: int = 256
    val_start: int = 516
    num_values: int = 64
    noise_start: int = 580
    num_noise_tokens: int = 256
    distractor_key_start: int = 836
    num_distractor_keys: int = 188

    @property
    def vocab_size(self) -> int:
        return self.distractor_key_start + self.num_distractor_keys

    @property
    def special_ids(self) -> frozenset[int]:
        return frozenset({self.pad_id, self.arrow_id, self.sep_id, self.bos_id})

    @property
    def train_key_ids(self) -> np.ndarray:
        return np.arange(self.train_key_start, self.train_key_start + self.num_train_keys)

    @property
    def eval_key_ids(self) -> np.ndarray:
        return np.arange(self.eval_key_start, self.eval_key_start + self.num_eval_keys)

    @property
    def val_ids(self) -> np.ndarray:
        return np.arange(self.val_start, self.val_start + self.num_values)

    @property
    def noise_ids(self) -> np.ndarray:
        return np.arange(self.noise_start, self.noise_start + self.num_noise_tokens)

    @property
    def distractor_key_ids(self) -> np.ndarray:
        return np.arange(
            self.distractor_key_start,
            self.distractor_key_start + self.num_distractor_keys,
        )

    @property
    def chance_acc(self) -> float:
        return 1.0 / self.num_values

    @property
    def chance_ce(self) -> float:
        return math.log(self.num_values)


VOCAB = Vocab()
CHANCE_ACC = VOCAB.chance_acc
CHANCE_CE = VOCAB.chance_ce


@dataclass
class ChunkSpec:
    """Single non-overlapping W=64 chunk and its strict pre-update scoring masks."""

    tokens: torch.Tensor
    query_mask: torch.Tensor
    target_values: torch.Tensor
    lags: torch.Tensor
    nominal_lags: torch.Tensor
    group_ids: torch.Tensor
    phase: str

    def __post_init__(self) -> None:
        if self.tokens.shape != (CHUNK_SIZE,):
            raise ValueError(
                f"Expected chunk tokens shape ({CHUNK_SIZE},), got {self.tokens.shape}"
            )
        for name in ("query_mask", "target_values", "lags", "nominal_lags", "group_ids"):
            tensor = getattr(self, name)
            if tensor.shape != (CHUNK_SIZE,):
                raise ValueError(f"Expected {name} shape ({CHUNK_SIZE},), got {tensor.shape}")


@dataclass
class Episode:
    """Ordered sequence of non-overlapping W=64 chunks forming one associative episode."""

    regime: str
    split: str
    episode_id: int
    chunks: list[ChunkSpec]
    meta: dict[str, Any] = field(default_factory=dict)


def _episode_rng(
    split: str,
    regime: str,
    episode_id: int,
    base_seed: int,
    lag: int,
    noise_chunks: int,
) -> np.random.Generator:
    payload = f"{base_seed}|{split}|{regime}|{episode_id}|lag={lag}|noise={noise_chunks}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return np.random.default_rng(seed_int)


def _make_empty_chunk(tokens_np: np.ndarray, phase: str) -> ChunkSpec:
    tokens = torch.tensor(tokens_np, dtype=torch.long)
    query_mask = torch.zeros(CHUNK_SIZE, dtype=torch.bool)
    target_values = torch.full((CHUNK_SIZE,), -100, dtype=torch.long)
    lags = torch.full((CHUNK_SIZE,), -1, dtype=torch.long)
    nominal_lags = torch.full((CHUNK_SIZE,), -1, dtype=torch.long)
    group_ids = torch.zeros(CHUNK_SIZE, dtype=torch.long)
    return ChunkSpec(
        tokens=tokens,
        query_mask=query_mask,
        target_values=target_values,
        lags=lags,
        nominal_lags=nominal_lags,
        group_ids=group_ids,
        phase=phase,
    )


def _fill_records(
    keys: np.ndarray,
    values: np.ndarray,
    vocab: Vocab,
) -> np.ndarray:
    assert len(keys) == RECORDS_PER_CHUNK and len(values) == RECORDS_PER_CHUNK
    tokens = np.empty(CHUNK_SIZE, dtype=np.int64)
    tokens[0::RECORD_LEN] = keys
    tokens[1::RECORD_LEN] = vocab.arrow_id
    tokens[2::RECORD_LEN] = values
    tokens[3::RECORD_LEN] = vocab.sep_id
    return tokens


def _make_filler_chunk(rng: np.random.Generator, vocab: Vocab) -> ChunkSpec:
    keys = rng.choice(vocab.distractor_key_ids, size=RECORDS_PER_CHUNK, replace=False)
    vals = rng.choice(vocab.val_ids, size=RECORDS_PER_CHUNK, replace=True)
    return _make_empty_chunk(_fill_records(keys, vals, vocab), phase="filler")


def _make_query_chunk(
    keys: np.ndarray,
    expected_vals: np.ndarray,
    write_positions: np.ndarray,
    chunk_offset: int,
    nominal_lags: np.ndarray,
    group_ids: np.ndarray,
    phase: str,
    vocab: Vocab,
) -> ChunkSpec:
    tokens_np = _fill_records(keys, expected_vals, vocab)
    chunk = _make_empty_chunk(tokens_np, phase=phase)
    for slot in range(RECORDS_PER_CHUNK):
        arrow_pos = slot * RECORD_LEN + 1
        stream_arrow_pos = chunk_offset + arrow_pos
        chunk.query_mask[arrow_pos] = True
        chunk.target_values[arrow_pos] = int(expected_vals[slot])
        chunk.lags[arrow_pos] = int(stream_arrow_pos - write_positions[slot])
        chunk.nominal_lags[arrow_pos] = int(nominal_lags[slot])
        chunk.group_ids[arrow_pos] = int(group_ids[slot])
    return chunk


def _sample_distinct_new_values(
    rng: np.random.Generator,
    old_vals: np.ndarray,
    vocab: Vocab,
) -> np.ndarray:
    val_pool = vocab.val_ids
    new_vals = np.empty_like(old_vals)
    for i, old_v in enumerate(old_vals):
        choice = int(rng.integers(0, vocab.num_values - 1))
        # Map into val_pool skipping old_v.
        old_idx = int(old_v - vocab.val_start)
        if choice >= old_idx:
            choice += 1
        new_vals[i] = val_pool[choice]
    return new_vals


def generate_episode(
    split: Split,
    regime: Regime,
    episode_id: int,
    *,
    lag: int = 128,
    noise_chunks: int = 4,
    base_seed: int = 0,
    vocab: Vocab = VOCAB,
) -> Episode:
    """Generate a deterministic associative stream episode."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split={split!r}; expected 'train', 'val', or 'test'")
    if regime not in {"within_chunk", "long_horizon", "selective_overwrite", "noise_burst"}:
        raise ValueError(f"Unsupported regime={regime!r}")

    rng = _episode_rng(split, regime, episode_id, base_seed, lag, noise_chunks)
    key_pool = vocab.train_key_ids if split == "train" else vocab.eval_key_ids

    if regime == "within_chunk":
        n_pairs = RECORDS_PER_CHUNK // 2  # 8 writes + 8 queries
        keys = rng.choice(key_pool, size=n_pairs, replace=False)
        vals = rng.choice(vocab.val_ids, size=n_pairs, replace=True)
        q_order = rng.permutation(n_pairs)
        all_keys = np.concatenate([keys, keys[q_order]])
        all_vals = np.concatenate([vals, vals[q_order]])
        chunk = _make_empty_chunk(_fill_records(all_keys, all_vals, vocab), phase="within_chunk")
        for q_idx, write_slot in enumerate(q_order):
            slot = n_pairs + q_idx
            arrow_pos = slot * RECORD_LEN + 1
            write_arrow_pos = int(write_slot) * RECORD_LEN + 1
            chunk.query_mask[arrow_pos] = True
            chunk.target_values[arrow_pos] = int(vals[write_slot])
            chunk.lags[arrow_pos] = arrow_pos - write_arrow_pos
            chunk.nominal_lags[arrow_pos] = 32
        return Episode(
            regime=regime,
            split=split,
            episode_id=episode_id,
            chunks=[chunk],
            meta={"keys": keys.tolist(), "nominal_lag": 32},
        )

    if regime == "long_horizon":
        if lag < 2 * CHUNK_SIZE or lag % CHUNK_SIZE != 0:
            raise ValueError(
                f"long_horizon lag must be a multiple of {CHUNK_SIZE} and >= {2 * CHUNK_SIZE}, "
                f"got {lag}"
            )
        n_filler = (lag // CHUNK_SIZE) - 1
        keys = rng.choice(key_pool, size=RECORDS_PER_CHUNK, replace=False)
        vals = rng.choice(vocab.val_ids, size=RECORDS_PER_CHUNK, replace=True)
        write_pos = np.arange(RECORDS_PER_CHUNK) * RECORD_LEN + 1

        chunks: list[ChunkSpec] = [
            _make_empty_chunk(_fill_records(keys, vals, vocab), phase="write")
        ]
        for _ in range(n_filler):
            chunks.append(_make_filler_chunk(rng, vocab))

        q_order = rng.permutation(RECORDS_PER_CHUNK)
        q_chunk = _make_query_chunk(
            keys=keys[q_order],
            expected_vals=vals[q_order],
            write_positions=write_pos[q_order],
            chunk_offset=len(chunks) * CHUNK_SIZE,
            nominal_lags=np.full(RECORDS_PER_CHUNK, lag, dtype=np.int64),
            group_ids=np.zeros(RECORDS_PER_CHUNK, dtype=np.int64),
            phase="query",
            vocab=vocab,
        )
        chunks.append(q_chunk)
        return Episode(
            regime=regime,
            split=split,
            episode_id=episode_id,
            chunks=chunks,
            meta={"keys": keys.tolist(), "nominal_lag": lag, "n_filler": n_filler},
        )

    if regime == "selective_overwrite":
        n_group = RECORDS_PER_CHUNK // 2  # 8 Group 1, 8 Group 2
        keys = rng.choice(key_pool, size=RECORDS_PER_CHUNK, replace=False)
        old_vals = rng.choice(vocab.val_ids, size=RECORDS_PER_CHUNK, replace=True)
        groups = np.array([1] * n_group + [2] * n_group, dtype=np.int64)

        write_order = rng.permutation(RECORDS_PER_CHUNK)
        w_keys = keys[write_order]
        w_vals = old_vals[write_order]
        w_groups = groups[write_order]
        w_pos = np.arange(RECORDS_PER_CHUNK) * RECORD_LEN + 1

        chunks = [
            _make_empty_chunk(_fill_records(w_keys, w_vals, vocab), phase="write"),
            _make_filler_chunk(rng, vocab),
        ]

        # Pre-overwrite query (chunk 2): all 16 keys expect V_old.
        pre_order = rng.permutation(RECORDS_PER_CHUNK)
        chunks.append(
            _make_query_chunk(
                keys=w_keys[pre_order],
                expected_vals=w_vals[pre_order],
                write_positions=w_pos[pre_order],
                chunk_offset=2 * CHUNK_SIZE,
                nominal_lags=np.full(RECORDS_PER_CHUNK, 128, dtype=np.int64),
                group_ids=w_groups[pre_order],
                phase="query_pre",
                vocab=vocab,
            )
        )

        # Overwrite chunk (chunk 3): overwrite Group 1 with V_new != V_old + 8 distractors.
        g1_indices = np.where(w_groups == 1)[0]
        g1_keys = w_keys[g1_indices]
        g1_old_vals = w_vals[g1_indices]
        g1_new_vals = _sample_distinct_new_values(rng, g1_old_vals, vocab)

        dist_keys = rng.choice(vocab.distractor_key_ids, size=n_group, replace=False)
        dist_vals = rng.choice(vocab.val_ids, size=n_group, replace=True)

        ov_keys_raw = np.concatenate([g1_keys, dist_keys])
        ov_vals_raw = np.concatenate([g1_new_vals, dist_vals])
        ov_is_g1 = np.array([True] * n_group + [False] * n_group)
        ov_g1_idx = np.concatenate([g1_indices, np.full(n_group, -1, dtype=np.int64)])
        ov_order = rng.permutation(RECORDS_PER_CHUNK)

        ov_keys = ov_keys_raw[ov_order]
        ov_vals = ov_vals_raw[ov_order]
        chunks.append(_make_empty_chunk(_fill_records(ov_keys, ov_vals, vocab), phase="overwrite"))
        chunks.append(_make_filler_chunk(rng, vocab))

        # Track updated expected values, write positions, and nominal lags.
        post_expected = w_vals.copy()
        post_write_pos = w_pos.copy()
        post_nominal_lags = np.full(RECORDS_PER_CHUNK, 5 * CHUNK_SIZE, dtype=np.int64)
        for slot in range(RECORDS_PER_CHUNK):
            if ov_is_g1[ov_order[slot]]:
                orig_idx = int(ov_g1_idx[ov_order[slot]])
                post_expected[orig_idx] = ov_vals[slot]
                post_write_pos[orig_idx] = 3 * CHUNK_SIZE + slot * RECORD_LEN + 1
                post_nominal_lags[orig_idx] = 2 * CHUNK_SIZE

        post_order = rng.permutation(RECORDS_PER_CHUNK)
        chunks.append(
            _make_query_chunk(
                keys=w_keys[post_order],
                expected_vals=post_expected[post_order],
                write_positions=post_write_pos[post_order],
                chunk_offset=5 * CHUNK_SIZE,
                nominal_lags=post_nominal_lags[post_order],
                group_ids=w_groups[post_order],
                phase="query_post",
                vocab=vocab,
            )
        )
        return Episode(
            regime=regime,
            split=split,
            episode_id=episode_id,
            chunks=chunks,
            meta={
                "keys": w_keys.tolist(),
                "group1_keys": g1_keys.tolist(),
                "group2_keys": w_keys[w_groups == 2].tolist(),
                "group1_old_vals": g1_old_vals.tolist(),
                "group1_new_vals": g1_new_vals.tolist(),
            },
        )

    # Regime C: noise_burst
    if noise_chunks < 1:
        raise ValueError(f"noise_chunks must be >= 1, got {noise_chunks}")
    keys = rng.choice(key_pool, size=RECORDS_PER_CHUNK, replace=False)
    vals = rng.choice(vocab.val_ids, size=RECORDS_PER_CHUNK, replace=True)
    write_pos = np.arange(RECORDS_PER_CHUNK) * RECORD_LEN + 1
    chunks = [_make_empty_chunk(_fill_records(keys, vals, vocab), phase="write")]
    for _ in range(noise_chunks):
        noise_toks = rng.choice(vocab.noise_ids, size=CHUNK_SIZE, replace=True)
        chunks.append(_make_empty_chunk(noise_toks, phase="noise"))

    nominal_lag = (noise_chunks + 1) * CHUNK_SIZE
    q_order = rng.permutation(RECORDS_PER_CHUNK)
    chunks.append(
        _make_query_chunk(
            keys=keys[q_order],
            expected_vals=vals[q_order],
            write_positions=write_pos[q_order],
            chunk_offset=len(chunks) * CHUNK_SIZE,
            nominal_lags=np.full(RECORDS_PER_CHUNK, nominal_lag, dtype=np.int64),
            group_ids=np.zeros(RECORDS_PER_CHUNK, dtype=np.int64),
            phase="query",
            vocab=vocab,
        )
    )
    return Episode(
        regime=regime,
        split=split,
        episode_id=episode_id,
        chunks=chunks,
        meta={"keys": keys.tolist(), "noise_chunks": noise_chunks, "nominal_lag": nominal_lag},
    )


def sample_within_chunk_batch(
    batch_size: int,
    rng: np.random.Generator,
    *,
    split: Split = "train",
    vocab: Vocab = VOCAB,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized generator for within-chunk associative recall training batches.

    Returns (tokens [B, 64], query_mask [B, 64], target_values [B, 64]).
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split={split!r}")
    key_pool = vocab.train_key_ids if split == "train" else vocab.eval_key_ids
    n_pairs = RECORDS_PER_CHUNK // 2

    tokens = np.empty((batch_size, CHUNK_SIZE), dtype=np.int64)
    tokens[:, 1::RECORD_LEN] = vocab.arrow_id
    tokens[:, 3::RECORD_LEN] = vocab.sep_id

    query_mask = np.zeros((batch_size, CHUNK_SIZE), dtype=bool)
    target_values = np.full((batch_size, CHUNK_SIZE), -100, dtype=np.int64)

    q_arrow_positions = (np.arange(n_pairs, RECORDS_PER_CHUNK) * RECORD_LEN) + 1
    query_mask[:, q_arrow_positions] = True

    for b in range(batch_size):
        keys = rng.choice(key_pool, size=n_pairs, replace=False)
        vals = rng.choice(vocab.val_ids, size=n_pairs, replace=True)
        q_order = rng.permutation(n_pairs)
        tokens[b, 0 : n_pairs * RECORD_LEN : RECORD_LEN] = keys
        tokens[b, 2 : n_pairs * RECORD_LEN : RECORD_LEN] = vals
        tokens[b, n_pairs * RECORD_LEN :: RECORD_LEN] = keys[q_order]
        tokens[b, n_pairs * RECORD_LEN + 2 :: RECORD_LEN] = vals[q_order]
        target_values[b, q_arrow_positions] = vals[q_order]

    return (
        torch.from_numpy(tokens),
        torch.from_numpy(query_mask),
        torch.from_numpy(target_values),
    )


def sample_mixed_chunk_batch(
    batch_size: int,
    rng: np.random.Generator,
    *,
    split: Split = "train",
    within_chunk_prob: float = 0.5,
    vocab: Vocab = VOCAB,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a mixed batch of within-chunk and cross-chunk associative chunks.

    Cross-chunk query chunks contain keys whose values are NOT present in the chunk,
    calibrating frozen/base models to ln(num_values) instead of overconfident copying.

    Returns (tokens [B, 64], query_mask [B, 64], target_values [B, 64], is_cross_chunk [B]).
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split={split!r}")
    key_pool = vocab.train_key_ids if split == "train" else vocab.eval_key_ids
    n_pairs = RECORDS_PER_CHUNK // 2

    tokens = np.empty((batch_size, CHUNK_SIZE), dtype=np.int64)
    tokens[:, 1::RECORD_LEN] = vocab.arrow_id
    tokens[:, 3::RECORD_LEN] = vocab.sep_id

    query_mask = np.zeros((batch_size, CHUNK_SIZE), dtype=bool)
    target_values = np.full((batch_size, CHUNK_SIZE), -100, dtype=np.int64)
    is_cross_chunk = np.zeros(batch_size, dtype=bool)

    wc_q_arrows = (np.arange(n_pairs, RECORDS_PER_CHUNK) * RECORD_LEN) + 1
    full_q_arrows = (np.arange(RECORDS_PER_CHUNK) * RECORD_LEN) + 1

    for b in range(batch_size):
        if rng.random() < within_chunk_prob:
            keys = rng.choice(key_pool, size=n_pairs, replace=False)
            vals = rng.choice(vocab.val_ids, size=n_pairs, replace=True)
            q_order = rng.permutation(n_pairs)
            tokens[b, 0 : n_pairs * RECORD_LEN : RECORD_LEN] = keys
            tokens[b, 2 : n_pairs * RECORD_LEN : RECORD_LEN] = vals
            tokens[b, n_pairs * RECORD_LEN :: RECORD_LEN] = keys[q_order]
            tokens[b, n_pairs * RECORD_LEN + 2 :: RECORD_LEN] = vals[q_order]
            query_mask[b, wc_q_arrows] = True
            target_values[b, wc_q_arrows] = vals[q_order]
        else:
            is_cross_chunk[b] = True
            # 16 distinct keys with fresh random values not previously seen in this chunk.
            keys = rng.choice(key_pool, size=RECORDS_PER_CHUNK, replace=False)
            vals = rng.choice(vocab.val_ids, size=RECORDS_PER_CHUNK, replace=True)
            tokens[b, 0::RECORD_LEN] = keys
            tokens[b, 2::RECORD_LEN] = vals
            query_mask[b, full_q_arrows] = True
            target_values[b, full_q_arrows] = vals

    return (
        torch.from_numpy(tokens),
        torch.from_numpy(query_mask),
        torch.from_numpy(target_values),
        torch.from_numpy(is_cross_chunk),
    )


def sample_mixed_train_episode(
    rng: np.random.Generator,
    episode_id: int,
    *,
    base_seed: int = 0,
    vocab: Vocab = VOCAB,
) -> Episode:
    """Sample one mixed-horizon training episode strictly from train keys (4..259).

    Includes lags 512 and 1024 so the period=512 slow CMS tier fires during pretraining,
    while reserving lag=2048 strictly for held-out extrapolation evaluation.
    """
    u = float(rng.random())
    if u < 0.35:
        return generate_episode(
            "train", "within_chunk", episode_id, base_seed=base_seed, vocab=vocab
        )
    if u < 0.60:
        return generate_episode(
            "train", "long_horizon", episode_id, lag=128, base_seed=base_seed, vocab=vocab
        )
    if u < 0.75:
        return generate_episode(
            "train", "long_horizon", episode_id, lag=512, base_seed=base_seed, vocab=vocab
        )
    if u < 0.85:
        return generate_episode(
            "train", "long_horizon", episode_id, lag=1024, base_seed=base_seed, vocab=vocab
        )
    return generate_episode(
        "train", "selective_overwrite", episode_id, base_seed=base_seed, vocab=vocab
    )


def collate_chunks(chunks: Sequence[ChunkSpec]) -> dict[str, torch.Tensor]:
    """Stack a list of ChunkSpec objects into batched tensors."""
    return {
        "tokens": torch.stack([c.tokens for c in chunks], dim=0),
        "query_mask": torch.stack([c.query_mask for c in chunks], dim=0),
        "target_values": torch.stack([c.target_values for c in chunks], dim=0),
        "lags": torch.stack([c.lags for c in chunks], dim=0),
        "nominal_lags": torch.stack([c.nominal_lags for c in chunks], dim=0),
        "group_ids": torch.stack([c.group_ids for c in chunks], dim=0),
    }
