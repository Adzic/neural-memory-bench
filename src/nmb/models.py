"""Model builders wrapping nested_learning directly (no copy-pasting).

Supports:
  - Arm 1:  `frozen` (Transformer baseline, no test-time updates)
  - Arm 2:  `online_lora` / `online_lora_r8` / `online_lora_r32` (frozen base + block LoRA)
  - Arm 3:  `hope_cms` (multi-frequency CMS periods 8, 64, 512)
  - Arm 3c: `hope_cms_equal` (3-tier equal-frequency CMS periods 64, 64, 64)
  - Arm 3b: `hope_cms_single` (single-tier CMS period 64, matched capacity)
  - Arm 4:  `hope_selfmod` (InstrumentedSelfModifyingTitans + isolated static FFN CMS)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from nested_learning.hope.block import (
    HOPEAttentionBlock,
    HOPEAttentionBlockConfig,
    HOPESelfModBlock,
    HOPESelfModBlockConfig,
)
from nested_learning.levels import LevelSpec
from nested_learning.model import HOPEModel, ModelConfig
from nested_learning.titan.self_modifying import (
    SelfModifyingTitans,
    SelfModifyingTitansConfig,
    SelfModifyingTitansState,
)

from .data import VOCAB, Vocab

HIGH_ALPHA_TARGET = 0.98
HIGH_ALPHA_BIAS = math.log(HIGH_ALPHA_TARGET / (1.0 - HIGH_ALPHA_TARGET))  # ~3.8918203
VERY_HIGH_ALPHA_TARGET = 0.999
VERY_HIGH_ALPHA_BIAS = math.log(VERY_HIGH_ALPHA_TARGET / (1.0 - VERY_HIGH_ALPHA_TARGET))  # ~6.9068

SUPPORTED_ARMS = (
    "frozen",
    "online_lora",
    "online_lora_r8",
    "online_lora_r32",
    "hope_cms",
    "hope_cms_equal",
    "hope_cms_single",
    "hope_selfmod",
)


@dataclass(frozen=True)
class ArmConfig:
    """Shared configuration across benchmark arms."""

    arm: str = "frozen"
    vocab_size: int = VOCAB.vocab_size
    dim: int = 128
    num_layers: int = 4
    heads: int = 4
    local_conv_window: int | None = 4
    freeze_key_embeddings: bool = True
    seed: int = 0
    # Arm 2: online_lora
    lora_rank: int = 8
    lora_alpha: float = 16.0
    online_lr: float = 1e-2
    online_optimizer: str = "sgd"
    online_weight_decay: float = 0.0
    # Arm 3: hope_cms / hope_cms_single
    cms_lr: float = 1e-3
    cms_beta: float = 0.9
    cms_variant: str = "preconditioned"
    # Arm 4: hope_selfmod (2x2: init x qk_l2_norm)
    selfmod_init: str = "default"
    selfmod_qk_l2_norm: bool = False
    selfmod_eta_scale: float = 1e-3
    selfmod_chunk_size: int = 16
    selfmod_momentum: float = 0.0


def _all_key_indices(vocab: Vocab = VOCAB) -> torch.Tensor:
    return torch.tensor(
        [
            *vocab.train_key_ids.tolist(),
            *vocab.eval_key_ids.tolist(),
            *vocab.distractor_key_ids.tolist(),
        ],
        dtype=torch.long,
    )


def _disable_cms_train_only_clip(model: nn.Module) -> None:
    """Disable CMSBlock's train-only delta clamp to match TransformerBlock and prevent eval blowup.

    nested_learning.cms.CMSBlock clamps residual output delta to L2 norm <= 1.0 only when
    `self.training` is True, turning it off in `model.eval()`. Setting `grad_clip=0.0`
    keeps train() and eval() forward passes identical.
    """
    for block in getattr(model, "blocks", ()):
        cms = getattr(block, "cms", None)
        if cms is None:
            continue
        for cms_blk in cms.blocks.values():
            if hasattr(cms_blk, "grad_clip"):
                cms_blk.grad_clip = 0.0


def _init_isotropic_tied_embeddings(
    model: HOPEModel,
    dim: int,
    vocab: Vocab = VOCAB,
) -> None:
    """Initialize tied embeddings isotropically with exact unit-norm key rows."""
    with torch.no_grad():
        nn.init.normal_(model.embed.weight, mean=0.0, std=1.0 / math.sqrt(dim))
        key_idx = _all_key_indices(vocab)
        model.embed.weight[key_idx] = F.normalize(model.embed.weight[key_idx], dim=-1)

    if model.lm_head.weight.data_ptr() != model.embed.weight.data_ptr():
        raise RuntimeError("Expected tied lm_head.weight and embed.weight in HOPEModel")


def attach_key_embedding_freeze_hook(
    model: nn.Module,
    vocab: Vocab = VOCAB,
) -> torch.utils.hooks.RemovableHandle:
    """Zero gradients on train, eval, and distractor key rows of the tied embedding table."""
    key_indices = _all_key_indices(vocab)

    def _mask_key_grads(grad: torch.Tensor) -> torch.Tensor:
        out = grad.clone()
        out.index_fill_(0, key_indices.to(device=grad.device), 0.0)
        return out

    return model.embed.weight.register_hook(_mask_key_grads)


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty(self.rank, base_layer.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.register_buffer("_init_A", self.lora_A.detach().clone(), persistent=False)

    def reset_adapter(self) -> None:
        with torch.no_grad():
            self.lora_A.copy_(self._init_A.to(device=self.lora_A.device, dtype=self.lora_A.dtype))
            self.lora_B.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return self.base(x) + delta

    def weight_sq_norms(self) -> tuple[float, float]:
        """Return (||W_base + scaling * B @ A||_F^2, ||W_base||_F^2)."""
        with torch.no_grad():
            w0 = self.base.weight
            wt = w0 + self.scaling * torch.matmul(self.lora_B, self.lora_A)
            return float(wt.float().pow(2).sum().item()), float(w0.float().pow(2).sum().item())


def _resolve_lora_cfg(cfg: ArmConfig) -> tuple[int, float]:
    arm = cfg.arm.strip().lower()
    if arm == "online_lora_r8":
        return 8, 16.0
    if arm == "online_lora_r32":
        return 32, 64.0
    return int(cfg.lora_rank), float(cfg.lora_alpha)


class OnlineLoRAModel(nn.Module):
    """Arm 2: Exact frozen Transformer base + online LoRA on block linears only."""

    def __init__(self, base_model: HOPEModel, cfg: ArmConfig) -> None:
        super().__init__()
        self.arm_config = cfg
        self.base = base_model
        for p in self.base.parameters():
            p.requires_grad = False

        if self.base.lm_head.weight.data_ptr() != self.base.embed.weight.data_ptr():
            raise RuntimeError("Expected tied lm_head.weight and embed.weight in OnlineLoRAModel")

        rank, alpha = _resolve_lora_cfg(cfg)
        self.lora_rank = rank
        self.lora_alpha = alpha

        torch.manual_seed(cfg.seed + 10_000)
        self.lora_modules: list[LoRALinear] = []
        for block in self.base.blocks:
            block.attn.qkv = self._wrap(block.attn.qkv, rank, alpha)
            block.attn.out_proj = self._wrap(block.attn.out_proj, rank, alpha)
            block.mlp.net[0] = self._wrap(block.mlp.net[0], rank, alpha)
            block.mlp.net[2] = self._wrap(block.mlp.net[2], rank, alpha)

        self.online_optimizer: torch.optim.Optimizer = self._make_optimizer()

    def _wrap(self, layer: nn.Module, rank: int, alpha: float) -> LoRALinear:
        if not isinstance(layer, nn.Linear):
            raise TypeError(f"Expected nn.Linear for LoRA wrapping, got {type(layer)}")
        wrapped = LoRALinear(layer, rank=rank, alpha=alpha)
        self.lora_modules.append(wrapped)
        return wrapped

    @property
    def embed(self) -> nn.Embedding:
        return self.base.embed

    @property
    def lm_head(self) -> nn.Linear:
        return self.base.lm_head

    def lora_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in self.lora_modules:
            params.append(mod.lora_A)
            params.append(mod.lora_B)
        return params

    def _make_optimizer(self) -> torch.optim.Optimizer:
        params = self.lora_parameters()
        opt_name = self.arm_config.online_optimizer.strip().lower()
        if opt_name == "sgd":
            return torch.optim.SGD(
                params,
                lr=self.arm_config.online_lr,
                weight_decay=self.arm_config.online_weight_decay,
            )
        if opt_name == "adam":
            return torch.optim.Adam(
                params,
                lr=self.arm_config.online_lr,
                weight_decay=self.arm_config.online_weight_decay,
            )
        raise ValueError(f"Unsupported online_optimizer={self.arm_config.online_optimizer!r}")

    def reset_online_state(self) -> None:
        for mod in self.lora_modules:
            mod.reset_adapter()
        self.online_optimizer = self._make_optimizer()

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        teach_signal: torch.Tensor | None = None,
        fast_state: Any = None,
        attention_cache: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        _ = (teach_signal, fast_state, attention_cache, kwargs)
        return self.base(tokens, teach_signal=None, fast_state=None, attention_cache=None)

    def fast_weight_norm_ratio(self) -> float:
        wt_sq = 0.0
        w0_sq = 0.0
        for mod in self.lora_modules:
            cur_sq, base_sq = mod.weight_sq_norms()
            wt_sq += cur_sq
            w0_sq += base_sq
        if w0_sq <= 0.0:
            return 1.0
        return math.sqrt(wt_sq) / math.sqrt(w0_sq)

    @classmethod
    def from_frozen_base(cls, base_model: HOPEModel, cfg: ArmConfig) -> "OnlineLoRAModel":
        """Create an OnlineLoRAModel sharing the exact weights of a frozen base checkpoint."""
        fresh_cfg = ModelConfig(
            vocab_size=base_model.config.vocab_size,
            dim=base_model.config.dim,
            num_layers=base_model.config.num_layers,
            heads=base_model.config.heads,
            titan_level=base_model.config.titan_level,
            cms_levels=(),
            transformer_mlp_hidden_multiplier=base_model.config.transformer_mlp_hidden_multiplier,
            transformer_activation=base_model.config.transformer_activation,
            qk_l2_norm=False,
            local_conv_window=base_model.config.local_conv_window,
            block_variant="transformer",
        )
        cloned = HOPEModel(fresh_cfg)
        cloned.load_state_dict(base_model.state_dict(), strict=True)
        return cls(cloned, cfg)


class InstrumentedSelfModifyingTitans(SelfModifyingTitans):
    """Subclass of nested_learning's SelfModifyingTitans adding alpha_bias & telemetry."""

    def __init__(
        self,
        config: SelfModifyingTitansConfig,
        *,
        alpha_bias: float = 0.0,
    ) -> None:
        super().__init__(config)
        self.alpha_bias = float(alpha_bias)
        self.last_telemetry: list[dict[str, torch.Tensor]] = []

    def pop_telemetry(self) -> list[dict[str, torch.Tensor]]:
        out = self.last_telemetry
        self.last_telemetry = []
        return out

    def forward_with_state(
        self,
        x: torch.Tensor,
        state: SelfModifyingTitansState,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Expected x to have shape (B, T, D)")
        batch, _seq_len, dim = x.shape
        if dim != self.config.dim:
            raise ValueError(f"Expected dim={self.config.dim}, got {dim}")
        state = self._ensure_batched_state(state, batch)
        x = self._apply_local_conv(x)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            q = (
                self._memory_forward(x_f, state.q, meta=self.m_q)
                if self.config.adaptive_q
                else F.linear(x_f, self.w_q.weight.float())
            )
            if self.config.qk_l2_norm:
                q = F.normalize(q, dim=-1, eps=self.config.eps)
            return self._memory_forward(q, state.memory, meta=self.m_memory)

    def forward_with_updates(
        self,
        x: torch.Tensor,
        state: SelfModifyingTitansState,
        *,
        chunk_size_other: int | None = None,
        chunk_size_memory: int | None = None,
    ) -> tuple[torch.Tensor, SelfModifyingTitansState]:
        if x.ndim != 3:
            raise ValueError("Expected x to have shape (B, T, D)")
        batch, seq_len, dim = x.shape
        if dim != self.config.dim:
            raise ValueError(f"Expected dim={self.config.dim}, got {dim}")
        state = self._ensure_batched_state(state, batch)
        x = self._apply_local_conv(x)
        other_chunk = int(
            self.config.chunk_size_other if chunk_size_other is None else chunk_size_other
        )
        memory_chunk_cfg = self.config.chunk_size_memory
        if memory_chunk_cfg is None:
            memory_chunk_cfg = self.config.chunk_size_other
        memory_chunk = int(memory_chunk_cfg if chunk_size_memory is None else chunk_size_memory)
        if other_chunk <= 0 or memory_chunk <= 0:
            raise ValueError("chunk sizes must be positive")

        outputs: list[torch.Tensor] = []
        other_k: list[torch.Tensor] = []
        other_v: list[torch.Tensor] = []
        other_eta: list[torch.Tensor] = []
        other_alpha: list[torch.Tensor] = []
        memory_k: list[torch.Tensor] = []
        memory_v: list[torch.Tensor] = []
        memory_eta: list[torch.Tensor] = []
        memory_alpha: list[torch.Tensor] = []

        alpha_records: list[torch.Tensor] = []
        eta_records: list[torch.Tensor] = []
        k_sq_records: list[torch.Tensor] = []
        lam_records: list[torch.Tensor] = []

        def _next_boundary(idx: int, *, chunk_size: int) -> int:
            return min(((idx // chunk_size) + 1) * chunk_size, seq_len)

        # Keep alpha sigmoid, eta, lambda, and multiplicative decay strictly in FP32
        # so bf16 autocast never rounds sigmoid(6.907) to exact 1.0.
        with torch.no_grad(), torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            w_q_f = self.w_q.weight.float()
            idx = 0
            while idx < seq_len:
                next_other = _next_boundary(idx, chunk_size=other_chunk)
                next_memory = _next_boundary(idx, chunk_size=memory_chunk)
                end = min(next_other, next_memory, seq_len)
                x_chunk = x_f[:, idx:end, :]

                k_chunk = self._memory_forward(x_chunk, state.k).float()
                v_chunk = self._memory_forward(x_chunk, state.v).float()
                q_chunk = (
                    self._memory_forward(x_chunk, state.q).float()
                    if self.config.adaptive_q
                    else F.linear(x_chunk, w_q_f)
                )
                if self.config.qk_l2_norm:
                    k_chunk = F.normalize(k_chunk, dim=-1, eps=self.config.eps)
                    q_chunk = F.normalize(q_chunk, dim=-1, eps=self.config.eps)
                eta_chunk = self._memory_forward(x_chunk, state.eta).squeeze(-1).float()
                eta_chunk = F.softplus(eta_chunk) * self.config.eta_scale
                if self.config.use_alpha:
                    alpha_raw = self._memory_forward(x_chunk, state.alpha).squeeze(-1).float()
                    alpha_chunk = torch.sigmoid(alpha_raw + self.alpha_bias)
                else:
                    alpha_chunk = torch.ones_like(eta_chunk, dtype=torch.float32)
                o_chunk = self._memory_forward(q_chunk, state.memory)
                outputs.append(o_chunk)

                k_sq_norm = (k_chunk * k_chunk).sum(dim=-1)
                lam = alpha_chunk - eta_chunk * k_sq_norm
                # Accumulate detached device tensors; never sync (.cpu()/.item()) in hot loops.
                alpha_records.append(alpha_chunk.detach().reshape(-1))
                eta_records.append(eta_chunk.detach().reshape(-1))
                k_sq_records.append(k_sq_norm.detach().reshape(-1))
                lam_records.append(lam.detach().reshape(-1))

                other_k.append(k_chunk)
                other_v.append(v_chunk)
                other_eta.append(eta_chunk)
                other_alpha.append(alpha_chunk)
                memory_k.append(k_chunk)
                memory_v.append(v_chunk)
                memory_eta.append(eta_chunk)
                memory_alpha.append(alpha_chunk)

                idx = end

                if idx == next_other and other_k:
                    other_memories: tuple[str, ...] = ("k", "v", "eta")
                    if self.config.adaptive_q:
                        other_memories = (*other_memories, "q")
                    if self.config.use_alpha:
                        other_memories = (*other_memories, "alpha")
                    self._apply_chunk_update_seq(
                        state,
                        k_seq=torch.cat(other_k, dim=1),
                        v_seq=torch.cat(other_v, dim=1),
                        eta_seq=torch.cat(other_eta, dim=1),
                        alpha_seq=torch.cat(other_alpha, dim=1),
                        memories=other_memories,
                    )
                    other_k.clear()
                    other_v.clear()
                    other_eta.clear()
                    other_alpha.clear()

                if idx == next_memory and memory_k:
                    self._apply_chunk_update_seq(
                        state,
                        k_seq=torch.cat(memory_k, dim=1),
                        v_seq=torch.cat(memory_v, dim=1),
                        eta_seq=torch.cat(memory_eta, dim=1),
                        alpha_seq=torch.cat(memory_alpha, dim=1),
                        memories=("memory",),
                    )
                    memory_k.clear()
                    memory_v.clear()
                    memory_eta.clear()
                    memory_alpha.clear()

            if other_k:
                other_memories = ("k", "v", "eta")
                if self.config.adaptive_q:
                    other_memories = (*other_memories, "q")
                if self.config.use_alpha:
                    other_memories = (*other_memories, "alpha")
                self._apply_chunk_update_seq(
                    state,
                    k_seq=torch.cat(other_k, dim=1),
                    v_seq=torch.cat(other_v, dim=1),
                    eta_seq=torch.cat(other_eta, dim=1),
                    alpha_seq=torch.cat(other_alpha, dim=1),
                    memories=other_memories,
                )
            if memory_k:
                self._apply_chunk_update_seq(
                    state,
                    k_seq=torch.cat(memory_k, dim=1),
                    v_seq=torch.cat(memory_v, dim=1),
                    eta_seq=torch.cat(memory_eta, dim=1),
                    alpha_seq=torch.cat(memory_alpha, dim=1),
                    memories=("memory",),
                )

        if alpha_records:
            self.last_telemetry.append(
                {
                    "alpha": torch.cat(alpha_records, dim=0),
                    "eta": torch.cat(eta_records, dim=0),
                    "k_sq_norm": torch.cat(k_sq_records, dim=0),
                    "lambda": torch.cat(lam_records, dim=0),
                }
            )
        return torch.cat(outputs, dim=1), state


def _resolve_alpha_config(init_name: str) -> tuple[bool, float]:
    norm = init_name.strip().lower()
    if norm == "default":
        return True, 0.0
    if norm == "high_alpha":
        return True, HIGH_ALPHA_BIAS
    if norm == "very_high_alpha":
        return True, VERY_HIGH_ALPHA_BIAS
    if norm == "no_decay":
        return False, 0.0
    raise ValueError(
        f"Unsupported selfmod_init={init_name!r}; expected one of "
        "('default', 'high_alpha', 'very_high_alpha', 'no_decay')"
    )


def build_model(cfg: ArmConfig) -> nn.Module:
    """Instantiate any benchmark arm directly from nested_learning."""
    arm = cfg.arm.strip().lower()
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unsupported arm={cfg.arm!r}; expected one of {SUPPORTED_ARMS}")

    torch.manual_seed(cfg.seed)

    if arm == "frozen":
        model_cfg = ModelConfig(
            vocab_size=cfg.vocab_size,
            dim=cfg.dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            titan_level=LevelSpec(name="titan", update_period=1),
            cms_levels=(),
            transformer_mlp_hidden_multiplier=12,
            qk_l2_norm=False,
            local_conv_window=cfg.local_conv_window,
            block_variant="transformer",
        )
        model = HOPEModel(model_cfg)
        _init_isotropic_tied_embeddings(model, cfg.dim, VOCAB)
        if cfg.freeze_key_embeddings:
            attach_key_embedding_freeze_hook(model, VOCAB)
        return model

    if arm in {"online_lora", "online_lora_r8", "online_lora_r32"}:
        base_cfg = ArmConfig(
            arm="frozen",
            vocab_size=cfg.vocab_size,
            dim=cfg.dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            local_conv_window=cfg.local_conv_window,
            freeze_key_embeddings=cfg.freeze_key_embeddings,
            seed=cfg.seed,
        )
        base_model = build_model(base_cfg)
        assert isinstance(base_model, HOPEModel)
        return OnlineLoRAModel.from_frozen_base(base_model, cfg)

    if arm in {"hope_cms", "hope_cms_equal", "hope_cms_single"}:
        if arm == "hope_cms":
            cms_levels = (
                LevelSpec(name="fast", update_period=8),
                LevelSpec(name="mid", update_period=64),
                LevelSpec(name="slow", update_period=512),
            )
            cms_mult = 4
        elif arm == "hope_cms_equal":
            cms_levels = (
                LevelSpec(name="tier0", update_period=64),
                LevelSpec(name="tier1", update_period=64),
                LevelSpec(name="tier2", update_period=64),
            )
            cms_mult = 4
        else:
            cms_levels = (LevelSpec(name="mid", update_period=64),)
            cms_mult = 12

        optim_cfg = {
            "default": {
                "type": "deep_momentum",
                "lr": cfg.cms_lr,
                "params": {"beta": cfg.cms_beta, "variant": cfg.cms_variant},
            }
        }
        model_cfg = ModelConfig(
            vocab_size=cfg.vocab_size,
            dim=cfg.dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            titan_level=LevelSpec(name="titan", update_period=1),
            cms_levels=cms_levels,
            cms_flush_partial_at_end=False,
            cms_use_layernorm=True,
            optimizers=optim_cfg,
            qk_l2_norm=False,
            local_conv_window=cfg.local_conv_window,
            self_mod_lr=cfg.cms_lr,
            block_variant="hope_attention",
        )
        model = HOPEModel(model_cfg)
        if cms_mult != 4:
            # ModelConfig does not forward cms_hidden_multiplier; build blocks directly.
            block_cfg = HOPEAttentionBlockConfig(
                dim=cfg.dim,
                heads=cfg.heads,
                cms_levels=cms_levels,
                cms_hidden_multiplier=cms_mult,
                cms_use_layernorm=True,
                qk_l2_norm=False,
                local_conv_window=cfg.local_conv_window,
                self_mod_lr=cfg.cms_lr,
                cms_flush_partial_at_end=False,
                optimizer_configs=optim_cfg,
            )
            model.blocks = nn.ModuleList(
                [HOPEAttentionBlock(block_cfg) for _ in range(cfg.num_layers)]
            )
        _disable_cms_train_only_clip(model)
        _init_isotropic_tied_embeddings(model, cfg.dim, VOCAB)
        if cfg.freeze_key_embeddings:
            attach_key_embedding_freeze_hook(model, VOCAB)
        return model

    # Arm 4 / 4b: hope_selfmod with isolated static FFN CMS (zero CMS updates).
    use_alpha, alpha_bias = _resolve_alpha_config(cfg.selfmod_init)
    cms_levels = (LevelSpec(name="static_ffn", update_period=64),)
    optim_cfg = {
        "default": {
            "type": "deep_momentum",
            "lr": cfg.cms_lr,
            "params": {"beta": cfg.cms_beta, "variant": cfg.cms_variant},
        }
    }
    model_cfg = ModelConfig(
        vocab_size=cfg.vocab_size,
        dim=cfg.dim,
        num_layers=cfg.num_layers,
        heads=cfg.heads,
        titan_level=LevelSpec(name="titan", update_period=1),
        cms_levels=cms_levels,
        cms_flush_partial_at_end=False,
        cms_use_layernorm=True,
        optimizers=optim_cfg,
        qk_l2_norm=cfg.selfmod_qk_l2_norm,
        self_mod_lr=cfg.selfmod_eta_scale,
        self_mod_chunk_size=cfg.selfmod_chunk_size,
        self_mod_use_alpha=use_alpha,
        self_mod_momentum=cfg.selfmod_momentum,
        self_mod_adaptive_q=False,
        self_mod_local_conv_window=cfg.local_conv_window,
        block_variant="hope_selfmod",
    )
    model = HOPEModel(model_cfg)
    block_cfg = HOPESelfModBlockConfig(
        dim=cfg.dim,
        cms_levels=cms_levels,
        cms_hidden_multiplier=9,
        cms_use_layernorm=True,
        qk_l2_norm=cfg.selfmod_qk_l2_norm,
        cms_flush_partial_at_end=False,
        selfmod_adaptive_q=False,
        selfmod_local_conv_window=cfg.local_conv_window,
        eta_scale=cfg.selfmod_eta_scale,
        selfmod_chunk_size=cfg.selfmod_chunk_size,
        selfmod_objective="l2",
        selfmod_stopgrad_vhat=True,
        selfmod_use_rank1_precond=True,
        selfmod_use_alpha=use_alpha,
        selfmod_use_skip=True,
        selfmod_momentum=cfg.selfmod_momentum,
        selfmod_online_updates=True,
        self_mod_lr=cfg.cms_lr,
        cms_online_updates=False,
        optimizer_configs=optim_cfg,
    )
    blocks: list[nn.Module] = []
    for _ in range(cfg.num_layers):
        blk = HOPESelfModBlock(block_cfg)
        instrumented = InstrumentedSelfModifyingTitans(blk.selfmod.config, alpha_bias=alpha_bias)
        instrumented.load_state_dict(blk.selfmod.state_dict(), strict=True)
        blk.selfmod = instrumented
        blocks.append(blk)
    model.blocks = nn.ModuleList(blocks)
    # Lock static FFN CMS so Arm 4 isolates pure SelfModifyingTitans dynamics.
    model.set_allowed_update_levels(set())
    _disable_cms_train_only_clip(model)
    _init_isotropic_tied_embeddings(model, cfg.dim, VOCAB)
    if cfg.freeze_key_embeddings:
        attach_key_embedding_freeze_hook(model, VOCAB)
    return model


def count_total_params(model: nn.Module) -> int:
    """Count all unique parameters deduplicated by data_ptr."""
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += param.numel()
    return total


def _unused_param_ptrs(model: nn.Module) -> set[int]:
    unused: set[int] = set()
    blocks = getattr(model, "blocks", ())
    for block in blocks:
        selfmod = getattr(block, "selfmod", None)
        if selfmod is not None and not getattr(selfmod.config, "adaptive_q", False):
            m_q = getattr(selfmod, "m_q", None)
            if m_q is not None:
                for p in m_q.parameters():
                    unused.add(p.data_ptr())
    return unused


def count_active_params(model: nn.Module) -> int:
    """Count unique parameters active during forward/update (excludes unused m_q)."""
    unused = _unused_param_ptrs(model)
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        ptr = param.data_ptr()
        if ptr in seen or ptr in unused:
            continue
        seen.add(ptr)
        total += param.numel()
    return total


def count_plastic_params(model: nn.Module) -> int:
    """Count parameters modified online at test time."""
    if isinstance(model, OnlineLoRAModel):
        return sum(p.numel() for p in model.lora_parameters())
    blocks = getattr(model, "blocks", ())
    total = 0
    for block in blocks:
        if isinstance(block, HOPEAttentionBlock):
            total += count_total_params(block.cms)
        elif isinstance(block, HOPESelfModBlock):
            # Only SelfModifyingTitans fast state updates (static_ffn CMS is locked).
            unused_mq = set()
            if not block.selfmod.config.adaptive_q:
                for p in block.selfmod.m_q.parameters():
                    unused_mq.add(p.data_ptr())
            seen: set[int] = set()
            for name, p in block.selfmod.named_parameters():
                if name.startswith("w_q.") or name.startswith("local_conv."):
                    continue
                ptr = p.data_ptr()
                if ptr in seen or ptr in unused_mq:
                    continue
                seen.add(ptr)
                total += p.numel()
    return total


def pop_selfmod_telemetry(model: nn.Module) -> list[dict[str, torch.Tensor]]:
    """Collect and clear per-chunk telemetry from all InstrumentedSelfModifyingTitans blocks."""
    records: list[dict[str, torch.Tensor]] = []
    for block in getattr(model, "blocks", ()):
        selfmod = getattr(block, "selfmod", None)
        if isinstance(selfmod, InstrumentedSelfModifyingTitans):
            records.extend(selfmod.pop_telemetry())
    return records


def set_online_lr(model: OnlineLoRAModel, lr: float) -> None:
    """Persistently update OnlineLoRAModel's online LR and reset adapter/optimizer state."""
    model.arm_config = replace(model.arm_config, online_lr=float(lr))
    model.reset_online_state()


def set_cms_lr_scale(
    model: nn.Module,
    scale: float,
    *,
    base_lr: float = 1e-3,
) -> float:
    """Update underlying CMS block/optimizer configs so fresh fast states adopt the swept LR."""
    new_lr = float(base_lr) * float(scale)
    if hasattr(model, "config") and hasattr(model.config, "self_mod_lr"):
        model.config.self_mod_lr = new_lr
    for block in getattr(model, "blocks", ()):
        if isinstance(block, HOPEAttentionBlock):
            block.config.self_mod_lr = new_lr
            if block.config.optimizer_configs is None:
                block.config.optimizer_configs = {}
            default_cfg = dict(block.config.optimizer_configs.get("default", {}))
            default_cfg.setdefault("type", "deep_momentum")
            default_cfg.setdefault("params", {})
            default_cfg["lr"] = new_lr
            block.config.optimizer_configs["default"] = default_cfg
            for level_name in list(block.level_manager.learning_rates.keys()):
                block.level_manager.learning_rates[level_name] = new_lr
    return new_lr


def set_selfmod_eta_scale(model: nn.Module, eta_scale: float) -> float:
    """Update underlying SelfModifyingTitans config so sweeps take effect on every chunk."""
    new_eta = float(eta_scale)
    if hasattr(model, "config") and hasattr(model.config, "self_mod_lr"):
        model.config.self_mod_lr = new_eta
    for block in getattr(model, "blocks", ()):
        if isinstance(block, HOPESelfModBlock):
            block.config.eta_scale = new_eta
            block.selfmod.config = replace(block.selfmod.config, eta_scale=new_eta)
    return new_eta


def cms_updates_per_512_tokens(model: nn.Module) -> int | None:
    """Return total CMS tier updates triggered across 512 streamed tokens (73 vs 24 vs 8)."""
    blocks = getattr(model, "blocks", ())
    if not blocks or not isinstance(blocks[0], HOPEAttentionBlock):
        return None
    return sum(512 // int(spec.update_period) for spec in blocks[0].config.cms_levels)
