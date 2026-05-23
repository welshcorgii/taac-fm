"""PCVRHyFormer: A hybrid transformer model for post-click conversion rate prediction."""

import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, NamedTuple, Tuple, Optional, Union


class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    item_dense_feats: torch.Tensor
    seq_data: dict        # {domain: tensor [B, S, L]}
    seq_lens: dict        # {domain: tensor [B]}
    seq_time_buckets: dict  # {domain: tensor [B, L]}
    seq_hour_buckets: dict  # {domain: tensor [B, L]}
    seq_day_buckets: dict  # {domain: tensor [B, L]}
    seq_week_buckets: dict  # {domain: tensor [B, L]}
    row_hour_bucket: torch.Tensor  # [B]


# ═══════════════════════════════════════════════════════════════════════════════
# Rotary Position Embedding (RoPE)
# ═══════════════════════════════════════════════════════════════════════════════


class RotaryEmbedding(nn.Module):
    """Precomputes and caches RoPE cos/sin values.

    Attributes:
        dim: Rotary embedding dimension.
        max_seq_len: Maximum sequence length for cache.
        base: Base frequency for rotary encoding.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute inv_freq: (dim // 2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

        # Precompute cache
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
        self.register_buffer('cos_cached', emb.cos().unsqueeze(0), persistent=False)  # (1, seq_len, dim)
        self.register_buffer('sin_cached', emb.sin().unsqueeze(0), persistent=False)  # (1, seq_len, dim)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes cos/sin values for the given sequence length.

        Returns pre-computed slices from the cache. The cache is built once
        in __init__ with max_seq_len; no runtime expansion is performed so
        that the forward pass remains compatible with torch.compile().
        """
        cos = self.cos_cached[:, :seq_len, :].to(device)
        sin = self.sin_cached[:, :seq_len, :].to(device)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swaps and negates the first and second halves of the last dimension."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_to_tensor(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies Rotary Position Embedding to a single tensor.

    Args:
        x: (B, num_heads, L, head_dim)
        cos: (1, L_max, head_dim) or (B, L, head_dim) for batch-specific positions.
        sin: Same shape as cos.

    Returns:
        Rotated tensor of shape (B, num_heads, L, head_dim).
    """
    L = x.shape[2]
    cos_ = cos[:, :L, :].unsqueeze(1)  # (*, 1, L, head_dim)
    sin_ = sin[:, :L, :].unsqueeze(1)
    return x * cos_ + rotate_half(x) * sin_


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Basic Components
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLU(nn.Module):
    """SwiGLU activation: x1 * SiLU(x2)."""

    def __init__(self, d_model: int, hidden_mult: int = 4) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.fc = nn.Linear(d_model, 2 * hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.fc_out(x)
        return x


class RoPEMultiheadAttention(nn.Module):
    """Multi-head attention with Rotary Position Embedding support.

    Manually projects Q/K/V and reshapes for multi-head, then injects RoPE
    after projection and before dot-product. Uses F.scaled_dot_product_attention
    for efficient computation.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_on_q: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope_on_q = rope_on_q
        self.dropout = dropout

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.W_g = nn.Linear(d_model, d_model)

        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, 1.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        q_rope_cos: Optional[torch.Tensor] = None,
        q_rope_sin: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> tuple:
        """Computes multi-head attention with optional RoPE.

        Args:
            query: (B, Lq, D)
            key: (B, Lk, D)
            value: (B, Lk, D)
            key_padding_mask: (B, Lk), True indicates padding positions.
            attn_mask: (Lq, Lk) or (B*num_heads, Lq, Lk), additive mask.
            rope_cos: (1, L, head_dim), RoPE for KV side (also used for Q
                unless q_rope_* is provided).
            rope_sin: Same shape as rope_cos.
            q_rope_cos: (B, Lq, head_dim) or (1, Lq, head_dim), Q-specific
                RoPE for cross-attention with gathered positions.
            q_rope_sin: Same shape as q_rope_cos.
            need_weights: Compatibility parameter, not used.

        Returns:
            Tuple of (output, None).
        """
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        # 1. Linear projection
        Q = self.W_q(query)  # (B, Lq, D)
        K = self.W_k(key)    # (B, Lk, D)
        V = self.W_v(value)  # (B, Lk, D)

        # 2. Reshape to (B, num_heads, L, head_dim)
        Q = Q.view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Apply RoPE independently to Q and K
        if rope_cos is not None and rope_sin is not None:
            # K always uses rope_cos/rope_sin (KV-side positional encoding)
            K = apply_rope_to_tensor(K, rope_cos, rope_sin)

            if self.rope_on_q:
                # Q side: prefer dedicated q_rope_cos/sin (top_k positions in LongerEncoder cross-attn)
                q_cos = q_rope_cos if q_rope_cos is not None else rope_cos
                q_sin = q_rope_sin if q_rope_sin is not None else rope_sin
                Q = apply_rope_to_tensor(Q, q_cos, q_sin)

        # 4. Convert key_padding_mask to SDPA format
        sdpa_attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, Lk), True = padding
            # SDPA expects (B, 1, 1, Lk) bool mask, True = attend
            sdpa_attn_mask = ~key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Lk)
            sdpa_attn_mask = sdpa_attn_mask.expand(B, self.num_heads, Lq, Lk)

        if attn_mask is not None:
            # attn_mask: additive float mask (Lq, Lk), -inf means do not attend
            # Convert to bool: positions that are not -inf are True
            bool_attn = (attn_mask == 0)  # (Lq, Lk)
            bool_attn = bool_attn.unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, Lq, Lk)
            if sdpa_attn_mask is not None:
                sdpa_attn_mask = sdpa_attn_mask & bool_attn
            else:
                sdpa_attn_mask = bool_attn

        # 5. Scaled Dot-Product Attention
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=sdpa_attn_mask,
            dropout_p=dropout_p,
        )  # (B, num_heads, Lq, head_dim)

        # Replace NaN from all-padding softmax with 0 (zero vectors preserve original input via residual)
        out = torch.nan_to_num(out, nan=0.0)

        # 6. Reshape back and output projection
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        G = self.W_g(query)
        out = out * torch.sigmoid(G)
        out = self.W_o(out)

        return out, None


class CrossAttention(nn.Module):
    """Cross-attention module.

    Query comes from global tokens (Q tokens), Key/Value comes from sequence
    tokens. Only applies RoPE to KV side (rope_on_q=False).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        ln_mode: str = 'pre'
    ) -> None:
        super().__init__()
        self.ln_mode = ln_mode

        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=False,
        )

        if ln_mode in ['pre', 'post']:
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes cross-attention between query tokens and sequence tokens.

        Args:
            query: (B, Nq, D), query tokens.
            key_value: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), KV-side RoPE cosine values.
            rope_sin: (1, L, head_dim), KV-side RoPE sine values.

        Returns:
            Output tensor of shape (B, Nq, D).
        """
        residual = query

        if self.ln_mode == 'pre':
            query = self.norm_q(query)
            key_value = self.norm_kv(key_value)

        out, _ = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )

        out = residual + out # 残差连接

        if self.ln_mode == 'post':
            out = self.norm_q(out)

        return out


class RankMixerBlock(nn.Module):
    """HyFormer Query Boosting block.

    Performs three steps:
    1. Token Mixing: Parameter-free tensor reshaping.
    2. Per-token FFN: Each token position owns an independent feedforward network.
    3. Residual connection: Q_boost = Q + Q_e.

    Constraint: d_model must be divisible by n_total in 'full' mode.
    """

    def __init__(
        self,
        d_model: int,
        n_total: int,  # T = Nq + Nns
        hidden_mult: int = 4,
        dropout: float = 0.0,
        mode: str = 'full'  # 'full' | 'ffn_only' | 'none'
    ) -> None:
        super().__init__()
        self.T = n_total
        self.D = d_model
        self.mode = mode

        if mode == 'none':
            # Pure identity mapping, no submodules created
            return

        if mode == 'full':
            if d_model % n_total != 0:
                raise ValueError(
                    f"d_model={d_model} must be divisible by T={n_total} for token mixing."
                )
            self.d_sub = d_model // n_total

        # Per-token FFNs (independent parameters per token position) — used by
        # both 'full' and 'ffn_only'. Token order is stable:
        # [seq0_qs, seq1_qs, ..., seq(S-1)_qs, ns_tokens].
        self.token_ffns = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * hidden_mult),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * hidden_mult, d_model),
            )
            for _ in range(self.T)
        ])
        # Post-LN after residual to stabilize stacked block outputs
        self.post_norm = nn.LayerNorm(d_model)

    def token_mixing(self, Q: torch.Tensor) -> torch.Tensor:
        """Performs parameter-free token mixing via reshape and transpose.

        Steps:
        1. Splits channels into T subspaces: (B, T, D) -> (B, T, T, d_sub).
        2. Swaps token and subspace axes: (B, token, h, d_sub) -> (B, h, token, d_sub).
        3. Flattens back: (B, T, D).

        Args:
            Q: (B, T, D)

        Returns:
            Mixed tensor of shape (B, T, D).
        """
        B, T, D = Q.shape

        # (B, T, D) -> (B, T, T, d_sub)
        Q_split = Q.view(B, T, self.T, self.d_sub)

        # (B, token, h, d_sub) -> (B, h, token, d_sub)
        Q_rewired = Q_split.transpose(1, 2).contiguous()

        # (B, T, T, d_sub) -> (B, T, D)
        Q_hat = Q_rewired.view(B, T, D)
        return Q_hat

    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        """Applies query boosting: token mixing, FFN, and residual connection.

        Args:
            Q: (B, T, D) where T = Nq + Nns.

        Returns:
            Boosted tensor of shape (B, T, D).
        """
        if self.mode == 'none':
            return Q

        # Token Mixing (parameter-free rewire) or identity
        if self.mode == 'full':
            Q_hat = self.token_mixing(Q)
        else:  # 'ffn_only'
            Q_hat = Q

        # Per-token FFN with token-specific parameters
        token_updates = [
            ffn(Q_hat[:, i, :])
            for i, ffn in enumerate(self.token_ffns)
        ]
        Q_e = torch.stack(token_updates, dim=1)

        # Residual from original Q
        Q_boost = Q + Q_e
        Q_boost = self.post_norm(Q_boost)
        return Q_boost


class MultiSeqQueryGenerator(nn.Module):
    """Multi-sequence query generation module.

    Generates Q tokens independently for each sequence:
    For each sequence i:
        GlobalInfo_i = Concat(F1..FM, MeanPool(Seq_i))
        Q_i = [FFN_{i,1}(GlobalInfo_i), ..., FFN_{i,N}(GlobalInfo_i)]
    """

    def __init__(
        self,
        d_model: int,
        num_ns: int,
        num_queries: int,
        num_sequences: int,
        hidden_mult: int = 4
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.num_sequences = num_sequences
        self.d_model = d_model

        # +1是为了给MeanPooling(Seq)占位
        global_info_dim = (num_ns + 1) * d_model

        # LayerNorm on global_info to prevent gradient explosion from large-dim concat
        self.global_info_norm = nn.LayerNorm(global_info_dim)

        # Each sequence has N independent FFNs
        self.query_ffns_per_seq = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(global_info_dim, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    nn.LayerNorm(d_model),
                )
                for _ in range(num_queries)
            ])
            for _ in range(num_sequences)
        ])

    def forward(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list
    ) -> list:
        """Generates query tokens for each sequence.

        Args:
            ns_tokens: (B, M, D), shared NS tokens.
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S. True
                indicates padding.

        Returns:
            List of (B, Nq, D) query token tensors, length S.
        """
        B = ns_tokens.shape[0]
        ns_flat = ns_tokens.view(B, -1)  # (B, M*D)

        q_tokens_list = []
        for i in range(self.num_sequences):
            # MeanPool(Seq_i)
            valid_mask = ~seq_padding_masks[i]  # True = valid
            valid_mask_expanded = valid_mask.unsqueeze(-1).float()  # (B, L_i, 1)
            seq_sum = (seq_tokens_list[i] * valid_mask_expanded).sum(dim=1)  # (B, D)
            seq_count = valid_mask_expanded.sum(dim=1).clamp(min=1)  # (B, 1)
            seq_pooled = seq_sum / seq_count  # (B, D)

            # GlobalInfo_i = Concat(NS_flat, seq_pooled_i)
            global_info = torch.cat([ns_flat, seq_pooled], dim=-1)  # (B, (M+1)*D)
            global_info = self.global_info_norm(global_info)

            # Generate N query tokens
            queries = [ffn(global_info) for ffn in self.query_ffns_per_seq[i]]
            q_tokens = torch.stack(queries, dim=1)  # (B, Nq, D)
            q_tokens_list.append(q_tokens)

        return q_tokens_list


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence Encoders
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLUEncoder(nn.Module):
    """Efficient attention-free sequence encoder.

    Structure: x + Dropout(SwiGLU(LN(x))).
    """

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.swiglu = SwiGLU(d_model, hidden_mult)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Applies the SwiGLU encoder with residual connection.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding. Not used by
                this encoder variant.
            **kwargs: Absorbs rope_cos/rope_sin and other unused parameters.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        residual = x
        x = self.norm(x)
        x = self.swiglu(x)
        x = self.dropout(x)
        x = residual + x
        return x, key_padding_mask


class TransformerEncoder(nn.Module):
    """High-capacity sequence encoder with self-attention and RoPE.

    Structure: Standard Transformer Encoder Layer (Pre-LN).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.self_attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies one Transformer encoder layer.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), RoPE cosine values.
            rope_sin: (1, L, head_dim), RoPE sine values.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        # Self-Attention (Pre-LN) with RoPE
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        x = residual + x

        # FFN (Pre-LN)
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x, key_padding_mask

class LongerEncoder(nn.Module):
    """长序列压缩编码器。

    该模块用于在较长行为序列上做高效建模。核心思想是：
    - 当输入序列长度 L > top_k 时，不直接对整段长序列做 full self-attention，
      而是只取“最近的 top_k 个有效 token”作为 query；
      再让这些 query 去 attend 整段原始序列（cross-attention）。
      这样既保留了最近行为的细粒度表示，又能从全历史中读取上下文信息。
    - 当输入序列长度 L <= top_k 时，说明序列已经足够短，
      直接在当前序列上做 self-attention 即可。

    因此，它的行为会根据序列长度自适应切换：
    1. 长序列阶段：压缩为 top_k 个 token，并通过 cross-attention 聚合全历史
    2. 短序列阶段：直接在压缩后的序列上继续 self-attention 迭代更新

    这也是为什么：
    - 第一层进入 LongerEncoder 时常常是“长序列 -> cross-attention 压缩”
    - 后续层因为长度通常已变成 top_k，所以更多是在 top_k token 上做 self-attention
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        top_k: int = 50,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        causal: bool = False
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.causal = causal

        # Attention 前的 LayerNorm。
        # - norm_q: 用于 query 分支
        # - norm_kv: 用于 key/value 分支（cross-attention 时使用）
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        # 一个共享的 RoPEMultiheadAttention，同时服务于：
        # 1. 长序列压缩时的 cross-attention
        # 2. 短序列阶段的 self-attention
        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        # FFN 子层：标准 Pre-LN + residual 结构
        self.ffn_norm = nn.LayerNorm(d_model)
        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def _gather_top_k(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """提取每条样本“最近的 top_k 个有效 token”。

        Args:
            x: (B, L, D)
                原始序列 token 表示。
            key_padding_mask: (B, L)
                padding mask，True 表示该位置是 padding。

        Returns:
            top_k_tokens: (B, top_k, D)
                截取/补齐后的最近 top_k 个 token。
                若某条样本有效长度不足 top_k，则前部会保留 padding 位置。
            new_padding_mask: (B, top_k)
                与 top_k_tokens 对应的新 mask，True 表示 padding。
            position_indices: (B, top_k)
                每个被选中 token 在原始序列中的位置索引。
                这个索引用于后续从原始 RoPE cache 中 gather 出 Q 侧 RoPE 编码。

        1. 先算每条样本真正的有效长度
        2. 为每条样本单独算“最近 top_k”的起点
        3. 重新构造新的 padding mask
        4. 还要保留原始位置索引，给 RoPE 用
        """
        B, L, D = x.shape
        device = x.device

        # 统计每条样本的有效长度（非 padding token 数）。
        valid_len = (~key_padding_mask).sum(dim=1)  # (B,)

        # 每条样本真正能取到的 token 数量：最多 top_k，最少为自身有效长度。
        actual_k = torch.clamp(valid_len, max=self.top_k)  # (B,)

        # 起始位置 = 有效长度 - 实际保留数量。
        # 例如 valid_len=100, top_k=50，则从位置 50 开始取最近 50 个 token。
        # 例如 valid_len=20, top_k=50，则 start_pos=0，说明整段都保留。
        start_pos = valid_len - actual_k  # (B,)

        # 构造每条样本的 gather 索引。
        # offsets: [0, 1, 2, ..., top_k-1]
        # indices = start_pos + offsets
        # 最终形状为 (B, top_k)。
        offsets = torch.arange(self.top_k, device=device).unsqueeze(0).expand(B, -1)  # (B, top_k)
        indices = start_pos.unsqueeze(1) + offsets  # (B, top_k)

        # 若某条样本有效长度小于 top_k，则后面部分索引可能超界。
        # 这里先 clamp 到合法范围，再依赖 new_padding_mask 把这些“占位位置”屏蔽掉。
        indices = torch.clamp(indices, min=0, max=L - 1)

        # 根据 indices 从原始序列中 gather 出对应 token。
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, D)  # (B, top_k, D)
        top_k_tokens = torch.gather(x, dim=1, index=indices_expanded)  # (B, top_k, D)

        # 构造新的 padding mask。
        # 如果某条样本实际只有 actual_k 个有效 token，
        # 那么前面 top_k - actual_k 个位置视为 padding。
        new_valid_len = actual_k  # (B,)
        pad_count = self.top_k - new_valid_len  # (B,)
        pos_indices = torch.arange(self.top_k, device=device).unsqueeze(0)  # (1, top_k)
        new_padding_mask = pos_indices < pad_count.unsqueeze(1)  # (B, top_k)

        # 把 padding 位置的 token 显式清零，避免无意义信息残留。
        top_k_tokens = top_k_tokens * (~new_padding_mask).unsqueeze(-1).float()

        # 保存这些 top_k token 对应的“原始序列位置”，给 Q 侧 RoPE 用。
        position_indices = indices  # (B, top_k)

        return top_k_tokens, new_padding_mask, position_indices

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """执行 LongerEncoder 的一次前向传播。

        Args:
            x: (B, L, D)
                输入序列 token。
            key_padding_mask: (B, L)
                原始序列的 padding mask，True 表示 padding。
            rope_cos: (1, L, head_dim) 或覆盖原始长度的 cache
                原始序列对应的 RoPE cos 编码。
            rope_sin: (1, L, head_dim)
                原始序列对应的 RoPE sin 编码。

        Returns:
            output: (B, L', D)
                编码后的序列表示。
                - 若 L > top_k，则 L' = top_k
                - 若 L <= top_k，则 L' = L
            new_key_padding_mask: (B, L')
                与 output 对应的更新后 mask。
        """
        B, L, D = x.shape

        if L > self.top_k:
            # ================================================================
            # 模式一：长序列压缩（Cross Attention）
            # ---------------------------------------------------------------
            # 输入长度 L 大于 top_k，说明序列较长。
            # 此时不直接在整段长序列上做 full self-attention，
            # 而是只取“最近的 top_k 个 token”作为 query，
            # 再去 attend 全部原始序列（作为 key/value）。
            #
            # 这样做的好处是：
            # - query 只保留最近 top_k 个位置，控制计算量
            # - key/value 仍保留全历史，避免完全丢失长程上下文
            # ================================================================

            # 1. 取最近的 top_k 个有效 token 作为 query。
            # q:             (B, top_k, D)
            # new_mask:      (B, top_k)
            # q_pos_indices: (B, top_k)
            q, new_mask, q_pos_indices = self._gather_top_k(x, key_padding_mask)

            # 2. Pre-LN
            # - q_normed:  (B, top_k, D)
            # - kv_normed: (B, L, D)
            q_normed = self.norm_q(q)
            kv_normed = self.norm_kv(x)

            # 3. 为 Q 侧单独构造 RoPE。
            # 因为 query 只是原始序列中抽出来的 top_k 个位置，
            # 所以不能直接复用“前 top_k 个位置”的 RoPE，而是必须根据 q_pos_indices
            # 从原始长度 L 的 RoPE cache 中按真实位置 gather 出来。
            q_rope_cos = None
            q_rope_sin = None
            if rope_cos is not None and rope_sin is not None:
                # rope_cos: (1, L_max, head_dim)
                # q_pos_indices: (B, top_k)
                head_dim = rope_cos.shape[2]

                # 扩展 batch 维，便于按样本分别 gather。
                cos_expanded = rope_cos.expand(B, -1, -1)  # (B, L_max, head_dim)
                sin_expanded = rope_sin.expand(B, -1, -1)  # (B, L_max, head_dim)

                # 将位置索引扩展到最后一维，便于 gather 对应 head_dim 上的 cos/sin。
                idx = q_pos_indices.unsqueeze(-1).expand(-1, -1, head_dim)  # (B, top_k, head_dim)
                q_rope_cos = torch.gather(cos_expanded, 1, idx)  # (B, top_k, head_dim)
                q_rope_sin = torch.gather(sin_expanded, 1, idx)  # (B, top_k, head_dim)

            # 4. Cross Attention
            # query: (B, top_k, D)
            # key:   (B, L, D)
            # value: (B, L, D)
            # 输出 attn_out: (B, top_k, D)
            #
            # 这里没有 causal mask，原因是 Q 和 K 长度不同，且语义上是
            # “最近 top_k 个位置从全历史中读取信息”，不是标准自回归 self-attention。
            attn_out, _ = self.attn(
                query=q_normed,
                key=kv_normed,
                value=kv_normed,
                key_padding_mask=key_padding_mask,  # 原始 mask: (B, L)
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                q_rope_cos=q_rope_cos,
                q_rope_sin=q_rope_sin,
            )

            # 残差连接：输出仍是 (B, top_k, D)
            out = q + attn_out
        else:
            # ================================================================
            # 模式二：短序列直接 self-attention
            # ---------------------------------------------------------------
            # 输入长度 L 已经不大于 top_k，说明序列足够短，
            # 不需要再做压缩，直接在当前序列上做 self-attention 即可。
            # 这也是后续多层 block 中最常见的情况。
            # ================================================================
            new_mask = key_padding_mask  # (B, L)

            # Pre-LN
            x_normed = self.norm_q(x)  # (B, L, D)

            # 如果 causal=True，则只允许位置 t 关注 <= t 的位置。
            # 这个 causal mask 仅出现在 self-attention 分支中。
            attn_mask = None
            if self.causal:
                attn_mask = nn.Transformer.generate_square_subsequent_mask(
                    L, device=x.device
                )  # (L, L)

            # Self Attention: Q = K = V = x_normed
            # 输出 attn_out: (B, L, D)
            attn_out, _ = self.attn(
                query=x_normed,
                key=x_normed,
                value=x_normed,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )

            # 残差连接：输出仍是 (B, L, D)
            out = x + attn_out

        # FFN 子层（Pre-LN + residual）
        # 输入/输出形状不变：
        # - 长序列分支中： (B, top_k, D)
        # - 短序列分支中： (B, L, D)
        residual = out
        out = self.ffn_norm(out)
        out = self.ffn(out)
        out = residual + out

        return out, new_mask


def create_sequence_encoder(
    encoder_type: str,
    d_model: int,
    num_heads: int = 4,
    hidden_mult: int = 4,
    dropout: float = 0.0,
    top_k: int = 50,
    causal: bool = False
) -> nn.Module:
    """Creates a sequence encoder of the specified type.

    Args:
        encoder_type: One of 'swiglu', 'transformer', or 'longer'.
        d_model: Model dimension.
        num_heads: Number of attention heads (used by transformer/longer).
        hidden_mult: FFN expansion multiplier.
        dropout: Dropout rate.
        top_k: Compression length for LongerEncoder (only used by longer).
        causal: Whether to use causal mask in LongerEncoder (only used by
            longer).

    Returns:
        A sequence encoder module.
    """
    if encoder_type == 'swiglu':
        return SwiGLUEncoder(d_model, hidden_mult, dropout)
    elif encoder_type == 'transformer':
        return TransformerEncoder(d_model, num_heads, hidden_mult, dropout)
    elif encoder_type == 'longer':
        return LongerEncoder(d_model, num_heads, top_k, hidden_mult, dropout, causal)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Blocks
# ═══════════════════════════════════════════════════════════════════════════════


class MultiSeqHyFormerBlock(nn.Module):
    """多序列 HyFormer 基础模块。

    这个模块是整个 PCVRHyFormer 的核心计算单元，每一层都会执行 3 个阶段：
    1. Sequence Evolution：每个序列域各自独立更新自己的 sequence tokens
    2. Query Decoding：每个序列域用自己的 query tokens 去和本域序列做 cross-attention
    3. Query Boosting：将所有域更新后的 query tokens 与共享 NS tokens 拼接后，
       通过 RankMixerBlock 做跨域、跨 token 的联合增强

    因此，它既保留了“各序列域分别建模”的能力，也通过共享的 mixer 建立了不同
    序列域与非序列特征之间的交互。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_queries: int,
        num_ns: int,
        num_sequences: int,
        seq_encoder_type: str = 'swiglu',
        hidden_mult: int = 4,
        dropout: float = 0.0,
        top_k: int = 50,
        causal: bool = False,
        rank_mixer_mode: str = 'full'
    ) -> None:
        super().__init__()
        self.num_sequences = num_sequences
        self.num_queries = num_queries
        self.num_ns = num_ns

        # 为每个序列域各自创建一个独立的 sequence encoder。
        # 输入/输出形状通常都是 (B, L_i, D)，只有 longer 编码器可能把长度压缩为 top_k。
        self.seq_encoders = nn.ModuleList([
            create_sequence_encoder(
                encoder_type=seq_encoder_type,
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout,
                top_k=top_k,
                causal=causal
            )
            for _ in range(num_sequences)
        ])

        # 为每个序列域各自创建一个独立的 cross-attention。
        # query 来自该域自己的 q tokens，key/value 来自该域编码后的 sequence tokens。
        self.cross_attns = nn.ModuleList([
            CrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                ln_mode='pre'
            )
            for _ in range(num_sequences)
        ])

        # RankMixer 的输入 token 总数：
        # - 每个序列域有 num_queries 个 query token，共 num_queries * num_sequences 个
        # - 再加上共享的 num_ns 个 NS token
        n_total = num_queries * num_sequences + num_ns
        self.mixer = RankMixerBlock(
            d_model=d_model,
            n_total=n_total,
            hidden_mult=hidden_mult,
            dropout=dropout,
            mode=rank_mixer_mode
        )

    def forward(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        rope_cos_list: Optional[List[torch.Tensor]] = None,
        rope_sin_list: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[list, torch.Tensor, list, list]:
        """执行一层 MultiSeqHyFormerBlock。

        Args:
            q_tokens_list: 长度为 S 的列表，每个元素形状为 (B, Nq, D)
                - S: 序列域数量
                - Nq: 每个序列域的 query token 数量
                - D: d_model
            ns_tokens: 形状为 (B, Nns, D)
                - Nns: 共享的非序列 token 数量
            seq_tokens_list: 长度为 S 的列表，每个元素形状为 (B, L_i, D)
                - L_i: 第 i 个序列域当前的序列长度
            seq_padding_masks: 长度为 S 的列表，每个元素形状为 (B, L_i)
                - True 表示 padding 位置
            rope_cos_list / rope_sin_list:
                若启用 RoPE，则长度为 S 的列表，每个元素形状一般为 (1, L_i, head_dim)

        Returns:
            next_q_list:
                长度为 S 的列表，每个元素形状为 (B, Nq, D)
            next_ns:
                形状为 (B, Nns, D)
            next_seq_list:
                长度为 S 的列表，每个元素形状为 (B, L_i', D)
                注意 L_i' 可能等于 L_i，也可能被 longer encoder 压缩为 top_k
            next_masks:
                长度为 S 的列表，每个元素形状为 (B, L_i')
        """
        S = self.num_sequences
        Nq = self.num_queries

        # ------------------------------------------------------------------
        # 1. Independent Sequence Evolution
        # ------------------------------------------------------------------
        # 对每个序列域独立做 sequence encoder。
        #
        # 输入：
        #   seq_tokens_list[i]   : (B, L_i, D)
        #   seq_padding_masks[i] : (B, L_i)
        # 输出：
        #   next_seq_i : (B, L_i', D)
        #   mask_i     : (B, L_i')
        #
        # 其中：
        # - 对 swiglu / transformer encoder，通常 L_i' = L_i
        # - 对 longer encoder，L_i' 可能会压缩为 top_k
        next_seqs = []
        next_masks = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None

            result = self.seq_encoders[i](
                seq_tokens_list[i],      # (B, L_i, D)
                seq_padding_masks[i],    # (B, L_i)
                rope_cos=rc,
                rope_sin=rs,
            )
            next_seq_i, mask_i = result
            # next_seq_i: (B, L_i', D)
            # mask_i    : (B, L_i')
            next_seqs.append(next_seq_i)
            next_masks.append(mask_i)

        # ------------------------------------------------------------------
        # 2. Independent Query Decoding
        # ------------------------------------------------------------------
        # 对每个序列域，使用该域自己的 query tokens 去 attend 该域更新后的 sequence tokens。
        #
        # 输入：
        #   q_tokens_list[i] : (B, Nq, D)
        #   next_seqs[i]     : (B, L_i', D)
        #   next_masks[i]    : (B, L_i')
        # 输出：
        #   decoded_q_i      : (B, Nq, D)
        #
        # 注意这里不会改变 query token 数量 Nq，只会更新它们的表示。
        decoded_qs = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            decoded_q_i = self.cross_attns[i](
                q_tokens_list[i],  # (B, Nq, D)
                next_seqs[i],      # (B, L_i', D)
                next_masks[i],     # (B, L_i')
                rope_cos=rc,
                rope_sin=rs,
            )
            # decoded_q_i: (B, Nq, D)
            decoded_qs.append(decoded_q_i)

        # ------------------------------------------------------------------
        # 3. Token Fusion
        # ------------------------------------------------------------------
        # 将所有序列域解码后的 query tokens 与共享 NS tokens 拼接。
        #
        # decoded_qs 中共有 S 个张量，每个形状为 (B, Nq, D)
        # 拼接后：
        #   cat(decoded_qs, dim=1) -> (B, Nq * S, D)
        # 再与 ns_tokens: (B, Nns, D) 拼接后得到：
        #   combined -> (B, Nq * S + Nns, D)
        combined = torch.cat(decoded_qs + [ns_tokens], dim=1)  # (B, Nq*S + Nns, D)

        # ------------------------------------------------------------------
        # 4. Query Boosting / Joint Token Mixing
        # ------------------------------------------------------------------
        # 通过 RankMixerBlock 在“所有 query + 所有 NS”这个联合 token 空间中进行交互。
        # 输入输出形状保持不变：
        #   (B, Nq*S + Nns, D) -> (B, Nq*S + Nns, D)
        boosted = self.mixer(combined)  # (B, Nq*S + Nns, D)

        # ------------------------------------------------------------------
        # 5. Split Back
        # ------------------------------------------------------------------
        # 将 boosted 按照 [所有 query tokens | 所有 ns tokens] 的布局再拆回去。
        #
        # boosted 的第 1 维 token 排列顺序是：
        #   [seq0_qs, seq1_qs, ..., seq(S-1)_qs, ns_tokens]
        #
        # 因此：
        # - 前 Nq*S 个 token 要按每段 Nq 拆回成 S 个 query 张量
        # - 剩余的 token 就是更新后的 NS tokens
        next_q_list = []
        offset = 0
        for i in range(S):
            # boosted[:, offset:offset + Nq, :] 的形状为 (B, Nq, D)
            next_q_list.append(boosted[:, offset:offset + Nq, :])
            offset += Nq

        # 剩余部分全部是 NS tokens，形状为 (B, Nns, D)
        next_ns = boosted[:, offset:, :]

        return next_q_list, next_ns, next_seqs, next_masks


# ═══════════════════════════════════════════════════════════════════════════════
# PCVRHyFormer Main Model
# ═══════════════════════════════════════════════════════════════════════════════


class GroupNSTokenizer(nn.Module):
    """NS tokenizer used by ns_tokenizer_type='group'.

    分组NS特征编码器（ns_tokenizer_type='group'模式）

    功能：将离散特征按组编码为NS tokens
    - 每个特征组产生1个token
    - 支持单值和多值特征
    - 支持高基数特征跳过

    Groups discrete features by fid, applies shared embedding with mean
    pooling per multi-valued feature, then projects each group to a single
    NS token (one token per group).
    """

    def __init__(self, feature_specs: List[Tuple[int, int, int]],
                 groups: List[List[int]], emb_dim: int, d_model: int,
                 emb_skip_threshold: int = 0) -> None:
        """初始化分组NS编码器

        Args:
            feature_specs: 特征规格列表 [(vocab_size, offset, length), ...]
                - vocab_size: 词表大小
                - offset: 在拼接特征中的起始位置
                - length: 特征长度（1=单值，>1=多值）
            groups: 特征分组 [[fid_idx1, fid_idx2], [fid_idx3], ...]
                每个子列表是一个组，包含该组的特征索引
            emb_dim: 每个特征的embedding维度
            d_model: 输出token的维度
            emb_skip_threshold: 高基数特征跳过阈值
                vocab_size > threshold 的特征不创建embedding，输出零向量
        """
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.emb_skip_threshold = emb_skip_threshold

        # 为每个特征创建embedding表（如果被跳过则为None）
        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            # 跳过条件：vocab_size<=0 或 超过阈值
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                # vocab_size+1 是因为0用作padding
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        # 只保留非None的embedding到ModuleList中
        self.embs = nn.ModuleList([e for e in embs if e is not None])

        # 建立特征索引到embedding索引的映射（-1表示被过滤）
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # 为每个特征组创建投影层：(组内特征数 * emb_dim) -> d_model
        # Per-group projection: num_fids_in_group * emb_dim -> d_model (with LayerNorm)
        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(group) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for group in groups
        ])

    def forward(
        self,
        int_feats: torch.Tensor,
        replacements: Optional[dict] = None,
    ) -> torch.Tensor:
        """将分组的离散特征编码并投影为NS tokens

        处理流程：
        1. 遍历每个特征组
        2. 对组内每个特征进行embedding lookup
           - 若 replacements 中提供了该特征的替换向量，则直接使用替换结果
           - 单值特征：直接查表
           - 多值特征：查表后mean pooling
           - 被过滤特征：输出零向量
        3. 拼接组内所有特征的embedding
        4. 通过组专属的投影层映射到d_model维度
        5. 应用SiLU激活

        Args:
            int_feats: (B, total_int_dim) 拼接后的整数特征
                例如：[user_int_feat1, user_int_feat2, ...]
            replacements: 可选的替换向量映射，key 为特征索引，value 为
                形状 `(B, emb_dim)` 的向量。用于把某些 fid 的默认 embedding
                路径替换成定制编码结果。

        Returns:
            Tokens of shape (B, num_groups, D)
            每个组产生1个token
        """
        tokens = []
        # 遍历每个特征组及其对应的投影层
        for group, proj in zip(self.groups, self.group_projs):
            fid_embs = []  # 存储当前组内所有特征的embedding

            # 处理组内每个特征
            for fid_idx in group:
                if replacements is not None and fid_idx in replacements:
                    # 某些特征（如 62~66）会走专门的 int+dense 联合编码器，
                    # 这里直接使用外部准备好的 replacement 向量。
                    fid_emb = replacements[fid_idx]
                else:
                    # 获取特征规格
                    vs, offset, length = self.feature_specs[fid_idx]
                    emb_real_idx = self._emb_index[fid_idx]

                    if emb_real_idx == -1:
                        # 高基数特征被过滤：输出零向量
                        # Filtered high-cardinality feature: output zero vector
                        fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                    else:
                        emb_layer = self.embs[emb_real_idx]

                        if length == 1:
                            # 单值特征：直接embedding lookup
                            # Single-value feature: direct lookup
                            fid_emb = emb_layer(int_feats[:, offset].long())  # (B, emb_dim)
                        else:
                            # 多值特征：lookup后mean pooling（忽略padding=0）
                            # Multi-value feature: lookup then mean pooling (ignoring padding=0)
                            vals = int_feats[:, offset:offset + length].long()  # (B, length)
                            emb_all = emb_layer(vals)  # (B, length, emb_dim)

                            # 创建mask：非零位置为1，零位置为0
                            mask = (vals != 0).float().unsqueeze(-1)  # (B, length, 1)
                            count = mask.sum(dim=1).clamp(min=1)  # (B, 1) 有效值数量

                            # Mean pooling：只对非零位置求平均
                            fid_emb = (emb_all * mask).sum(dim=1) / count  # (B, emb_dim)

                fid_embs.append(fid_emb)

            # 拼接组内所有特征的embedding
            cat_emb = torch.cat(fid_embs, dim=-1)  # (B, num_fids_in_group * emb_dim)

            # 投影到d_model维度并应用SiLU激活
            token = F.silu(proj(cat_emb)).unsqueeze(1)  # (B, 1, D)
            tokens.append(token)

        # 拼接所有组的token
        return torch.cat(tokens, dim=1)  # (B, num_groups, D)


class RankMixerNSTokenizer(nn.Module):
    """RankMixer 论文风格的 NS Token 生成模块。

    先按 group 中定义的语义顺序，将所有离散特征的 embedding 向量拼接成
    一个长向量；再把该长向量平均切分为 num_ns_tokens 段，并将每一段各自
    投影到 d_model 维，最终得到固定数量的 NS token。

    这种设计使得 num_ns_tokens 可以独立于 group 数量自由设定。
    """

    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        groups: List[List[int]],
        emb_dim: int,
        d_model: int,
        num_ns_tokens: int,
        emb_skip_threshold: int = 0,
    ) -> None:
        """初始化 RankMixerNSTokenizer。

        Args:
            feature_specs: 每个特征的描述，格式为
                [(vocab_size, offset, length), ...]。
            groups: 特征分组列表，每个子列表保存一组特征的索引，
                同时也定义了拼接时的语义顺序。
            emb_dim: 单个特征 embedding 的维度。
            d_model: 输出 token 的维度。
            num_ns_tokens: 需要产出的 NS token 数量（即切分段数 T）。
            emb_skip_threshold: 当特征 vocab 大于该阈值时跳过 embedding。
        """
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.num_ns_tokens = num_ns_tokens
        self.emb_skip_threshold = emb_skip_threshold

        # 为每个 fid 创建一个 embedding 表。
        # 若 vocab 非法（<= 0）或超过 emb_skip_threshold，则跳过并记为 None。
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # 记录 fid 索引到 self.embs 中真实位置的映射；
        # 若该 fid 被过滤，则记为 -1。
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # 统计所有 group 中 fid 的总数，并计算拼接后的总 embedding 维度。
        total_num_fids = sum(len(g) for g in groups)
        total_emb_dim = total_num_fids * emb_dim    # 总维度

        # 为了能够均匀切分为 num_ns_tokens 段，
        # 这里先将总维度向上补齐到 num_ns_tokens 的整数倍。
        self.chunk_dim = math.ceil(total_emb_dim / num_ns_tokens)
        self.padded_total_dim = self.chunk_dim * num_ns_tokens
        self._pad_size = self.padded_total_dim - total_emb_dim

        # 每个切片单独做一次投影：chunk_dim -> d_model，
        # 并接一个 LayerNorm 稳定输出分布。
        self.token_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.chunk_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for _ in range(num_ns_tokens)
        ])

        logging.info(
            f"RankMixerNSTokenizer: {total_num_fids} fids, "
            f"total_emb_dim={total_emb_dim}, chunk_dim={self.chunk_dim}, "
            f"num_ns_tokens={num_ns_tokens}, pad={self._pad_size}"
        )

    def forward(
        self,
        int_feats: torch.Tensor,
        replacements: Optional[dict] = None,
    ) -> torch.Tensor:
        """将离散特征编码为固定数量的 NS token。

        Args:
            int_feats: 形状为 (B, total_int_dim) 的整数特征拼接张量。
            replacements: 可选的替换向量映射，key 为特征索引，value 为
                形状 `(B, emb_dim)` 的向量。用于覆盖某些 fid 的默认 embedding
                路径，例如对 62~66 使用专门的 int+dense 联合编码结果。

        Returns:
            形状为 (B, num_ns_tokens, d_model) 的 token 张量。
        """
        # 1. 按 group 顺序依次处理每个 fid，并将得到的 embedding 拉平成一个长向量。
        all_embs = []
        for group in self.groups:
            for fid_idx in group:
                if replacements is not None and fid_idx in replacements:
                    # 某些特征会在外部先编码好 replacement 向量，
                    # 这里直接复用，避免再走默认的离散 embedding 路径。
                    fid_emb = replacements[fid_idx]
                else:
                    vs, offset, length = self.feature_specs[fid_idx]
                    emb_real_idx = self._emb_index[fid_idx]
                    if emb_real_idx == -1:
                        # 被跳过的特征直接补 0 向量，保持整体维度对齐。
                        fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                    else:
                        emb_layer = self.embs[emb_real_idx]
                        if length == 1:
                            # 单值离散特征：直接 lookup embedding。
                            fid_emb = emb_layer(int_feats[:, offset].long())
                        else:
                            # 多值离散特征：先逐项 lookup，再对非 0 项做平均池化。
                            vals = int_feats[:, offset:offset + length].long()
                            emb_all = emb_layer(vals)
                            mask = (vals != 0).float().unsqueeze(-1)
                            count = mask.sum(dim=1).clamp(min=1)
                            fid_emb = (emb_all * mask).sum(dim=1) / count
                all_embs.append(fid_emb)

        cat_emb = torch.cat(all_embs, dim=-1)  # (B, total_emb_dim)

        # 2. 如果总维度不能被 token 数整除，则在末尾补 0。
        if self._pad_size > 0:
            cat_emb = F.pad(cat_emb, (0, self._pad_size))  # (B, padded_total_dim)

        # 3. 均匀切成 num_ns_tokens 份，每份独立投影成一个 NS token。
        chunks = cat_emb.split(self.chunk_dim, dim=-1)  # list of (B, chunk_dim)
        tokens = []
        for chunk, proj in zip(chunks, self.token_projs):
            tokens.append(F.silu(proj(chunk)).unsqueeze(1))  # (B, 1, d_model)

        return torch.cat(tokens, dim=1)  # (B, num_ns_tokens, d_model)


class PairedStatFeatureEncoder(nn.Module):
    """将一个逐位置对齐的 int id + dense stat 多值特征编码为单个向量。

    这类特征的典型形式是：
    - int 部分给出一组离散 id
    - dense 部分给出与每个 id 逐位置对齐的统计量

    编码方式：
    1. 对 id 做 embedding lookup
    2. 对 dense 值做 log1p 后映射为 gate
    3. 用 gate 调制 id embedding
    4. 对有效位置做 sum pooling，得到该 fid 的最终表示
    """

    def __init__(self, vocab_size: int, emb_dim: int) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.id_embedding = nn.Embedding(self.vocab_size + 1, emb_dim, padding_idx=0)
        self.gate_proj = nn.Linear(1, emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)

    def forward(
        self,
        int_values: torch.Tensor,
        dense_values: torch.Tensor,
    ) -> torch.Tensor:
        """输出形状为 `(B, emb_dim)` 的联合编码向量。"""
        ids = int_values.long()
        mask = (ids != 0).unsqueeze(-1)
        id_emb = self.id_embedding(ids)

        # dense 统计量先截断到非负，再做 log1p 压缩，避免大值主导训练。
        log_dense = torch.log1p(torch.clamp(dense_values, min=0.0)).unsqueeze(-1)
        gates = torch.sigmoid(self.gate_proj(log_dense))

        paired_sum = (id_emb * gates * mask).sum(dim=1)
        paired_vec = F.silu(self.out_proj(paired_sum))

        # 若该样本这个 fid 没有任何有效 id，则强制返回零向量。
        has_valid = mask.any(dim=1)
        paired_vec = torch.where(has_valid, paired_vec, torch.zeros_like(paired_vec))
        return paired_vec


class PretrainedDenseAligner(nn.Module):
    """将预训练 dense 向量压缩/对齐到较小维度的三层 MLP。"""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        hidden1 = input_dim
        hidden2 = max(output_dim * 2, output_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.SiLU(),
            nn.Linear(hidden1, hidden2),
            nn.SiLU(),
            nn.Linear(hidden2, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PCVRHyFormer(nn.Module):
    """PCVRHyFormer 主模型。

    该模型面向 post-click conversion rate（点击后转化率）预测任务，统一融合：
    1. 用户/物品侧的非序列离散特征（通过 NS tokenizer 编码成 NS tokens）
    2. 用户/物品侧的 dense 特征（可选，投影为单个 dense token）
    3. 多个序列域的行为序列特征（编码为 sequence tokens）

    整体流程大致为：
    - 先构造 NS tokens 与各个序列域的 sequence tokens
    - 再基于 NS tokens 为每个序列域生成独立的 query tokens
    - 之后通过多层 MultiSeqHyFormerBlock 做跨序列/跨特征交互
    - 最后将所有 query token 聚合并输出分类结果
    """

    def __init__(
        self,
        # 数据 schema / 特征元信息
        user_int_feature_specs: List[Tuple[int, int, int]],
        item_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_dim: int,
        item_dense_dim: int,
        seq_vocab_sizes: "dict[str, List[int]]",  # {domain: [vocab_size_per_fid, ...]}
        # NS 分组配置（这里的索引是 schema 中特征的下标，不是原始 fid）
        user_ns_groups: List[List[int]],
        item_ns_groups: List[List[int]],
        user_int_feature_fids: Optional[List[int]] = None,
        user_dense_feature_specs: Optional[List[Tuple[int, int, int]]] = None,
        # 模型超参数
        d_model: int = 64,
        emb_dim: int = 64,
        num_queries: int = 1,
        num_hyformer_blocks: int = 2,
        num_heads: int = 4,
        seq_encoder_type: str = 'transformer',
        hidden_mult: int = 4,
        dropout_rate: float = 0.01,
        seq_top_k: int = 50,
        seq_causal: bool = False,
        action_num: int = 1,
        num_time_buckets: int = 65,
        num_hour_buckets: int = 25,
        num_day_buckets: int = 32,
        num_week_buckets: int = 8,
        rank_mixer_mode: str = 'full',
        use_rope: bool = False,
        rope_base: float = 10000.0,
        emb_skip_threshold: int = 0,
        seq_id_threshold: int = 10000,
        # NS tokenizer 变体
        ns_tokenizer_type: str = 'rankmixer',
        user_ns_tokens: int = 0, # 只在rankmixer的nstoken模式中使用
        item_ns_tokens: int = 0,
        use_pair_encoder: bool = True,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.emb_dim = emb_dim
        self.action_num = action_num
        self.num_queries = num_queries
        self.seq_domains = sorted(seq_vocab_sizes.keys())  # 保持固定顺序，避免不同运行次序不一致
        self.num_sequences = len(self.seq_domains)
        self.num_time_buckets = num_time_buckets
        self.num_hour_buckets = num_hour_buckets
        self.num_day_buckets = num_day_buckets
        self.num_week_buckets = num_week_buckets
        self.rank_mixer_mode = rank_mixer_mode
        self.use_rope = use_rope
        self.emb_skip_threshold = emb_skip_threshold
        self.seq_id_threshold = seq_id_threshold
        self.ns_tokenizer_type = ns_tokenizer_type
        self.use_pair_encoder = use_pair_encoder # 针对62-66特征的 int+dense 配对编码开关
        self.pair_fids = (62, 63, 64, 65, 66)
        self.pretrained_dense_fids = (61, 87)

        # 对 fid 62~66，version2 会把 user_int 和 user_dense 中同名且逐位置对齐的
        # 特征配对编码成 replacement embedding，而不是继续走默认 embedding 路径。
        # 这个能力默认开启，但为了兼容旧 checkpoint，允许通过开关完全关闭并回退到旧结构。
        self._user_int_fid_to_idx = {}
        self._user_dense_fid_to_slice = {}
        self._pair_dense_specs = {}
        self.pair62_66_encoders = nn.ModuleDict()
        self._rebuilt_dense_parts = []
        self.user_dense_effective_dim = user_dense_dim

        if self.use_pair_encoder:
            if user_int_feature_fids is None or user_dense_feature_specs is None:
                raise ValueError(
                    "use_pair_encoder=True requires user_int_feature_fids and user_dense_feature_specs"
                )

            self._user_int_fid_to_idx = {
                int(fid): i for i, fid in enumerate(user_int_feature_fids)
            }
            self._user_dense_fid_to_slice = {
                int(fid): (int(offset), int(length))
                for fid, offset, length in user_dense_feature_specs
            }

            # 61/87 是大维度预训练 dense 向量，先压缩再进入 user dense 分支。
            self.user_dense61_aligner = PretrainedDenseAligner(256, 64)
            self.user_dense87_aligner = PretrainedDenseAligner(320, 80)

            # 62~66 是逐位置对齐的 int+dense 配对特征。
            for fid in self.pair_fids:
                fid_idx = self._user_int_fid_to_idx[fid]
                vocab_size, _, _ = user_int_feature_specs[fid_idx]
                self.pair62_66_encoders[str(fid)] = PairedStatFeatureEncoder(
                    vocab_size=vocab_size,
                    emb_dim=emb_dim,
                )
                self._pair_dense_specs[fid] = self._user_dense_fid_to_slice[fid]

            rebuilt_dense_parts = []
            for fid, offset, length in user_dense_feature_specs:
                fid = int(fid)
                offset = int(offset)
                length = int(length)
                if fid in self.pair_fids:
                    # 62~66 已经由 pair encoder 消化，不再重复进入 user_dense 主分支。
                    continue
                if fid == 61:
                    rebuilt_dense_parts.append(('aligned61', None, 64))
                elif fid == 87:
                    rebuilt_dense_parts.append(('aligned87', None, 80))
                else:
                    rebuilt_dense_parts.append(('raw', (offset, length), length))
            self._rebuilt_dense_parts = rebuilt_dense_parts
            self.user_dense_effective_dim = sum(dim for _, _, dim in rebuilt_dense_parts)
        # NS token 用于承载用户/物品侧的非序列信息，是后续 query 生成和跨模态交互的基础。
        if ns_tokenizer_type == 'group':
            # 原始 group 模式：每个 group 产出 1 个 NS token
            self.user_ns_tokenizer = GroupNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_user_ns = len(user_ns_groups)

            self.item_ns_tokenizer = GroupNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_item_ns = len(item_ns_groups)
        elif ns_tokenizer_type == 'rankmixer':
            # RankMixer 风格：先拼接全部 embedding，再切分为固定数量的 token
            # 当 user_ns_tokens/item_ns_tokens <= 0 时，默认回退到 group 数量
            if user_ns_tokens <= 0:
                user_ns_tokens = len(user_ns_groups)
            if item_ns_tokens <= 0:
                item_ns_tokens = len(item_ns_groups)
            self.user_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=user_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_user_ns = user_ns_tokens

            self.item_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=item_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_item_ns = item_ns_tokens
        else:
            raise ValueError(f"Unknown ns_tokenizer_type: {ns_tokenizer_type}")

        # 用户 dense 特征投影：开启 pair encoder 时使用重建后的有效维度；
        # 关闭时完全回退到原始 dense 维度，便于兼容旧 checkpoint。
        self.has_user_dense = self.user_dense_effective_dim > 0
        if self.has_user_dense:
            self.user_dense_proj = nn.Sequential(
                nn.Linear(self.user_dense_effective_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # 物品 dense 特征投影：当前数据里可能为空，这里保留统一接口
        self.has_item_dense = item_dense_dim > 0
        if self.has_item_dense:
            self.item_dense_proj = nn.Sequential(
                nn.Linear(item_dense_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # 总 NS token 数量 = 用户 NS + 用户 dense token(可选) + 物品 NS + 物品 dense token(可选)
        self.num_ns = (num_user_ns + (1 if self.has_user_dense else 0)
                       + num_item_ns + (1 if self.has_item_dense else 0))

        # ================== RankMixer full 模式约束检查 ==================
        # 在 full 模式下，RankMixerBlock 的 token mixing 会把通道维 d_model
        # 均匀拆成 T 份，因此要求 d_model % T == 0。
        # 其中 T = 所有 query token 数 + 所有 NS token 数。
        T = num_queries * self.num_sequences + self.num_ns
        if rank_mixer_mode == 'full' and d_model % T != 0:
            valid_T_values = [t for t in range(1, d_model + 1) if d_model % t == 0]
            raise ValueError(
                f"d_model={d_model} must be divisible by T=num_queries*num_sequences+num_ns="
                f"{num_queries}*{self.num_sequences}+{self.num_ns}={T}. "
                f"Valid T values for d_model={d_model}: {valid_T_values}"
            )

        # ================== 序列侧 embedding 构建 ==================
        # seq_id_threshold 用于区分“高基数 ID 类特征”和其他序列特征：
        # 只有被认为是 ID 的序列 embedding，训练时才会施加更强 dropout。
        # 这和 emb_skip_threshold 是两套独立逻辑：
        # - emb_skip_threshold: 是否直接跳过创建 embedding
        # - seq_id_threshold: 是否视为 ID 特征并施加额外 dropout
        self.seq_id_emb_dropout = nn.Dropout(dropout_rate * 2)

        def _make_seq_embs(vocab_sizes):
            """为单个序列域创建 embedding 配置。

            返回：
            - module_list: 实际创建出来的 Embedding 列表（跳过的不会在这里）
            - index_map: 原始位置 -> module_list 中真实位置；若被跳过则为 -1
            - is_id: 每个位置是否被视为高基数 ID 特征
            """
            embs_raw = []
            for vs in vocab_sizes:
                skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
                if skip:
                    embs_raw.append(None)
                else:
                    embs_raw.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
            module_list = nn.ModuleList([e for e in embs_raw if e is not None])

            # 位置索引映射：用于 forward 时从原始序列槽位找到真实的 embedding 表。
            index_map = []
            real_idx = 0
            for e in embs_raw:
                if e is not None:
                    index_map.append(real_idx)
                    real_idx += 1
                else:
                    index_map.append(-1)
            is_id = [int(vs) > seq_id_threshold for vs in vocab_sizes]
            return module_list, index_map, is_id

        # ================== 按 domain 构建序列编码层 ==================
        self._seq_embs = nn.ModuleDict()
        self._seq_emb_index = {}    # domain -> index_map
        self._seq_is_id = {}        # domain -> is_id 列表
        self._seq_vocab_sizes = {}  # domain -> vocab_sizes 列表
        self._seq_proj = nn.ModuleDict()

        for domain in self.seq_domains:
            vs = seq_vocab_sizes[domain]
            embs, idx_map, is_id = _make_seq_embs(vs)
            self._seq_embs[domain] = embs
            self._seq_emb_index[domain] = idx_map
            self._seq_is_id[domain] = is_id
            self._seq_vocab_sizes[domain] = vs
            # 每个时间步会先拼接该 domain 下所有 side-info embedding，
            # 再统一投影到 d_model。
            self._seq_proj[domain] = nn.Sequential(
                nn.Linear(len(vs) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # ================== 时间桶 embedding（可选） ==================
        # 如果提供时间桶，则把每个时间步相对当前样本时刻的时间差离散化后再 embedding，
        # 并加到 sequence token 上。
        if num_time_buckets > 0:
            self.time_embedding = nn.Embedding(num_time_buckets, d_model, padding_idx=0)
        if num_hour_buckets > 0:
            self.hour_embedding = nn.Embedding(num_hour_buckets, d_model, padding_idx=0)
        if num_day_buckets > 0:
            self.day_embedding = nn.Embedding(num_day_buckets, d_model, padding_idx=0)
        if num_week_buckets > 0:
            self.week_embedding = nn.Embedding(num_week_buckets, d_model, padding_idx=0)

        # ================== HyFormer 主干组件 ==================
        # Query 生成器：基于 NS tokens 和各域序列摘要，为每个序列域生成独立 query。
        self.query_generator = MultiSeqQueryGenerator(
            d_model=d_model,
            num_ns=self.num_ns,
            num_queries=num_queries,
            num_sequences=self.num_sequences,
            hidden_mult=hidden_mult,
        )

        # 多层 MultiSeqHyFormerBlock：负责序列编码、query 与序列交互、NS/query 混合增强。
        self.blocks = nn.ModuleList([
            MultiSeqHyFormerBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_queries=num_queries,
                num_ns=self.num_ns,
                num_sequences=self.num_sequences,
                seq_encoder_type=seq_encoder_type,
                hidden_mult=hidden_mult,
                dropout=dropout_rate,
                top_k=seq_top_k,
                causal=seq_causal,
                rank_mixer_mode=rank_mixer_mode,
            )
            for _ in range(num_hyformer_blocks)
        ])

        # ================== RoPE 位置编码（可选） ==================
        if use_rope:
            head_dim = d_model // num_heads
            self.rotary_emb = RotaryEmbedding(dim=head_dim, base=rope_base)
        else:
            self.rotary_emb = None

        # 输出投影：将所有序列域的 query token 展平后映射回 d_model
        self.output_proj = nn.Sequential(
            nn.Linear(num_queries * self.num_sequences * d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # embedding 层后的通用 dropout
        self.emb_dropout = nn.Dropout(dropout_rate)

        # 最终分类器：输出 action_num 维 logits
        self.clsfier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, action_num)
        )

        # 参数初始化
        self._init_params()

        # 记录 emb_skip_threshold 带来的过滤情况，便于排查哪些特征没有创建 embedding
        if emb_skip_threshold > 0:
            def _count_filtered(vocab_sizes, emb_index):
                filtered = sum(1 for idx in emb_index if idx == -1)
                return filtered, len(vocab_sizes)
            for domain in self.seq_domains:
                f, t = _count_filtered(self._seq_vocab_sizes[domain], self._seq_emb_index[domain])
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {domain} skipped {f}/{t} features")
            for name, tokenizer in [
                ("user_ns", self.user_ns_tokenizer),
                ("item_ns", self.item_ns_tokenizer),
            ]:
                f = sum(1 for idx in tokenizer._emb_index if idx == -1)
                t = len(tokenizer._emb_index)
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {name} skipped {f}/{t} features")


    def _build_pair62_66_replacements(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> dict:
        """构造 fid 62~66 的 replacement embedding。

        这几个 fid 在数据中同时存在 user_int 和 user_dense 两条逐位置对齐的输入，
        因此不再走普通 embedding + pooling，而是用专门的 pair encoder 联合编码。
        """
        if not self.use_pair_encoder:
            return {}

        replacements = {}
        for fid in self.pair_fids:
            fid_idx = self._user_int_fid_to_idx[fid]
            _, int_offset, int_length = self.user_ns_tokenizer.feature_specs[fid_idx]
            dense_offset, dense_length = self._pair_dense_specs[fid]
            if int_length != dense_length:
                raise ValueError(
                    f"Pair fid={fid} length mismatch: int={int_length}, dense={dense_length}"
                )
            int_slice = user_int_feats[:, int_offset:int_offset + int_length]
            dense_slice = user_dense_feats[:, dense_offset:dense_offset + dense_length]
            replacements[fid_idx] = self.pair62_66_encoders[str(fid)](int_slice, dense_slice)
        return replacements

    def _build_user_dense_inputs(self, user_dense_feats: torch.Tensor) -> torch.Tensor:
        """重建最终送入 user_dense_proj 的 dense 向量。

        开启 pair encoder 时：
        1. 从原始 dense 主分支中移除 62~66，避免和 replacement 路径重复建模；
        2. 对 61/87 这两个大维度预训练向量做压缩对齐；
        3. 其余 dense 特征保持原样拼接。

        关闭 pair encoder 时，直接返回原始 user_dense_feats。
        """
        if not self.use_pair_encoder:
            return user_dense_feats

        aligned61 = None
        aligned87 = None
        if 61 in self._user_dense_fid_to_slice:
            offset61, len61 = self._user_dense_fid_to_slice[61]
            aligned61 = self.user_dense61_aligner(
                user_dense_feats[:, offset61:offset61 + len61]
            )
        if 87 in self._user_dense_fid_to_slice:
            offset87, len87 = self._user_dense_fid_to_slice[87]
            aligned87 = self.user_dense87_aligner(
                user_dense_feats[:, offset87:offset87 + len87]
            )

        dense_parts = []
        for kind, spec, _ in self._rebuilt_dense_parts:
            if kind == 'aligned61':
                dense_parts.append(aligned61)
            elif kind == 'aligned87':
                dense_parts.append(aligned87)
            else:
                offset, length = spec
                dense_parts.append(user_dense_feats[:, offset:offset + length])

        if not dense_parts:
            return user_dense_feats.new_zeros(user_dense_feats.shape[0], 0)
        return torch.cat(dense_parts, dim=1)

    def _init_params(self) -> None:
        """初始化所有 embedding 权重。"""
        for domain in self.seq_domains:
            for emb in self._seq_embs[domain]:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        for tokenizer in [self.user_ns_tokenizer, self.item_ns_tokenizer]:
            for emb in tokenizer.embs:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        if self.use_pair_encoder:
            for encoder in self.pair62_66_encoders.values():
                nn.init.xavier_normal_(encoder.id_embedding.weight.data)
                encoder.id_embedding.weight.data[0, :] = 0

        if self.num_time_buckets > 0:
            nn.init.xavier_normal_(self.time_embedding.weight.data)
            self.time_embedding.weight.data[0, :] = 0
        if self.num_hour_buckets > 0:
            nn.init.xavier_normal_(self.hour_embedding.weight.data)
            self.hour_embedding.weight.data[0, :] = 0
        if self.num_day_buckets > 0:
            nn.init.xavier_normal_(self.day_embedding.weight.data)
            self.day_embedding.weight.data[0, :] = 0
        if self.num_week_buckets > 0:
            nn.init.xavier_normal_(self.week_embedding.weight.data)
            self.week_embedding.weight.data[0, :] = 0

    def reinit_high_cardinality_params(
        self, cardinality_threshold: int = 10000
    ) -> "set[int]":
        """Reinitializes only high-cardinality embeddings.

        Preserves low-cardinality and time feature embeddings.

        Args:
            cardinality_threshold: Only embeddings with vocab_size exceeding
                this value are reinitialized.

        Returns:
            A set of data_ptr() values for reinitialized parameters.
        """
        reinit_count = 0
        skip_count = 0
        reinit_ptrs = set()

        for emb_list, vocab_sizes, emb_index in [
            (self._seq_embs[d], self._seq_vocab_sizes[d], self._seq_emb_index[d])
            for d in self.seq_domains
        ]:
            for i, vs in enumerate(vocab_sizes):
                real_idx = emb_index[i]
                if real_idx == -1:
                    # Skipped by emb_skip_threshold, no embedding to reinit
                    continue
                emb = emb_list[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        for tokenizer, specs in [
            (self.user_ns_tokenizer, self.user_ns_tokenizer.feature_specs),
            (self.item_ns_tokenizer, self.item_ns_tokenizer.feature_specs),
        ]:
            for i, (vs, offset, length) in enumerate(specs):
                real_idx = tokenizer._emb_index[i]
                if real_idx == -1:
                    continue
                emb = tokenizer.embs[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        if self.use_pair_encoder:
            for fid in self.pair_fids:
                fid_idx = self._user_int_fid_to_idx[fid]
                vocab_size, _, _ = self.user_ns_tokenizer.feature_specs[fid_idx]
                encoder = self.pair62_66_encoders[str(fid)]
                if int(vocab_size) > cardinality_threshold:
                    nn.init.xavier_normal_(encoder.id_embedding.weight.data)
                    encoder.id_embedding.weight.data[0, :] = 0
                    reinit_ptrs.add(encoder.id_embedding.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        # time/hour/day/week embedding are always preserved
        if self.num_time_buckets > 0:
            skip_count += 1
        if self.num_hour_buckets > 0:
            skip_count += 1
        if self.num_day_buckets > 0:
            skip_count += 1
        if self.num_week_buckets > 0:
            skip_count += 1

        logging.info(f"Re-initialized {reinit_count} high-cardinality Embeddings "
                     f"(vocab>{cardinality_threshold}), kept {skip_count}")
        return reinit_ptrs

    def get_sparse_params(self) -> List[nn.Parameter]:
        """Returns all embedding table parameters (optimized with Adagrad)."""
        sparse_params = set()
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                sparse_params.add(module.weight.data_ptr())
        return [p for p in self.parameters() if p.data_ptr() in sparse_params]

    def get_dense_params(self) -> List[nn.Parameter]:
        """Returns all non-embedding parameters (optimized with AdamW)."""
        sparse_ptrs = {p.data_ptr() for p in self.get_sparse_params()}
        return [p for p in self.parameters() if p.data_ptr() not in sparse_ptrs]

    def _embed_seq_domain(
        self,
        seq: torch.Tensor,
        sideinfo_embs: nn.ModuleList,
        proj: nn.Module,
        is_id: List[bool], # 是否是id
        emb_index: List[int], # idx_map
        time_bucket_ids: torch.Tensor,
        hour_bucket_ids: torch.Tensor,
        day_bucket_ids: torch.Tensor,
        week_bucket_ids: torch.Tensor,
    ) -> torch.Tensor:
        """将单个序列域编码为 sequence tokens。
        输入的 seq 形状为 (B, S, L)：
        - B: batch size
        - S: 该 domain 下 side-info 特征个数
        - L: 序列长度

        处理步骤：
        1. 对每个 side-info 特征分别做 embedding lookup
        2. 若某个特征因 emb_skip_threshold 被跳过，则用 0 向量占位
        3. 将同一时间步上的所有 side-info embedding 拼接起来
        4. 通过线性层投影到 d_model，得到该时间步的 token 表示
        5. 若启用了时间特征，则叠加时间差桶、小时桶、日桶、周桶 embedding
        """
        B, S, L = seq.shape
        emb_list = []
        for i in range(S):
            real_idx = emb_index[i] if i < len(emb_index) else -1
            if real_idx == -1:
                # 当前槽位对应的特征没有创建 embedding 表，使用零向量占位，
                # 以保证后续拼接维度与投影层输入维度严格一致。
                emb_list.append(seq.new_zeros(B, L, self.emb_dim, dtype=torch.float))
            else:
                emb = sideinfo_embs[real_idx]
                e = emb(seq[:, i, :])  # (B, L, emb_dim)
                if is_id[i] and self.training:
                    # 对高基数 ID 类序列特征施加更强 dropout，降低过拟合风险。
                    e = self.seq_id_emb_dropout(e)
                emb_list.append(e)
        cat_emb = torch.cat(emb_list, dim=-1)  # (B, L, S*emb_dim)
        token_emb = F.gelu(proj(cat_emb))  # (B, L, D)

        # 叠加时间特征 embedding。
        # bucket_id=0 由于 padding_idx=0 会映射为全 0，因此不会污染 padding 位置。
        if self.num_time_buckets > 0:
            token_emb = token_emb + self.time_embedding(time_bucket_ids)
        if self.num_hour_buckets > 0:
            token_emb = token_emb + self.hour_embedding(hour_bucket_ids)
        if self.num_day_buckets > 0:
            token_emb = token_emb + self.day_embedding(day_bucket_ids)
        if self.num_week_buckets > 0:
            token_emb = token_emb + self.week_embedding(week_bucket_ids)

        return token_emb

    def _lookup_row_hour_embedding(self, row_hour_bucket: torch.Tensor) -> Optional[torch.Tensor]:
        """查找当前样本的北京时间小时 embedding。

        当未启用 hour bucket 特征时，返回 ``None``，调用方可直接跳过叠加。
        """
        if self.num_hour_buckets <= 0:
            return None
        return self.hour_embedding(row_hour_bucket.long())

    def _make_padding_mask(
        self, seq_len: torch.Tensor, max_len: int
    ) -> torch.Tensor:
        """根据每条样本的有效长度生成 padding mask。

        返回形状为 (B, max_len) 的布尔张量：
        - False: 有效位置
        - True: padding 位置
        """
        device = seq_len.device
        idx = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
        return idx >= seq_len.unsqueeze(1)  # (B, max_len) 大于等于有效长度的位置为 True

    def _run_multi_seq_blocks(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_masks_list: list,
        apply_dropout: bool = True
    ) -> torch.Tensor:
        """运行整个多序列 HyFormer block 堆叠，并输出聚合后的表示。

        输入包括：
        - q_tokens_list: 每个序列域对应的一组 query tokens
        - ns_tokens: 非序列特征对应的 NS tokens
        - seq_tokens_list: 每个序列域的 sequence tokens
        - seq_masks_list: 每个序列域的 padding mask

        处理流程：
        1. 对 embedding/token 级别表示施加 dropout
        2. 逐层通过 MultiSeqHyFormerBlock 做交互建模
        3. 收集最终所有序列域的 query token
        4. 展平后投影成单个 d_model 向量，供分类头使用
        """
        if apply_dropout:
            q_tokens_list = [self.emb_dropout(q) for q in q_tokens_list]
            ns_tokens = self.emb_dropout(ns_tokens)
            seq_tokens_list = [self.emb_dropout(s) for s in seq_tokens_list]

        curr_qs = q_tokens_list
        curr_ns = ns_tokens
        curr_seqs = seq_tokens_list
        curr_masks = seq_masks_list

        for block in self.blocks:
            # 若启用 RoPE，则为每个序列域预先生成对应长度的 cos/sin 编码。
            rope_cos_list = None
            rope_sin_list = None
            if self.rotary_emb is not None:
                rope_cos_list = []
                rope_sin_list = []
                device = curr_seqs[0].device
                for seq_i in curr_seqs:
                    seq_len = seq_i.shape[1]
                    cos, sin = self.rotary_emb(seq_len, device)
                    rope_cos_list.append(cos)
                    rope_sin_list.append(sin)

            curr_qs, curr_ns, curr_seqs, curr_masks = block(
                q_tokens_list=curr_qs,
                ns_tokens=curr_ns,
                seq_tokens_list=curr_seqs,
                seq_padding_masks=curr_masks,
                rope_cos_list=rope_cos_list,
                rope_sin_list=rope_sin_list,
            )

        # 将所有序列域最终的 query token 拼接后展平，作为全局表达。
        B = curr_qs[0].shape[0]
        all_q = torch.cat(curr_qs, dim=1)  # (B, Nq*S, D)
        output = all_q.view(B, -1)  # (B, Nq*S*D)
        output = self.output_proj(output)  # (B, D)

        return output

    def forward(self, inputs: ModelInput) -> torch.Tensor:
        """训练/推理共用的前向过程，输出 logits。"""
        # 1. 构造用户侧 replacement embedding，并注入 user NS tokenizer。
        # 开启 pair encoder 时，fid 62~66 会走 int+dense 联合编码；关闭时这里会自动退化为空映射。
        pair_replacements = self._build_pair62_66_replacements(
            inputs.user_int_feats,
            inputs.user_dense_feats,
        )
        user_ns = self.user_ns_tokenizer(
            inputs.user_int_feats,
            replacements=pair_replacements,
        )   # (B, num_user_groups, D)
        item_ns = self.item_ns_tokenizer(inputs.item_int_feats)   # (B, num_item_groups, D)
        row_hour_emb = self._lookup_row_hour_embedding(inputs.row_hour_bucket)

        ns_parts = [user_ns]
        if self.has_user_dense:
            # user_dense_proj 的输入维度在开启 pair encoder 时已经变成“重建后的有效 dense 维度”，
            # 因此这里必须先做 rebuild，不能再直接喂原始 user_dense_feats。
            user_dense_inputs = self._build_user_dense_inputs(inputs.user_dense_feats)
            user_dense_tok = F.silu(self.user_dense_proj(user_dense_inputs))
            if row_hour_emb is not None:
                # 将当前样本所属小时的周期信息注入 row 级 dense token。
                user_dense_tok = user_dense_tok + row_hour_emb
            user_dense_tok = user_dense_tok.unsqueeze(1)  # (B, 1, D)
            ns_parts.append(user_dense_tok)
        elif row_hour_emb is not None and user_ns.shape[1] > 0:
            # 若没有 user_dense token，则退化为把 row-hour 信息注入第一个 user NS token。
            user_ns = user_ns.clone()
            user_ns[:, 0, :] = user_ns[:, 0, :] + row_hour_emb
            ns_parts[0] = user_ns
        ns_parts.append(item_ns)
        if self.has_item_dense:
            item_dense_tok = F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)  # (B, 1, D)
            ns_parts.append(item_dense_tok)

        ns_tokens = torch.cat(ns_parts, dim=1)  # (B, num_ns, D)

        # 2. 分别编码每个序列域，得到 sequence tokens 和对应的 padding mask
        seq_tokens_list = []
        seq_masks_list = []
        for domain in self.seq_domains:
            tokens = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                inputs.seq_time_buckets[domain],
                inputs.seq_hour_buckets[domain],
                inputs.seq_day_buckets[domain],
                inputs.seq_week_buckets[domain])
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)

        # 3. 基于 NS tokens 和各序列域上下文，为每个序列域生成独立的 query tokens
        q_tokens_list = self.query_generator(ns_tokens, seq_tokens_list, seq_masks_list) # list of (B, num_queries, D)

        # 4. 经过多层 HyFormer block 交互建模，并将 query 聚合为单个向量表示
        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=self.training
        )

        # 5. 分类头输出最终 logits
        logits = self.clsfier(output)  # (B, action_num)
        return logits

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        """推理接口：关闭 embedding dropout，返回 logits 和最终表征。"""
        # 与 forward 基本一致，但显式关闭 _run_multi_seq_blocks 内部的 embedding dropout，
        # 并额外返回分类前的全局表示 output。
        pair_replacements = self._build_pair62_66_replacements(
            inputs.user_int_feats,
            inputs.user_dense_feats,
        )
        user_ns = self.user_ns_tokenizer(
            inputs.user_int_feats,
            replacements=pair_replacements,
        )
        item_ns = self.item_ns_tokenizer(inputs.item_int_feats)
        row_hour_emb = self._lookup_row_hour_embedding(inputs.row_hour_bucket)

        ns_parts = [user_ns]
        if self.has_user_dense:
            user_dense_inputs = self._build_user_dense_inputs(inputs.user_dense_feats)
            user_dense_tok = F.silu(self.user_dense_proj(user_dense_inputs))
            if row_hour_emb is not None: # 小时桶 embedding 直接加在 ns token 上
                user_dense_tok = user_dense_tok + row_hour_emb
            user_dense_tok = user_dense_tok.unsqueeze(1)
            ns_parts.append(user_dense_tok)
        elif row_hour_emb is not None and user_ns.shape[1] > 0:
            user_ns = user_ns.clone()
            user_ns[:, 0, :] = user_ns[:, 0, :] + row_hour_emb
            ns_parts[0] = user_ns
        ns_parts.append(item_ns)
        if self.has_item_dense:
            item_dense_tok = F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)
            ns_parts.append(item_dense_tok)

        ns_tokens = torch.cat(ns_parts, dim=1)

        seq_tokens_list = []
        seq_masks_list = []
        for domain in self.seq_domains:
            tokens = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                inputs.seq_time_buckets[domain],
                inputs.seq_hour_buckets[domain],
                inputs.seq_day_buckets[domain],
                inputs.seq_week_buckets[domain]) # 时/日/周桶 embedding 直接加在 seq token 上
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)

        q_tokens_list = self.query_generator(ns_tokens, seq_tokens_list, seq_masks_list)

        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=False
        )

        logits = self.clsfier(output)
        return logits, output
