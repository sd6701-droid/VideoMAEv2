"""
V-JEPA attentive probe head (AttentiveClassifier), self-contained for this repo.

Faithful port of p-salt src/models_v2/attentive_pooler.py + the Block / Attention /
MLP / CrossAttention / CrossAttentionBlock it uses from src/models_v2/utils/modules.py
(themselves Meta's V-JEPA code, MIT). Same module names, so a state_dict from one
loads in the other; same init (trunc_normal std 0.02, LayerNorm 1/0, per-depth
rescale of attn.proj / mlp.fc2). Only the parts the probe uses are kept: no RoPE,
no causal masks, no flex attention, no dropout (all 0 in the probe).

    AttentiveClassifier(embed_dim=D, num_heads=12, depth=4, num_classes=174)
      tokens [B, N, D]
        -> (depth-1) self-attention Blocks over all N tokens
        -> CrossAttentionBlock: 1 learned query attends to the N tokens -> [B, 1, D]
        -> Linear(D, num_classes)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


def _sdpa(q, k, v):
    """softmax(q k^T / sqrt(d)) v. Fused kernel on torch >= 2.0; explicit fallback for older torch
    (cluster env is 1.x), which materialises the [B, heads, n, N] attention matrix -- use
    eval_vmae_probe.py --head-micro-batch to bound its memory."""
    if hasattr(F, "scaled_dot_product_attention"):
        return F.scaled_dot_product_attention(q, k, v)
    attn = (q * q.size(-1) ** -0.5) @ k.transpose(-2, -1)
    return attn.softmax(dim=-1).to(v.dtype) @ v


def _with_autocast(fn, device_type):
    """Wrap fn so it always runs under the autocast state (enabled, dtype) active right now."""
    if device_type == "cuda":
        enabled, dtype = torch.is_autocast_enabled(), torch.get_autocast_gpu_dtype()
    else:
        enabled, dtype = torch.is_autocast_cpu_enabled(), torch.get_autocast_cpu_dtype()

    def run(*args):
        with torch.autocast(device_type=device_type, dtype=dtype, enabled=enabled):
            return fn(*args)
    return run


def _trunc_normal_(t, std=0.02):
    # Same as src.utils.tensors.trunc_normal_(t, std=std): N(0, std) truncated to [-2, 2].
    return nn.init.trunc_normal_(t, mean=0.0, std=std, a=-2.0, b=2.0)


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                         # [B, heads, N, d]
        x = _sdpa(q, k, v)                                      # scale = d**-0.5
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=12, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, int(dim * 2), bias=qkv_bias)

    def forward(self, q, x):
        B, n, C = q.shape
        q = self.q(q).reshape(B, n, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        B, N, C = x.shape
        kv = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q = _sdpa(q, kv[0], kv[1])
        return q.transpose(1, 2).reshape(B, n, C)


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.xattn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, q, x):
        q = q + self.xattn(q, self.norm1(x))
        return q + self.mlp(self.norm2(q))


class AttentivePooler(nn.Module):
    def __init__(self, num_queries=1, embed_dim=768, num_heads=12, mlp_ratio=4.0, depth=1,
                 norm_layer=nn.LayerNorm, init_std=0.02, qkv_bias=True, use_activation_checkpointing=False):
        super().__init__()
        self.use_activation_checkpointing = use_activation_checkpointing
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, embed_dim))
        self.cross_attention_block = CrossAttentionBlock(
            dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, norm_layer=norm_layer)
        self.blocks = None
        if depth > 1:
            self.blocks = nn.ModuleList([
                Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                      norm_layer=norm_layer)
                for _ in range(depth - 1)])
        self.init_std = init_std
        _trunc_normal_(self.query_tokens, std=init_std)
        self.apply(self._init_weights)
        self._rescale_blocks()

    def _rescale_blocks(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        layer_id = 0
        if self.blocks is not None:
            for layer_id, layer in enumerate(self.blocks):
                rescale(layer.attn.proj.weight.data, layer_id + 1)
                rescale(layer.mlp.fc2.weight.data, layer_id + 1)
        rescale(self.cross_attention_block.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            _trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        if self.blocks is not None:
            for blk in self.blocks:
                if self.use_activation_checkpointing and torch.is_grad_enabled():
                    # recompute in backward instead of storing each block's
                    # [B, N, 4D] MLP activations (N = 1568-3136 tokens)
                    # torch 1.x non-reentrant checkpoint recomputes under cuda autocast with its
                    # DEFAULT dtype (fp16), not the forward's bf16 -> "expected BFloat16 but found
                    # Half" in backward. Re-enter the forward's autocast state inside the block.
                    x = torch.utils.checkpoint.checkpoint(_with_autocast(blk, x.device.type), x,
                                                          use_reentrant=False)
                else:
                    x = blk(x)
        q = self.query_tokens.repeat(len(x), 1, 1)
        return self.cross_attention_block(q, x)


class AttentiveClassifier(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, depth=1, norm_layer=nn.LayerNorm,
                 init_std=0.02, qkv_bias=True, num_classes=1000, use_activation_checkpointing=False):
        super().__init__()
        self.pooler = AttentivePooler(
            num_queries=1, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, depth=depth,
            norm_layer=norm_layer, init_std=init_std, qkv_bias=qkv_bias,
            use_activation_checkpointing=use_activation_checkpointing)
        self.linear = nn.Linear(embed_dim, num_classes, bias=True)

    def forward(self, x):
        return self.linear(self.pooler(x).squeeze(1))
