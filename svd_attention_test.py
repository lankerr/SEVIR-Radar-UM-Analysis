# -*- coding: utf-8 -*-
"""
SVD + Attention 可行性测试
=========================
将 384×384 VIL 帧做 SVD 降维到 384×d (d=15, 40),
然后用 Full Attention Transformer 和 AttnRes 变体跑 forward pass,
测量 8GB 显存是否够用。

两种模型:
  1. FullAttentionTransformer — 纯全注意力 (来自 MOE/full_attention/model.py)
  2. FullAttentionTransformer + BlockAttnRes — 注意力残差

测试流程:
  1. 加载 SEVIR VIL → 取几帧 → 做 SVD → 存 384×d 表示
  2. 构建模型 (适配 384×d 尺寸)
  3. forward pass 测 VRAM
  4. backward pass 测 VRAM (训练场景)
"""

import math
import os
import sys
import time
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple, List
import h5py

# ============================================================
# 模型代码 (搬运自 MOE/full_attention/model.py, 精简版)
# ============================================================

class PatchEmbed3D(nn.Module):
    def __init__(self, in_channels: int, d_model: int,
                 patch_size: Tuple[int, int, int] = (1, 4, 4)):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(in_channels, d_model,
                              kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, T, H, W, C) → (B, C, T, H, W) → Conv3d → (B, d, T', H', W') → flatten
        x = x.permute(0, 4, 1, 2, 3)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x


class PatchUnembed3D(nn.Module):
    def __init__(self, d_model: int, out_channels: int,
                 patch_size: Tuple[int, int, int] = (1, 4, 4)):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.ConvTranspose3d(d_model, out_channels,
                                        kernel_size=patch_size, stride=patch_size)

    def forward(self, x, target_shape: Tuple[int, int, int]):
        B, N, D = x.shape
        T_p, H_p, W_p = target_shape
        x = x.transpose(1, 2).reshape(B, D, T_p, H_p, W_p)
        x = self.proj(x)
        x = x.permute(0, 2, 3, 4, 1)
        return x


class SpatiotemporalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_t: int = 24, max_h: int = 96, max_w: int = 96):
        super().__init__()
        self.t_embed = nn.Embedding(max_t, d_model)
        self.h_embed = nn.Embedding(max_h, d_model)
        self.w_embed = nn.Embedding(max_w, d_model)

    def forward(self, T: int, H: int, W: int, device=None):
        t_ids = torch.arange(T, device=device)
        h_ids = torch.arange(H, device=device)
        w_ids = torch.arange(W, device=device)
        pe = (self.t_embed(t_ids)[:, None, None, :]
              + self.h_embed(h_ids)[None, :, None, :]
              + self.w_embed(w_ids)[None, None, :, :])
        return pe.reshape(1, T * H * W, -1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class BlockAttnRes(nn.Module):
    """Block Attention Residuals — 层分块, 块间 depth-wise attention"""
    def __init__(self, num_layers: int, d_model: int, num_blocks: int = 3, eps: float = 1e-6):
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_blocks = num_blocks
        base_size = num_layers // num_blocks
        remainder = num_layers % num_blocks
        self.block_sizes = [base_size] * num_blocks
        if remainder:
            self.block_sizes[-1] += remainder
        self._block_starts: List[int] = []
        offset = 0
        for s in self.block_sizes:
            self._block_starts.append(offset)
            offset += s
        self.queries = nn.Parameter(torch.zeros(num_layers + 1, d_model))
        self.key_norm = RMSNorm(d_model, eps=eps)

    def _block_of(self, layer_idx: int) -> int:
        for n, start in enumerate(self._block_starts):
            if layer_idx < start + self.block_sizes[n]:
                return n
        return self.num_blocks - 1

    def forward_loop(self, embedding, blocks, gradient_checkpointing, training):
        block_reprs: List[torch.Tensor] = [embedding]
        partial_block: Optional[torch.Tensor] = None
        for layer_idx, block in enumerate(blocks):
            block_n = self._block_of(layer_idx)
            intra_idx = layer_idx - self._block_starts[block_n]
            sources = list(block_reprs)
            if intra_idx > 0 and partial_block is not None:
                sources.append(partial_block)
            w = self.queries[layer_idx]
            v_stack = torch.stack(sources, dim=2)
            k_stack = self.key_norm(v_stack)
            scores = torch.einsum('d, b n s d -> b n s', w, k_stack)
            alpha = torch.softmax(scores, dim=-1)
            h = torch.einsum('b n s, b n s d -> b n d', alpha, v_stack)
            if gradient_checkpointing and training:
                v_i = checkpoint(block, h, use_reentrant=False)
            else:
                v_i = block(h)
            if partial_block is None:
                partial_block = v_i
            else:
                partial_block = partial_block + v_i
            if intra_idx + 1 >= self.block_sizes[block_n]:
                block_reprs.append(partial_block)
                partial_block = None
        sources_final = list(block_reprs)
        if partial_block is not None:
            sources_final.append(partial_block)
        w_final = self.queries[len(blocks)]
        v_stack = torch.stack(sources_final, dim=2)
        k_stack = self.key_norm(v_stack)
        scores = torch.einsum('d, b n s d -> b n s', w_final, k_stack)
        alpha = torch.softmax(scores, dim=-1)
        tokens = torch.einsum('b n s, b n s d -> b n d', alpha, v_stack)
        return tokens


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 4.0,
                 attn_drop: float = 0.0, proj_drop: float = 0.0,
                 num_global_vectors: int = 0,
                 use_external_residual: bool = False):
        super().__init__()
        self.use_external_residual = use_external_residual
        self.norm1 = nn.LayerNorm(d_model)
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_global = num_global_vectors
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(proj_drop)
        if num_global_vectors > 0:
            self.global_k = nn.Parameter(torch.randn(1, num_global_vectors, d_model) * 0.02)
            self.global_v = nn.Parameter(torch.randn(1, num_global_vectors, d_model) * 0.02)
        self.norm2 = nn.LayerNorm(d_model)
        mlp_dim = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim),
            nn.GELU(),
            nn.Dropout(proj_drop),
            nn.Linear(mlp_dim, d_model),
            nn.Dropout(proj_drop),
        )

    def forward(self, x):
        B, N, D = x.shape
        x_norm = self.norm1(x)
        qkv = self.qkv(x_norm).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.num_global > 0:
            gk = self.global_k.expand(B, -1, -1).reshape(
                B, self.num_global, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            gv = self.global_v.expand(B, -1, -1).reshape(
                B, self.num_global, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            k = torch.cat([k, gk], dim=2)
            v = torch.cat([v, gv], dim=2)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(B, N, D)
        attn_out = self.proj_drop(self.proj(attn_out))
        if self.use_external_residual:
            h_after_attn = x + attn_out
            mlp_out = self.mlp(self.norm2(h_after_attn))
            return attn_out + mlp_out
        else:
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x


class FullAttentionTransformer(nn.Module):
    def __init__(self, in_len=10, out_len=10, img_size=(384, 384),
                 in_channels=1, out_channels=1, d_model=192,
                 num_layers=6, num_heads=4,
                 patch_size=(1, 4, 4), mlp_ratio=4.0,
                 attn_drop=0.0, proj_drop=0.1,
                 num_global_vectors=8, gradient_checkpointing=True,
                 attnres_mode='none', attnres_num_blocks=3):
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        self.img_size = img_size
        self.patch_size = patch_size
        self.d_model = d_model
        self.gradient_checkpointing = gradient_checkpointing
        self.attnres_mode = attnres_mode
        pt, ph, pw = patch_size
        H, W = img_size
        self.T_in_p = in_len // pt
        self.H_p = H // ph
        self.W_p = W // pw
        self.N_in = self.T_in_p * self.H_p * self.W_p
        self.T_out_p = out_len // pt
        self.N_out = self.T_out_p * self.H_p * self.W_p

        self.patch_embed = PatchEmbed3D(in_channels, d_model, patch_size)
        max_t = max(self.T_in_p, self.T_out_p) + self.T_out_p + 2
        self.pos_enc = SpatiotemporalPositionalEncoding(
            d_model, max_t=max_t, max_h=self.H_p + 1, max_w=self.W_p + 1)
        self.output_queries = nn.Parameter(torch.randn(1, self.N_out, d_model) * 0.02)
        self.out_pos_enc = SpatiotemporalPositionalEncoding(
            d_model, max_t=max_t, max_h=self.H_p + 1, max_w=self.W_p + 1)

        use_ext_res = (attnres_mode != 'none')
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model=d_model, num_heads=num_heads, mlp_ratio=mlp_ratio,
                             attn_drop=attn_drop, proj_drop=proj_drop,
                             num_global_vectors=num_global_vectors,
                             use_external_residual=use_ext_res)
            for _ in range(num_layers)
        ])
        if attnres_mode == 'block':
            self.block_attn_res = BlockAttnRes(num_layers, d_model, num_blocks=attnres_num_blocks)
        self.norm_out = nn.LayerNorm(d_model)
        self.patch_unembed = PatchUnembed3D(d_model, out_channels, patch_size)

    def forward(self, x):
        B = x.shape[0]
        device = x.device
        x_tokens = self.patch_embed(x)
        in_pe = self.pos_enc(self.T_in_p, self.H_p, self.W_p, device=device)
        x_tokens = x_tokens + in_pe
        out_pe = self.out_pos_enc(self.T_out_p, self.H_p, self.W_p, device=device)
        out_q = self.output_queries.expand(B, -1, -1) + out_pe
        tokens = torch.cat([x_tokens, out_q], dim=1)

        if self.attnres_mode == 'block':
            tokens = self.block_attn_res.forward_loop(
                tokens, self.blocks, self.gradient_checkpointing, self.training)
        else:
            for i, block in enumerate(self.blocks):
                if self.gradient_checkpointing and self.training:
                    tokens = checkpoint(block, tokens, use_reentrant=False)
                else:
                    tokens = block(tokens)

        out_tokens = tokens[:, self.N_in:, :]
        out_tokens = self.norm_out(out_tokens)
        output = self.patch_unembed(out_tokens, (self.T_out_p, self.H_p, self.W_p))
        return output


# ============================================================
# SVD 降维工具
# ============================================================

def compute_svd_basis(frames, max_rank=100):
    """从 frames (N, 384, 384) 计算全局 SVD 基底"""
    # 堆叠为 (N*384, 384)
    N, H, W = frames.shape
    mat = frames.reshape(N * H, W).astype(np.float32)
    # 随机采样减少计算量 (取 10000 行)
    n_samples = min(10000, mat.shape[0])
    idx = np.random.choice(mat.shape[0], n_samples, replace=False)
    mat_sample = mat[idx]
    U, S, Vt = np.linalg.svd(mat_sample, full_matrices=False)
    # 返回右奇异向量 V^T[:max_rank, :] → (max_rank, 384)
    return Vt[:max_rank], S[:max_rank]


def project_to_svd(frames, Vt_basis, rank):
    """将 frames (N, 384, 384) 投影到 SVD 基底, 得到 (N, 384, rank)"""
    # A @ V → (N, 384, 384) @ (384, rank) → (N, 384, rank)
    V = Vt_basis[:rank].T  # (384, rank)
    coeffs = frames @ V  # (N, 384, rank)
    return coeffs, V


def reconstruct_from_svd(coeffs, V):
    """从 SVD 系数重建: (N, 384, rank) @ (rank, 384) → (N, 384, 384)"""
    return coeffs @ V.T


# ============================================================
# 显存测量
# ============================================================

def get_gpu_memory_mb():
    """返回当前 GPU 已用显存 (MB)"""
    return torch.cuda.memory_allocated() / 1024**2

def get_gpu_memory_peak_mb():
    return torch.cuda.max_memory_allocated() / 1024**2

def reset_gpu_stats():
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    gc.collect()


# ============================================================
# 主测试
# ============================================================

def find_compatible_patch_size(H, W, prefer_ph=8):
    """为 H×W 找合理的 patch_size (1, ph, pw)"""
    # ph: H 的因子, 尽量接近 prefer_ph
    candidates_ph = [i for i in range(1, min(H+1, 33)) if H % i == 0]
    ph = min(candidates_ph, key=lambda x: abs(x - prefer_ph))
    # pw: W 的因子, 尽量接近 ph 但不超过 W
    candidates_pw = [i for i in range(1, min(W+1, 33)) if W % i == 0]
    pw = min(candidates_pw, key=lambda x: abs(x - max(1, min(ph, W))))
    return (1, ph, pw)


def test_config(name, in_len, out_len, H, W, d_model, num_layers, num_heads,
                patch_size, attnres_mode='none', attnres_num_blocks=3,
                gradient_checkpointing=True, batch_size=1):
    """测试一个配置, 返回显存统计"""
    print(f"\n{'='*60}")
    print(f"测试: {name}")
    print(f"  输入: ({batch_size}, {in_len}, {H}, {W}, 1)")
    print(f"  patch_size: {patch_size}")
    pt, ph, pw = patch_size
    T_p = in_len // pt
    H_p = H // ph
    W_p = W // pw
    N_in = T_p * H_p * W_p
    N_out = (out_len // pt) * H_p * W_p
    N_total = N_in + N_out
    print(f"  tokens: N_in={N_in}, N_out={N_out}, N_total={N_total}")
    print(f"  d_model={d_model}, layers={num_layers}, heads={num_heads}")
    print(f"  attnres_mode={attnres_mode}, grad_ckpt={gradient_checkpointing}")

    reset_gpu_stats()
    device = torch.device('cuda')

    model = FullAttentionTransformer(
        in_len=in_len, out_len=out_len, img_size=(H, W),
        in_channels=1, out_channels=1, d_model=d_model,
        num_layers=num_layers, num_heads=num_heads,
        patch_size=patch_size, mlp_ratio=4.0,
        attn_drop=0.0, proj_drop=0.1,
        num_global_vectors=8, gradient_checkpointing=gradient_checkpointing,
        attnres_mode=attnres_mode, attnres_num_blocks=attnres_num_blocks,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    mem_model = get_gpu_memory_mb()
    print(f"  参数量: {n_params:.2f}M, 模型显存: {mem_model:.1f} MB")

    # Forward
    reset_gpu_stats()
    model.to(device)
    x = torch.randn(batch_size, in_len, H, W, 1, device=device, dtype=torch.float32)
    
    model.train()
    reset_gpu_stats()
    
    try:
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            y = model(x)
        mem_fwd = get_gpu_memory_peak_mb()
        print(f"  Forward 输出: {tuple(y.shape)}")
        print(f"  Forward 峰值显存: {mem_fwd:.1f} MB")

        # Backward
        reset_gpu_stats()
        model.to(device)
        x2 = torch.randn(batch_size, in_len, H, W, 1, device=device, dtype=torch.float32)
        
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            y2 = model(x2)
            loss = y2.mean()
        loss.backward()
        mem_bwd = get_gpu_memory_peak_mb()
        print(f"  Backward 峰值显存: {mem_bwd:.1f} MB")

        result = {
            'name': name, 'success': True,
            'n_params_M': n_params, 'N_total': N_total,
            'fwd_mem_MB': mem_fwd, 'bwd_mem_MB': mem_bwd,
        }
    except torch.cuda.OutOfMemoryError as e:
        print(f"  ❌ OOM! {e}")
        result = {'name': name, 'success': False, 'n_params_M': n_params, 'N_total': N_total}
    
    del model, x
    if 'y' in dir(): del y
    if 'x2' in dir(): del x2
    if 'y2' in dir(): del y2
    torch.cuda.empty_cache()
    gc.collect()
    
    return result


def main():
    device = torch.device('cuda')
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"总显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # ============================================================
    # 第一部分: 加载 SEVIR 数据, 计算 SVD 基底
    # ============================================================
    print("\n" + "="*60)
    print("第一部分: SVD 降维")
    print("="*60)

    sevir_dir = r"C:\Users\97290\Desktop\datasets\sevir\data\vil\2017"
    h5_files = sorted([os.path.join(sevir_dir, f) for f in os.listdir(sevir_dir) if f.endswith('.h5')])
    
    # 加载一些帧用于计算 SVD 基底
    all_frames = []
    for fp in h5_files[:3]:
        with h5py.File(fp, 'r') as f:
            data = f['vil'][:]  # (N, 384, 384, 49)
        # 取有降水的帧
        for i in range(data.shape[0]):
            for t in range(0, 49, 4):
                frame = data[i, :, :, t].astype(np.float32) * 47.0 / 255.0
                if frame.max() > 1.0:
                    all_frames.append(frame)
                if len(all_frames) >= 2000:
                    break
            if len(all_frames) >= 2000:
                break
        if len(all_frames) >= 2000:
            break

    frames = np.stack(all_frames[:2000])
    print(f"用于 SVD 基底的帧数: {frames.shape[0]}, 形状: {frames.shape}")

    # 计算 SVD 基底
    Vt_basis, S_basis = compute_svd_basis(frames, max_rank=100)
    energy = np.cumsum(S_basis**2) / np.sum(S_basis**2) * 100
    print(f"SVD 能量:")
    for d in [5, 10, 15, 20, 30, 40, 50]:
        if d <= len(energy):
            print(f"  d={d:3d}: {energy[d-1]:.2f}%")

    # 测试 SVD 投影
    for rank in [15, 40]:
        coeffs, V = project_to_svd(frames[:10], Vt_basis, rank)
        recon = reconstruct_from_svd(coeffs, V)
        mse = np.mean((frames[:10] - recon)**2)
        print(f"  d={rank}: 投影形状 (10, 384, {rank}), 重建 MSE={mse:.4f}")

    # ============================================================
    # 第二部分: 测试各种配置的显存
    # ============================================================
    print("\n" + "="*60)
    print("第二部分: 注意力模型显存测试")
    print("="*60)

    results = []
    T_in = 12
    T_out = 12

    # --- 配置 1: 原始 384×384 (作为对照, 预期 OOM) ---
    results.append(test_config(
        name="原始384×384 (对照-预期OOM)",
        in_len=T_in, out_len=T_out, H=384, W=384,
        d_model=192, num_layers=6, num_heads=4,
        patch_size=(1, 8, 8), attnres_mode='none',
    ))

    # --- 配置 2: SVD d=15, 纯注意力 ---
    # 384×15, patch=(1, 8, 5) → H_p=48, W_p=3, N_per_frame=144
    results.append(test_config(
        name="SVD d=15, 纯注意力, patch(1,8,5)",
        in_len=T_in, out_len=T_out, H=384, W=15,
        d_model=192, num_layers=6, num_heads=4,
        patch_size=(1, 8, 5), attnres_mode='none',
    ))

    # --- 配置 3: SVD d=15, BlockAttnRes ---
    results.append(test_config(
        name="SVD d=15, BlockAttnRes, patch(1,8,5)",
        in_len=T_in, out_len=T_out, H=384, W=15,
        d_model=192, num_layers=6, num_heads=4,
        patch_size=(1, 8, 5), attnres_mode='block', attnres_num_blocks=3,
    ))

    # --- 配置 4: SVD d=15, 更大模型 d=256, 8层 ---
    results.append(test_config(
        name="SVD d=15, d_model=256, 8层",
        in_len=T_in, out_len=T_out, H=384, W=15,
        d_model=256, num_layers=8, num_heads=8,
        patch_size=(1, 8, 5), attnres_mode='none',
    ))

    # --- 配置 5: SVD d=40, 纯注意力 ---
    # 384×40, patch=(1, 8, 8) → H_p=48, W_p=5, N_per_frame=240
    results.append(test_config(
        name="SVD d=40, 纯注意力, patch(1,8,8)",
        in_len=T_in, out_len=T_out, H=384, W=40,
        d_model=192, num_layers=6, num_heads=4,
        patch_size=(1, 8, 8), attnres_mode='none',
    ))

    # --- 配置 6: SVD d=40, BlockAttnRes ---
    results.append(test_config(
        name="SVD d=40, BlockAttnRes, patch(1,8,8)",
        in_len=T_in, out_len=T_out, H=384, W=40,
        d_model=192, num_layers=6, num_heads=4,
        patch_size=(1, 8, 8), attnres_mode='block', attnres_num_blocks=3,
    ))

    # --- 配置 7: SVD d=40, 更大模型 ---
    results.append(test_config(
        name="SVD d=40, d_model=256, 8层",
        in_len=T_in, out_len=T_out, H=384, W=40,
        d_model=256, num_layers=8, num_heads=8,
        patch_size=(1, 8, 8), attnres_mode='none',
    ))

    # --- 配置 8: SVD d=40, BlockAttnRes, 更大模型 ---
    results.append(test_config(
        name="SVD d=40, d_model=256, 8层, BlockAttnRes",
        in_len=T_in, out_len=T_out, H=384, W=40,
        d_model=256, num_layers=8, num_heads=8,
        patch_size=(1, 8, 8), attnres_mode='block', attnres_num_blocks=4,
    ))

    # --- 配置 9: SVD d=15, 不用 grad ckpt (看差距) ---
    results.append(test_config(
        name="SVD d=15, 无grad_ckpt",
        in_len=T_in, out_len=T_out, H=384, W=15,
        d_model=192, num_layers=6, num_heads=4,
        patch_size=(1, 8, 5), attnres_mode='none',
        gradient_checkpointing=False,
    ))

    # --- 配置 10: SVD d=15, batch_size=4 ---
    results.append(test_config(
        name="SVD d=15, batch=4",
        in_len=T_in, out_len=T_out, H=384, W=15,
        d_model=192, num_layers=6, num_heads=4,
        patch_size=(1, 8, 5), attnres_mode='none',
        batch_size=4,
    ))

    # --- 配置 11: SVD d=40, batch_size=4 ---
    results.append(test_config(
        name="SVD d=40, batch=4",
        in_len=T_in, out_len=T_out, H=384, W=40,
        d_model=192, num_layers=6, num_heads=4,
        patch_size=(1, 8, 8), attnres_mode='none',
        batch_size=4,
    ))

    # --- 配置 12: SVD d=15, patch(1,4,5), 更细 patch ---
    results.append(test_config(
        name="SVD d=15, 细patch(1,4,5)",
        in_len=T_in, out_len=T_out, H=384, W=15,
        d_model=192, num_layers=6, num_heads=4,
        patch_size=(1, 4, 5), attnres_mode='none',
    ))

    # --- 配置 13: SVD d=15, patch(1,4,3) ---
    results.append(test_config(
        name="SVD d=15, patch(1,4,3)",
        in_len=T_in, out_len=T_out, H=384, W=15,
        d_model=192, num_layers=6, num_heads=4,
        patch_size=(1, 4, 3), attnres_mode='none',
    ))

    # ============================================================
    # 第三部分: 结果汇总
    # ============================================================
    print("\n" + "="*60)
    print("结果汇总")
    print("="*60)
    print(f"{'配置':<45} {'参数M':>6} {'Tokens':>7} {'Fwd MB':>8} {'Bwd MB':>8} {'状态':>6}")
    print("-" * 85)
    for r in results:
        status = "✅" if r['success'] else "❌ OOM"
        fwd = f"{r.get('fwd_mem_MB', 0):.0f}" if r['success'] else "---"
        bwd = f"{r.get('bwd_mem_MB', 0):.0f}" if r['success'] else "---"
        print(f"{r['name']:<45} {r['n_params_M']:>6.2f} {r['N_total']:>7} {fwd:>8} {bwd:>8} {status:>6}")

    print(f"\nGPU 总显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print("完成!")


if __name__ == '__main__':
    main()
