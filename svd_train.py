# -*- coding: utf-8 -*-
"""
SVD + Attention 实际训练测试
============================
4 个配置串联训练, 每个跑若干 epoch, 重点测量:
  - 每 step 的 forward + backward 时间
  - loss 曲线是否收敛
  - 梯度范数 (检查梯度爆炸/消失)

配置:
  1) d=15, 纯注意力
  2) d=40, 纯注意力
  3) d=15, BlockAttnRes
  4) d=40, BlockAttnRes
"""

import math, os, sys, time, gc, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, List
import h5py

# ============================================================
# 模型 (复用 svd_attention_test.py)
# ============================================================

class PatchEmbed3D(nn.Module):
    def __init__(self, in_channels, d_model, patch_size=(1, 4, 4)):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x):
        x = x.permute(0, 4, 1, 2, 3)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x)

class PatchUnembed3D(nn.Module):
    def __init__(self, d_model, out_channels, patch_size=(1, 4, 4)):
        super().__init__()
        self.proj = nn.ConvTranspose3d(d_model, out_channels, kernel_size=patch_size, stride=patch_size)
    def forward(self, x, target_shape):
        B, N, D = x.shape
        T_p, H_p, W_p = target_shape
        x = x.transpose(1, 2).reshape(B, D, T_p, H_p, W_p)
        x = self.proj(x)
        return x.permute(0, 2, 3, 4, 1)

class SpatiotemporalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_t=48, max_h=128, max_w=128):
        super().__init__()
        self.t_embed = nn.Embedding(max_t, d_model)
        self.h_embed = nn.Embedding(max_h, d_model)
        self.w_embed = nn.Embedding(max_w, d_model)
    def forward(self, T, H, W, device=None):
        pe = (self.t_embed(torch.arange(T, device=device))[:, None, None, :]
              + self.h_embed(torch.arange(H, device=device))[None, :, None, :]
              + self.w_embed(torch.arange(W, device=device))[None, None, :, :])
        return pe.reshape(1, T * H * W, -1)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

class BlockAttnRes(nn.Module):
    def __init__(self, num_layers, d_model, num_blocks=3, eps=1e-6):
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_blocks = num_blocks
        base = num_layers // num_blocks
        rem = num_layers % num_blocks
        self.block_sizes = [base] * num_blocks
        if rem: self.block_sizes[-1] += rem
        self._block_starts = []
        off = 0
        for s in self.block_sizes:
            self._block_starts.append(off); off += s
        self.queries = nn.Parameter(torch.zeros(num_layers + 1, d_model))
        self.key_norm = RMSNorm(d_model, eps=eps)
    def _block_of(self, idx):
        for n, start in enumerate(self._block_starts):
            if idx < start + self.block_sizes[n]: return n
        return self.num_blocks - 1
    def forward_loop(self, embedding, blocks, grad_ckpt, training):
        block_reprs = [embedding]
        partial = None
        for li, blk in enumerate(blocks):
            bn = self._block_of(li)
            intra = li - self._block_starts[bn]
            sources = list(block_reprs)
            if intra > 0 and partial is not None: sources.append(partial)
            w = self.queries[li]
            vs = torch.stack(sources, dim=2)
            ks = self.key_norm(vs)
            sc = torch.einsum('d, b n s d -> b n s', w, ks)
            alpha = torch.softmax(sc, dim=-1)
            h = torch.einsum('b n s, b n s d -> b n d', alpha, vs)
            if grad_ckpt and training:
                vi = checkpoint(blk, h, use_reentrant=False)
            else:
                vi = blk(h)
            partial = vi if partial is None else partial + vi
            if intra + 1 >= self.block_sizes[bn]:
                block_reprs.append(partial); partial = None
        sf = list(block_reprs)
        if partial is not None: sf.append(partial)
        wf = self.queries[len(blocks)]
        vs = torch.stack(sf, dim=2)
        ks = self.key_norm(vs)
        sc = torch.einsum('d, b n s d -> b n s', wf, ks)
        alpha = torch.softmax(sc, dim=-1)
        return torch.einsum('b n s, b n s d -> b n d', alpha, vs)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, mlp_ratio=4.0, attn_drop=0.0,
                 proj_drop=0.0, num_global_vectors=0, use_external_residual=False):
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
            nn.Linear(d_model, mlp_dim), nn.GELU(), nn.Dropout(proj_drop),
            nn.Linear(mlp_dim, d_model), nn.Dropout(proj_drop))
    def forward(self, x):
        B, N, D = x.shape
        xn = self.norm1(x)
        qkv = self.qkv(xn).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.num_global > 0:
            gk = self.global_k.expand(B,-1,-1).reshape(B,self.num_global,self.num_heads,self.head_dim).permute(0,2,1,3)
            gv = self.global_v.expand(B,-1,-1).reshape(B,self.num_global,self.num_heads,self.head_dim).permute(0,2,1,3)
            k = torch.cat([k, gk], dim=2); v = torch.cat([v, gv], dim=2)
        ao = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0, is_causal=False)
        ao = ao.transpose(1, 2).reshape(B, N, D)
        ao = self.proj_drop(self.proj(ao))
        if self.use_external_residual:
            h = x + ao
            mo = self.mlp(self.norm2(h))
            return ao + mo
        else:
            x = x + ao
            return x + self.mlp(self.norm2(x))

class FullAttentionTransformer(nn.Module):
    def __init__(self, in_len=12, out_len=12, img_size=(384, 15),
                 in_channels=1, out_channels=1, d_model=192,
                 num_layers=6, num_heads=4, patch_size=(1, 8, 5),
                 mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.1,
                 num_global_vectors=8, gradient_checkpointing=True,
                 attnres_mode='none', attnres_num_blocks=3):
        super().__init__()
        self.in_len = in_len; self.out_len = out_len
        self.img_size = img_size; self.patch_size = patch_size
        self.d_model = d_model; self.gradient_checkpointing = gradient_checkpointing
        self.attnres_mode = attnres_mode
        pt, ph, pw = patch_size; H, W = img_size
        self.T_in_p = in_len // pt; self.H_p = H // ph; self.W_p = W // pw
        self.N_in = self.T_in_p * self.H_p * self.W_p
        self.T_out_p = out_len // pt
        self.N_out = self.T_out_p * self.H_p * self.W_p
        self.patch_embed = PatchEmbed3D(in_channels, d_model, patch_size)
        max_t = max(self.T_in_p, self.T_out_p) + self.T_out_p + 2
        self.pos_enc = SpatiotemporalPositionalEncoding(d_model, max_t, self.H_p+1, self.W_p+1)
        self.output_queries = nn.Parameter(torch.randn(1, self.N_out, d_model) * 0.02)
        self.out_pos_enc = SpatiotemporalPositionalEncoding(d_model, max_t, self.H_p+1, self.W_p+1)
        ext = (attnres_mode != 'none')
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, mlp_ratio, attn_drop, proj_drop,
                             num_global_vectors, use_external_residual=ext) for _ in range(num_layers)])
        if attnres_mode == 'block':
            self.block_attn_res = BlockAttnRes(num_layers, d_model, attnres_num_blocks)
        self.norm_out = nn.LayerNorm(d_model)
        self.patch_unembed = PatchUnembed3D(d_model, out_channels, patch_size)
    def forward(self, x):
        B = x.shape[0]; dev = x.device
        xt = self.patch_embed(x)
        xt = xt + self.pos_enc(self.T_in_p, self.H_p, self.W_p, device=dev)
        oq = self.output_queries.expand(B,-1,-1) + self.out_pos_enc(self.T_out_p, self.H_p, self.W_p, device=dev)
        tokens = torch.cat([xt, oq], dim=1)
        if self.attnres_mode == 'block':
            tokens = self.block_attn_res.forward_loop(tokens, self.blocks, self.gradient_checkpointing, self.training)
        else:
            for blk in self.blocks:
                tokens = checkpoint(blk, tokens, use_reentrant=False) if (self.gradient_checkpointing and self.training) else blk(tokens)
        out = self.norm_out(tokens[:, self.N_in:, :])
        return self.patch_unembed(out, (self.T_out_p, self.H_p, self.W_p))


# ============================================================
# SVD 数据集
# ============================================================

class SVDVILDataset(Dataset):
    """SEVIR VIL → SVD 系数 dataset
    每个样本: (in_seq, target_seq), shape (T, 384, svd_rank, 1)
    """
    def __init__(self, svd_coeffs_all, in_len=12, out_len=12, stride=6):
        """
        svd_coeffs_all: (N_total_frames, 384, rank) — 所有帧的 SVD 系数
        按时间滑窗切分为 in+out 序列
        """
        self.in_len = in_len
        self.out_len = out_len
        self.seq_len = in_len + out_len
        # 构建序列索引
        N = svd_coeffs_all.shape[0]
        self.samples = []
        for start in range(0, N - self.seq_len + 1, stride):
            self.samples.append(svd_coeffs_all[start:start + self.seq_len])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = self.samples[idx]  # (seq_len, 384, rank)
        x = torch.from_numpy(seq[:self.in_len]).unsqueeze(-1).float()      # (T_in, 384, rank, 1)
        y = torch.from_numpy(seq[self.in_len:]).unsqueeze(-1).float()      # (T_out, 384, rank, 1)
        return x, y


def load_sevir_frames(max_events=50):
    """加载 SEVIR VIL 帧, 返回 (N, 384, 384) float32 (VIL kg/m²)"""
    sevir_dir = r"C:\Users\97290\Desktop\datasets\sevir\data\vil\2017"
    h5_files = sorted([os.path.join(sevir_dir, f) for f in os.listdir(sevir_dir) if f.endswith('.h5')])
    all_frames = []
    count = 0
    for fp in h5_files:
        with h5py.File(fp, 'r') as f:
            data = f['vil'][:]  # (N_events, 384, 384, 49)
        for i in range(data.shape[0]):
            # 每个 event 取 49 帧
            for t in range(49):
                frame = data[i, :, :, t].astype(np.float32) * 47.0 / 255.0
                all_frames.append(frame)
            count += 1
            if count >= max_events:
                break
        if count >= max_events:
            break
    return np.stack(all_frames)


def compute_svd_basis(frames, max_rank=100):
    """计算全局 SVD 基底"""
    N, H, W = frames.shape
    n_samples = min(20000, N * H)
    mat = frames.reshape(N * H, W).astype(np.float32)
    idx = np.random.RandomState(42).choice(mat.shape[0], n_samples, replace=False)
    _, S, Vt = np.linalg.svd(mat[idx], full_matrices=False)
    return Vt[:max_rank], S[:max_rank]


def project_frames(frames, Vt, rank):
    """frames (N, 384, 384) → (N, 384, rank)"""
    V = Vt[:rank].T  # (384, rank)
    return np.einsum('nhw,wr->nhr', frames, V).astype(np.float32), V


# ============================================================
# 训练函数
# ============================================================

def train_one_config(config_name, svd_rank, attnres_mode, d_model, num_layers,
                     num_heads, patch_size, attnres_num_blocks,
                     train_dataset, val_dataset,
                     num_epochs=5, batch_size=4, lr=5e-4):
    """训练一个配置, 记录时间和 loss"""
    device = torch.device('cuda')
    print(f"\n{'#'*70}")
    print(f"# 训练配置: {config_name}")
    print(f"# SVD rank={svd_rank}, attnres={attnres_mode}")
    print(f"# d_model={d_model}, layers={num_layers}, heads={num_heads}, patch={patch_size}")
    print(f"# batch_size={batch_size}, lr={lr}, epochs={num_epochs}")
    print(f"{'#'*70}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    model = FullAttentionTransformer(
        in_len=12, out_len=12, img_size=(384, svd_rank),
        in_channels=1, out_channels=1, d_model=d_model,
        num_layers=num_layers, num_heads=num_heads,
        patch_size=patch_size, mlp_ratio=4.0,
        num_global_vectors=8, gradient_checkpointing=True,
        attnres_mode=attnres_mode, attnres_num_blocks=attnres_num_blocks,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"参数量: {n_params:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs * len(train_loader), eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler('cuda')

    history = {'train_loss': [], 'val_loss': [], 'step_times': [],
               'grad_norms': [], 'fwd_times': [], 'bwd_times': []}

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0
        t_epoch_start = time.time()

        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)  # (B, 12, 384, rank, 1)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()

            # Forward
            t0 = time.time()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x)
                loss = F.mse_loss(pred, y) + F.l1_loss(pred, y)
            torch.cuda.synchronize()
            t_fwd = time.time() - t0

            # Backward
            t1 = time.time()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            torch.cuda.synchronize()
            t_bwd = time.time() - t1

            t_step = t_fwd + t_bwd
            epoch_loss += loss.item()
            epoch_steps += 1

            history['step_times'].append(t_step)
            history['fwd_times'].append(t_fwd)
            history['bwd_times'].append(t_bwd)
            history['grad_norms'].append(grad_norm)

            if batch_idx % 20 == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**2
                print(f"  [E{epoch+1} B{batch_idx:3d}] loss={loss.item():.5f} "
                      f"fwd={t_fwd*1000:.0f}ms bwd={t_bwd*1000:.0f}ms "
                      f"grad_norm={grad_norm:.3f} mem={mem:.0f}MB")

        avg_train_loss = epoch_loss / max(epoch_steps, 1)
        history['train_loss'].append(avg_train_loss)

        # Validation
        model.eval()
        val_loss_sum = 0.0; val_steps = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    pred = model(x)
                    vloss = F.mse_loss(pred, y) + F.l1_loss(pred, y)
                val_loss_sum += vloss.item()
                val_steps += 1
        avg_val_loss = val_loss_sum / max(val_steps, 1)
        history['val_loss'].append(avg_val_loss)

        t_epoch = time.time() - t_epoch_start
        avg_fwd = np.mean(history['fwd_times'][-epoch_steps:]) * 1000
        avg_bwd = np.mean(history['bwd_times'][-epoch_steps:]) * 1000
        avg_gnorm = np.mean(history['grad_norms'][-epoch_steps:])
        print(f"  Epoch {epoch+1}/{num_epochs}: train_loss={avg_train_loss:.5f} "
              f"val_loss={avg_val_loss:.5f} "
              f"avg_fwd={avg_fwd:.0f}ms avg_bwd={avg_bwd:.0f}ms "
              f"avg_grad_norm={avg_gnorm:.3f} "
              f"epoch_time={t_epoch:.1f}s")

    # 统计汇总
    peak_mem = torch.cuda.max_memory_allocated() / 1024**2
    summary = {
        'config_name': config_name,
        'svd_rank': svd_rank,
        'attnres_mode': attnres_mode,
        'n_params_M': round(n_params, 2),
        'final_train_loss': round(history['train_loss'][-1], 6),
        'final_val_loss': round(history['val_loss'][-1], 6),
        'avg_fwd_ms': round(np.mean(history['fwd_times']) * 1000, 1),
        'avg_bwd_ms': round(np.mean(history['bwd_times']) * 1000, 1),
        'avg_step_ms': round(np.mean(history['step_times']) * 1000, 1),
        'avg_grad_norm': round(np.mean(history['grad_norms']), 4),
        'peak_mem_MB': round(peak_mem, 0),
        'samples_per_sec': round(batch_size / np.mean(history['step_times']), 1),
        'train_loss_history': [round(x, 6) for x in history['train_loss']],
        'val_loss_history': [round(x, 6) for x in history['val_loss']],
    }
    print(f"\n  汇总: fwd={summary['avg_fwd_ms']}ms bwd={summary['avg_bwd_ms']}ms "
          f"step={summary['avg_step_ms']}ms "
          f"throughput={summary['samples_per_sec']} samples/s "
          f"peak_mem={summary['peak_mem_MB']}MB")

    del model, optimizer, scheduler, scaler
    torch.cuda.empty_cache(); gc.collect()
    return summary


# ============================================================
# Main
# ============================================================

def main():
    device = torch.device('cuda')
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"总显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"PyTorch: {torch.__version__}")

    # ========== 1. 加载数据 ==========
    print("\n加载 SEVIR VIL 数据...")
    t0 = time.time()
    frames = load_sevir_frames(max_events=60)  # ~60 events × 49 frames ≈ 2940 帧
    print(f"  加载 {frames.shape[0]} 帧, 用时 {time.time()-t0:.1f}s")

    # ========== 2. 计算 SVD 基底 ==========
    print("计算 SVD 基底...")
    Vt_basis, S_basis = compute_svd_basis(frames, max_rank=50)
    energy = np.cumsum(S_basis**2) / np.sum(S_basis**2) * 100
    for d in [15, 40]:
        print(f"  d={d}: 能量 {energy[d-1]:.1f}%")

    # ========== 3. 构建 SVD 数据集 ==========
    # 将数据按 event 分为 train/val (前 80% / 后 20%)
    n_events_total = frames.shape[0] // 49
    n_train_events = int(n_events_total * 0.8)
    n_train_frames = n_train_events * 49
    train_frames = frames[:n_train_frames]
    val_frames = frames[n_train_frames:]
    print(f"  Train: {train_frames.shape[0]} 帧 ({n_train_events} events)")
    print(f"  Val:   {val_frames.shape[0]} 帧 ({n_events_total - n_train_events} events)")

    # SVD 投影
    datasets = {}
    for rank in [15, 40]:
        train_coeffs, V = project_frames(train_frames, Vt_basis, rank)
        val_coeffs, _ = project_frames(val_frames, Vt_basis, rank)
        # 按 event 内部滑窗: stride=1 帧
        # 每个 event 有 49 帧, 取 in=12 + out=12 = 24 帧, stride=6
        train_ds = SVDVILDataset(train_coeffs, in_len=12, out_len=12, stride=6)
        val_ds = SVDVILDataset(val_coeffs, in_len=12, out_len=12, stride=6)
        datasets[rank] = (train_ds, val_ds, V)
        print(f"  SVD d={rank}: train {len(train_ds)} samples, val {len(val_ds)} samples")

    # ========== 4. 训练 4 个配置 ==========
    configs = [
        {
            'name': '① d=15 纯Attention',
            'svd_rank': 15, 'attnres_mode': 'none',
            'd_model': 192, 'num_layers': 6, 'num_heads': 4,
            'patch_size': (1, 8, 5), 'attnres_num_blocks': 3,
            'batch_size': 4, 'lr': 5e-4, 'num_epochs': 5,
        },
        {
            'name': '② d=40 纯Attention',
            'svd_rank': 40, 'attnres_mode': 'none',
            'd_model': 192, 'num_layers': 6, 'num_heads': 4,
            'patch_size': (1, 8, 8), 'attnres_num_blocks': 3,
            'batch_size': 4, 'lr': 5e-4, 'num_epochs': 5,
        },
        {
            'name': '③ d=15 BlockAttnRes',
            'svd_rank': 15, 'attnres_mode': 'block',
            'd_model': 192, 'num_layers': 6, 'num_heads': 4,
            'patch_size': (1, 8, 5), 'attnres_num_blocks': 3,
            'batch_size': 4, 'lr': 3e-4, 'num_epochs': 5,
        },
        {
            'name': '④ d=40 BlockAttnRes',
            'svd_rank': 40, 'attnres_mode': 'block',
            'd_model': 192, 'num_layers': 6, 'num_heads': 4,
            'patch_size': (1, 8, 8), 'attnres_num_blocks': 3,
            'batch_size': 4, 'lr': 3e-4, 'num_epochs': 5,
        },
    ]

    all_results = []
    for cfg in configs:
        rank = cfg['svd_rank']
        train_ds, val_ds, V = datasets[rank]
        torch.cuda.reset_peak_memory_stats()

        result = train_one_config(
            config_name=cfg['name'],
            svd_rank=rank,
            attnres_mode=cfg['attnres_mode'],
            d_model=cfg['d_model'],
            num_layers=cfg['num_layers'],
            num_heads=cfg['num_heads'],
            patch_size=tuple(cfg['patch_size']),
            attnres_num_blocks=cfg['attnres_num_blocks'],
            train_dataset=train_ds,
            val_dataset=val_ds,
            num_epochs=cfg['num_epochs'],
            batch_size=cfg['batch_size'],
            lr=cfg['lr'],
        )
        all_results.append(result)

    # ========== 5. 最终汇总 ==========
    print("\n" + "="*90)
    print("最终汇总")
    print("="*90)
    print(f"{'配置':<28} {'参数M':>6} {'Fwd':>7} {'Bwd':>7} {'Step':>7} "
          f"{'样本/s':>7} {'显存MB':>7} {'Train Loss':>11} {'Val Loss':>11} {'GradNorm':>9}")
    print("-"*110)
    for r in all_results:
        print(f"{r['config_name']:<28} {r['n_params_M']:>6.2f} "
              f"{r['avg_fwd_ms']:>6.0f}ms {r['avg_bwd_ms']:>6.0f}ms {r['avg_step_ms']:>6.0f}ms "
              f"{r['samples_per_sec']:>7.1f} {r['peak_mem_MB']:>7.0f} "
              f"{r['final_train_loss']:>11.6f} {r['final_val_loss']:>11.6f} "
              f"{r['avg_grad_norm']:>9.4f}")

    # 保存结果
    with open('svd_train_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print("\n结果已保存至 svd_train_results.json")

    # 速度对比
    if len(all_results) >= 2:
        print("\n速度对比:")
        base = all_results[0]
        for r in all_results[1:]:
            ratio = r['avg_step_ms'] / base['avg_step_ms']
            print(f"  {r['config_name']} vs {base['config_name']}: "
                  f"step {ratio:.2f}x")

    print("\n完成!")


if __name__ == '__main__':
    main()
