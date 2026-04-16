# -*- coding: utf-8 -*-
"""
SVD + 无Patch全注意力 训练
==========================
按日期划分 train/val/test:
  Train: 2017-06-13 ~ 2017-08-15
  Val:   2017-08-15 ~ 2017-09-15
  Test:  2017-09-15 ~ 2017-10-15

3 个配置:
  ① d=15 nopatch d128 4L   (138,240 tokens, ~15s/step)
  ② d=15 nopatch d128 8L   (138,240 tokens, ~30s/step)
  ③ d=40 nopatch d64  4L   (368,640 tokens, ~104s/step)
"""

import math, os, time, gc, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset, DataLoader
import h5py
from datetime import datetime

SEVIR_DIR = r"C:\Users\97290\Desktop\datasets\sevir\data\vil\2017"

# 日期划分
TRAIN_START = datetime(2017, 6, 13)
TRAIN_END   = datetime(2017, 8, 15)
VAL_START   = datetime(2017, 8, 15)
VAL_END     = datetime(2017, 9, 15)
TEST_START  = datetime(2017, 9, 15)
TEST_END    = datetime(2017, 10, 15)

# ============================================================
# 数据加载 (按日期划分)
# ============================================================

def parse_event_date(event_id: str) -> datetime:
    """从 SEVIR event ID 解析日期
    RANDOM: R17MMDD... → 2017-MM-DD
    STORM:  S<number>  → 无法直接解析日期, 需要从文件名推断
    """
    if event_id.startswith('R'):
        yy = int(event_id[1:3])
        mm = int(event_id[3:5])
        dd = int(event_id[5:7])
        return datetime(2000 + yy, mm, dd)
    return None


def get_split_indices():
    """第一遍: 只读 ID, 确定每个 event 属于哪个 split"""
    h5_files = sorted([os.path.join(SEVIR_DIR, f) for f in os.listdir(SEVIR_DIR) if f.endswith('.h5')])
    file_indices = {}  # {filepath: {'train': [idx,...], 'val': [...], 'test': [...]}}

    for fp in h5_files:
        fname = os.path.basename(fp)
        if 'STORMEVENTS' in fname:
            continue  # STORM events 无法从 ID 解析日期, 跳过

        with h5py.File(fp, 'r') as f:
            ids = [x.decode() if isinstance(x, bytes) else x for x in f['id'][:]]

        split_idx = {'train': [], 'val': [], 'test': []}
        for i, eid in enumerate(ids):
            dt = parse_event_date(eid)
            if dt is None:
                continue
            if TRAIN_START <= dt < TRAIN_END:
                split_idx['train'].append(i)
            elif VAL_START <= dt < VAL_END:
                split_idx['val'].append(i)
            elif TEST_START <= dt < TEST_END:
                split_idx['test'].append(i)

        if any(split_idx.values()):
            file_indices[fp] = split_idx
            for k, v in split_idx.items():
                if v:
                    print(f"    {fname} → {k}: {len(v)} events")

    return file_indices


def load_split_frames_chunked(file_indices, split_name, chunk_size=30):
    """分块加载指定 split 的帧, 返回 (N_frames, 384, 384) float32
    注意: 仅用于少量数据 (SVD 采样). 大量数据用 load_and_project.
    """
    all_frames = []
    for fp, splits in file_indices.items():
        indices = splits[split_name]
        if not indices:
            continue
        with h5py.File(fp, 'r') as f:
            vil = f['vil']
            for i in indices:
                raw = vil[i, :, :, :]  # (384, 384, 49) uint8
                frames = raw.astype(np.float32) * (47.0 / 255.0)
                frames = frames.transpose(2, 0, 1)  # (49, 384, 384)
                all_frames.append(frames)
                if len(all_frames) * 49 >= 10000:
                    # 够做 SVD 了
                    break
            if len(all_frames) * 49 >= 10000:
                break

    if all_frames:
        return np.concatenate(all_frames, axis=0)
    return np.zeros((0, 384, 384), dtype=np.float32)


def load_and_project(file_indices, split_name, Vt_basis, rank):
    """边读边投影到 SVD 空间, 只保留 (N_frames, 384, rank) 系数.
    内存占用: N_events × 49 × 384 × rank × 4 bytes (而非 384×384)
    """
    V = Vt_basis[:rank].T  # (384, rank)
    all_coeffs = []
    n_events = 0

    for fp, splits in file_indices.items():
        indices = splits[split_name]
        if not indices:
            continue
        with h5py.File(fp, 'r') as f:
            vil = f['vil']
            for i in indices:
                raw = vil[i, :, :, :]  # (384, 384, 49) uint8
                frames = raw.astype(np.float32) * (47.0 / 255.0)  # (384, 384, 49)
                frames = frames.transpose(2, 0, 1)  # (49, 384, 384)
                # 直接投影: (49, 384, 384) × (384, rank) → (49, 384, rank)
                coeffs = np.einsum('nhw,wr->nhr', frames, V)
                all_coeffs.append(coeffs.astype(np.float32))
                n_events += 1
                del raw, frames

        if n_events % 200 == 0 or True:
            pass  # 后面统一打印

    if all_coeffs:
        result = np.concatenate(all_coeffs, axis=0)  # (N_frames, 384, rank)
        print(f"    {split_name} d={rank}: {n_events} events → {result.shape[0]} frames → {result.shape}")
        return result
    return np.zeros((0, 384, rank), dtype=np.float32)


def compute_svd_basis(frames, max_rank=50):
    """在 train 集上计算全局 SVD 基底"""
    N, H, W = frames.shape
    n_samples = min(30000, N * H)
    mat = frames.reshape(N * H, W).astype(np.float32)
    idx = np.random.RandomState(42).choice(mat.shape[0], n_samples, replace=False)
    _, S, Vt = np.linalg.svd(mat[idx], full_matrices=False)
    return Vt[:max_rank], S[:max_rank]


def project_frames(frames, Vt, rank):
    """frames (N, 384, 384) → (N, 384, rank)"""
    V = Vt[:rank].T  # (384, rank)
    return np.einsum('nhw,wr->nhr', frames, V).astype(np.float32), V


# ============================================================
# Dataset
# ============================================================

class SVDVILDataset(Dataset):
    def __init__(self, svd_coeffs, in_len=12, out_len=12, stride=6):
        self.in_len = in_len
        self.out_len = out_len
        self.seq_len = in_len + out_len
        self.samples = []
        N = svd_coeffs.shape[0]
        for start in range(0, N - self.seq_len + 1, stride):
            self.samples.append(svd_coeffs[start:start + self.seq_len])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = self.samples[idx]  # (24, 384, rank)
        x = torch.from_numpy(seq[:self.in_len]).float()    # (12, 384, rank)
        y = torch.from_numpy(seq[self.in_len:]).float()    # (12, 384, rank)
        return x, y


# ============================================================
# 无 Patch Transformer 模型
# ============================================================

class SimpleBlock(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

    def forward(self, x):
        B, N, D = x.shape
        xn = self.norm1(x)
        qkv = self.qkv(xn).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        o = o.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(o)
        x = x + self.mlp(self.norm2(x))
        return x


class NoPatchTransformer(nn.Module):
    """无 Patch 的全注意力 Transformer
    输入: (B, T_in, 384, rank) → flatten 为 (B, T_in*384*rank) tokens
    每个标量 → d_model 维 embedding
    """
    def __init__(self, in_len=12, out_len=12, spatial=384, rank=15,
                 d_model=128, num_layers=4, num_heads=4):
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        self.spatial = spatial
        self.rank = rank
        self.N_in = in_len * spatial * rank
        self.N_out = out_len * spatial * rank

        # Embed: 每个标量 → d_model
        self.embed = nn.Linear(1, d_model)
        self.embed_norm = nn.LayerNorm(d_model)

        # 位置编码: 可学习
        self.pos_enc_in = nn.Parameter(torch.randn(1, self.N_in, d_model) * 0.02)
        self.pos_enc_out = nn.Parameter(torch.randn(1, self.N_out, d_model) * 0.02)

        # Output queries
        self.output_queries = nn.Parameter(torch.randn(1, self.N_out, d_model) * 0.02)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            SimpleBlock(d_model, num_heads) for _ in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)

        # Head: d_model → 1
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (B, T_in, 384, rank)
        B = x.shape[0]

        # Flatten + embed
        xt = x.reshape(B, self.N_in, 1)              # (B, N_in, 1)
        xt = self.embed_norm(self.embed(xt))          # (B, N_in, d_model)
        xt = xt + self.pos_enc_in

        # Output queries
        oq = self.output_queries.expand(B, -1, -1) + self.pos_enc_out

        # Concat input + output queries
        tokens = torch.cat([xt, oq], dim=1)  # (B, N_in+N_out, d_model)

        # Transformer with gradient checkpointing
        for blk in self.blocks:
            if self.training:
                tokens = checkpoint(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)

        # Take output part
        out = self.norm_out(tokens[:, self.N_in:, :])
        out = self.head(out)                          # (B, N_out, 1)
        out = out.reshape(B, self.out_len, self.spatial, self.rank)
        return out


# ============================================================
# 训练
# ============================================================

def train_one_config(config_name, model, train_loader, val_loader,
                     num_epochs, lr, save_prefix):
    device = torch.device('cuda')
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n{'#'*70}")
    print(f"# {config_name}")
    print(f"# 参数量: {n_params:.2f}M, lr={lr}, epochs={num_epochs}")
    print(f"# train: {len(train_loader.dataset)} samples, val: {len(val_loader.dataset)} samples")
    print(f"{'#'*70}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = num_epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler('cuda')

    history = {'train_loss': [], 'val_loss': [], 'fwd_times': [], 'bwd_times': [], 'grad_norms': []}
    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0
        t_epoch = time.time()

        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)  # (B, 12, 384, rank)
            y = y.to(device, non_blocking=True)   # (B, 12, 384, rank)

            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()

            t0 = time.time()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x)  # (B, 12, 384, rank)
                loss = F.mse_loss(pred, y) + F.l1_loss(pred, y)
            torch.cuda.synchronize()
            t_fwd = time.time() - t0

            t1 = time.time()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            torch.cuda.synchronize()
            t_bwd = time.time() - t1

            epoch_loss += loss.item()
            epoch_steps += 1
            history['fwd_times'].append(t_fwd)
            history['bwd_times'].append(t_bwd)
            history['grad_norms'].append(grad_norm)

            mem = torch.cuda.max_memory_allocated() / 1024**2
            print(f"  [E{epoch+1} B{batch_idx:3d}] loss={loss.item():.4f} "
                  f"fwd={t_fwd*1000:.0f}ms bwd={t_bwd*1000:.0f}ms "
                  f"gnorm={grad_norm:.3f} mem={mem:.0f}MB")

        avg_train = epoch_loss / max(epoch_steps, 1)
        history['train_loss'].append(avg_train)

        # Validation
        model.eval()
        val_sum = 0.0; val_n = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    pred = model(x)
                    vloss = F.mse_loss(pred, y) + F.l1_loss(pred, y)
                val_sum += vloss.item(); val_n += 1
        avg_val = val_sum / max(val_n, 1)
        history['val_loss'].append(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), f"{save_prefix}_best.pt")

        t_ep = time.time() - t_epoch
        n_recent = epoch_steps
        avg_fwd = np.mean(history['fwd_times'][-n_recent:]) * 1000
        avg_bwd = np.mean(history['bwd_times'][-n_recent:]) * 1000
        avg_gn = np.mean(history['grad_norms'][-n_recent:])
        print(f"  >>> Epoch {epoch+1}/{num_epochs}: train={avg_train:.4f} val={avg_val:.4f} "
              f"fwd={avg_fwd:.0f}ms bwd={avg_bwd:.0f}ms gnorm={avg_gn:.3f} "
              f"time={t_ep:.1f}s")

    # Summary
    peak_mem = torch.cuda.max_memory_allocated() / 1024**2
    summary = {
        'config': config_name,
        'n_params_M': round(n_params, 2),
        'avg_fwd_ms': round(np.mean(history['fwd_times']) * 1000, 1),
        'avg_bwd_ms': round(np.mean(history['bwd_times']) * 1000, 1),
        'avg_gnorm': round(np.mean(history['grad_norms']), 4),
        'peak_mem_MB': round(peak_mem, 0),
        'train_loss': [round(x, 4) for x in history['train_loss']],
        'val_loss': [round(x, 4) for x in history['val_loss']],
        'best_val_loss': round(best_val_loss, 4),
    }
    print(f"  汇总: fwd={summary['avg_fwd_ms']}ms bwd={summary['avg_bwd_ms']}ms "
          f"peak={summary['peak_mem_MB']}MB best_val={summary['best_val_loss']}")

    del optimizer, scheduler, scaler
    torch.cuda.empty_cache(); gc.collect()
    return summary


# ============================================================
# Main
# ============================================================

def main():
    device = torch.device('cuda')
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"PyTorch: {torch.__version__}")

    # 1. 确定每个文件的 event → split 映射
    print("\n=== 扫描 SEVIR event ID, 按日期划分 ===")
    file_indices = get_split_indices()

    # 2. 加载少量 train 数据计算 SVD 基底
    print("\n=== 加载部分 train 数据计算 SVD 基底 ===")
    t0 = time.time()
    sample_frames = load_split_frames_chunked(file_indices, 'train')
    print(f"  采样 {sample_frames.shape[0]} 帧用于 SVD, {time.time()-t0:.1f}s")

    print("\n=== 计算 SVD 基底 ===")
    Vt_basis, S_basis = compute_svd_basis(sample_frames, max_rank=50)
    del sample_frames; gc.collect()
    energy = np.cumsum(S_basis**2) / np.sum(S_basis**2) * 100
    for d in [15, 40]:
        print(f"  d={d}: 累积能量 {energy[d-1]:.1f}%")

    # 3. 边读边投影, 构建数据集
    print("\n=== SVD 投影 + 构建数据集 (边读边投影) ===")
    datasets = {}
    for rank in [15, 40]:
        datasets[rank] = {}
        for split_name in ['train', 'val', 'test']:
            t0 = time.time()
            coeffs = load_and_project(file_indices, split_name, Vt_basis, rank)
            datasets[rank][split_name] = SVDVILDataset(coeffs, in_len=12, out_len=12, stride=6)
            print(f"    → {len(datasets[rank][split_name])} samples, {time.time()-t0:.1f}s")
            del coeffs; gc.collect()

    # 4. 训练 3 个配置
    configs = [
        {
            'name': '① d=15 nopatch d128 4L',
            'rank': 15, 'd_model': 128, 'num_layers': 4, 'num_heads': 4,
            'lr': 3e-4, 'num_epochs': 5,
        },
        {
            'name': '② d=15 nopatch d128 8L',
            'rank': 15, 'd_model': 128, 'num_layers': 8, 'num_heads': 4,
            'lr': 3e-4, 'num_epochs': 3,
        },
        {
            'name': '③ d=40 nopatch d64 4L',
            'rank': 40, 'd_model': 64, 'num_layers': 4, 'num_heads': 4,
            'lr': 3e-4, 'num_epochs': 2,
        },
    ]

    all_results = []
    for cfg in configs:
        rank = cfg['rank']
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache(); gc.collect()

        model = NoPatchTransformer(
            in_len=12, out_len=12, spatial=384, rank=rank,
            d_model=cfg['d_model'], num_layers=cfg['num_layers'],
            num_heads=cfg['num_heads'],
        )

        train_loader = DataLoader(datasets[rank]['train'], batch_size=1, shuffle=True,
                                  num_workers=0, pin_memory=True)
        val_loader = DataLoader(datasets[rank]['val'], batch_size=1, shuffle=False,
                                num_workers=0, pin_memory=True)

        save_prefix = cfg['name'].split()[1].replace('=', '') + '_nopatch'
        result = train_one_config(
            cfg['name'], model, train_loader, val_loader,
            cfg['num_epochs'], cfg['lr'], save_prefix,
        )
        all_results.append(result)
        del model

    # 5. 总结
    print(f"\n{'='*80}")
    print("最终结果汇总")
    print(f"{'='*80}")
    print(f"{'Config':<28} {'Params':>8} {'Fwd':>8} {'Bwd':>8} {'Mem':>8} {'BestVal':>10}")
    print('-' * 80)
    for r in all_results:
        print(f"{r['config']:<28} {r['n_params_M']:>7.2f}M "
              f"{r['avg_fwd_ms']:>7.0f}ms {r['avg_bwd_ms']:>7.0f}ms "
              f"{r['peak_mem_MB']:>7.0f}MB {r['best_val_loss']:>10.4f}")

    # 保存 JSON
    with open('nopatch_train_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print("\n结果已保存到 nopatch_train_results.json")


if __name__ == '__main__':
    main()
